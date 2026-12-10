import asyncio
import unittest
from types import SimpleNamespace

import numpy as np
from starlette.requests import Request

from src.api import authorized, diarize, infer, ready
from src.audio import normalize, overlap_duration


class AudioTests(unittest.TestCase):
    def test_overlap_counts_concurrent_wall_clock_only_once(self):
        rows = [{"start_ms": start, "end_ms": end} for start, end in [(10, 30), (15, 25), (20, 45), (45, 50)]]
        self.assertEqual(overlap_duration(rows), 15)

    def test_supported_rates_preserve_duration_input_range_and_dc_level(self):
        for rate in (16000, 24000, 48000):
            source = np.full((rate,), 2000, dtype="<i2").tobytes()
            audio = np.frombuffer(normalize(source, rate), dtype="<i2")
            self.assertEqual(len(audio), 16000)
            self.assertLess(np.max(np.abs(audio[64:-64] - 2000)), 5)

    def test_inference_reports_input_duration_and_model_overlap(self):
        class Scorer:
            def diarize(self, pcm):
                assert len(pcm) == 3200
                return [{"speaker": "S1", "start_ms": 5, "end_ms": 90, "probability": 0.9}]

        result = infer(Scorer(), bytes(4800), 24000)
        self.assertEqual((result["duration_ms"], result["overlap_ms"], result["scope"]), (100, 0, "clip"))


def request(payload=b"", *, token="test-only", secret="test-only", rate=16000, kind="application/octet-stream"):
    received = False

    async def receive():
        nonlocal received
        if received:
            raise AssertionError("Unexpected read after request end")
        received = True
        return {"type": "http.request", "body": payload, "more_body": False}

    state = SimpleNamespace(config=SimpleNamespace(token=secret), engine=object(),
                            clip_slots=asyncio.Semaphore(1), inference=asyncio.Lock())
    return Request({
        "type": "http", "method": "POST", "path": "/v1/diarize",
        "app": SimpleNamespace(state=state), "query_string": f"sample_rate={rate}".encode(),
        "headers": [(b"authorization", f"Bearer {token}".encode()), (b"content-type", kind.encode())],
    }, receive)


class BoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_credentials_and_readiness_fail_closed(self):
        self.assertTrue(authorized(request()))
        self.assertFalse(authorized(request(secret="")))
        self.assertEqual((await diarize(request(token="wrong"))).status_code, 401)
        self.assertEqual((await ready(request(secret=""))).status_code, 503)
        check = request()
        check.app.state.engine = None
        self.assertEqual((await ready(check)).status_code, 503)
        self.assertEqual((await diarize(check)).status_code, 503)

    async def test_payload_and_concurrency_bounds_precede_model_invocation(self):
        for payload in (b"", bytes(3201), bytes(30 * 32000 + 2)):
            self.assertEqual((await diarize(request(payload))).status_code, 422)
        self.assertEqual((await diarize(request(rate=44100))).status_code, 422)
        self.assertEqual((await diarize(request(kind="audio/wav"))).status_code, 415)
        check = request(bytes(3200))
        await check.app.state.clip_slots.acquire()
        self.assertEqual((await diarize(check)).status_code, 429)
