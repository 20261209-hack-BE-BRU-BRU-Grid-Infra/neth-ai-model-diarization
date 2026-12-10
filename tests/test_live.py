"""Protocol regressions and an opt-in streaming test against the real checkpoint."""

import asyncio
import json
import os
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

from starlette.websockets import WebSocket

from src.engine import Engine
from src.live import StreamError, StreamSession, live


class SocketExchange:
    def __init__(self, messages=(), *, rate="16000", available=True):
        self.incoming = deque([{"type": "websocket.connect"}, *messages])
        self.sent = []
        self.engine = Mock()
        self.engine.processor.streaming_latency_ms = 1040
        self.engine.processor.num_samples_first_audio_chunk = 16680
        self.state = SimpleNamespace(
            engine=self.engine if available else None,
            inference=asyncio.Lock(),
            stream_slots=asyncio.Semaphore(1),
            config=SimpleNamespace(),
        )
        scope = {
            "type": "websocket",
            "path": "/v1/stream",
            "headers": [],
            "query_string": f"sample_rate={rate}".encode(),
            "app": SimpleNamespace(state=self.state),
        }
        self.socket = WebSocket(scope, self.receive, self.send)

    async def receive(self):
        if not self.incoming:
            raise AssertionError("Handler requested another message after this exchange ended")
        return self.incoming.popleft()

    async def send(self, event):
        self.sent.append(event)

    def payloads(self):
        return [json.loads(event["text"]) for event in self.sent if event["type"] == "websocket.send"]

    def close_codes(self):
        return [event["code"] for event in self.sent if event["type"] == "websocket.close"]


class StreamProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_malformed_or_oversize_message_never_reaches_the_model(self):
        cases = [
            ({"bytes": b""}, "invalid_audio", 1008),
            ({"bytes": b"\x00"}, "invalid_audio", 1008),
            ({"bytes": bytes(32002)}, "limit", 1009),
            ({"text": "unexpected"}, "command", 1008),
        ]
        for body, error, code in cases:
            with self.subTest(body=list(body), size=len(next(iter(body.values())))):
                exchange = SocketExchange([{"type": "websocket.receive", **body}])
                await live(exchange.socket)
                self.assertEqual(exchange.close_codes(), [code])
                self.assertEqual(exchange.payloads()[-1]["code"], error)
                self.assertNotIn("final", [item["type"] for item in exchange.payloads()])
                exchange.engine.model.assert_not_called()
                self.assertFalse(exchange.state.stream_slots.locked())

    async def test_unavailable_engine_rejects_without_reading_audio(self):
        exchange = SocketExchange(available=False)
        await live(exchange.socket)
        self.assertEqual(exchange.close_codes(), [1013])
        self.assertEqual(exchange.payloads()[-1]["code"], "unavailable")
        self.assertNotIn("ready", [item["type"] for item in exchange.payloads()])
        self.assertFalse(exchange.state.stream_slots.locked())

    async def test_wrong_sample_rate_rejects_without_inference(self):
        exchange = SocketExchange(rate="48000")
        await live(exchange.socket)
        self.assertEqual(exchange.close_codes(), [1008])
        self.assertEqual(exchange.payloads()[-1]["code"], "sample_rate")
        self.assertNotIn("ready", [item["type"] for item in exchange.payloads()])
        exchange.engine.model.assert_not_called()

    async def test_busy_stream_limit_preserves_existing_holder(self):
        exchange = SocketExchange()
        await exchange.state.stream_slots.acquire()
        await live(exchange.socket)
        self.assertEqual(exchange.close_codes(), [1013])
        self.assertEqual(exchange.payloads()[-1]["code"], "busy")
        self.assertNotIn("ready", [item["type"] for item in exchange.payloads()])
        self.assertTrue(exchange.state.stream_slots.locked())
        exchange.engine.model.assert_not_called()

    async def test_disconnect_releases_both_stream_slot_and_inference_lock(self):
        exchange = SocketExchange([
            {"type": "websocket.receive", "bytes": bytes(320)},
            {"type": "websocket.disconnect", "code": 1000},
        ])
        await live(exchange.socket)
        self.assertFalse(exchange.state.stream_slots.locked())
        self.assertFalse(exchange.state.inference.locked())
        self.assertEqual([item["type"] for item in exchange.payloads()], ["ready"])
        exchange.engine.model.assert_not_called()

    async def test_empty_flush_and_subframe_flush_emit_no_final(self):
        for size in (0, 318):
            with self.subTest(size=size):
                messages = [{"type": "websocket.receive", "bytes": bytes(size)}] if size else []
                messages.append({"type": "websocket.receive", "text": "flush"})
                exchange = SocketExchange(messages)
                await live(exchange.socket)
                self.assertEqual(exchange.close_codes(), [1008])
                self.assertEqual(exchange.payloads()[-1]["code"], "invalid_audio")
                self.assertFalse(exchange.state.stream_slots.locked())
                exchange.engine.model.assert_not_called()

    async def test_flush_reports_ordered_intervals_then_the_complete_turn_duration(self):
        exchange = SocketExchange([
            {"type": "websocket.receive", "bytes": bytes(32000)},
            {"type": "websocket.receive", "bytes": bytes(29440)},
            {"type": "websocket.receive", "text": "flush"},
        ])
        exchange.state.engine = reference_engine()[0]
        await live(exchange.socket)
        messages = exchange.payloads()
        self.assertEqual([m["type"] for m in messages], ["ready", "segments", "segments", "segments", "final"])
        self.assertEqual(messages[-1], {"type": "final", "duration_ms": 1920, "scored_ms": 1920})
        self.assertEqual(exchange.close_codes(), [1000])
        self.assertFalse(exchange.state.stream_slots.locked())
        self.assertFalse(exchange.state.inference.locked())

    def test_duration_limit_applies_across_legal_frames(self):
        session = StreamSession(Mock())
        for _ in range(30):
            session.append(bytes(32000))
        self.assertEqual(session.duration_ms, 30000)
        with self.assertRaises(StreamError) as failure:
            session.append(bytes(2))
        self.assertEqual(failure.exception.code, "limit")

    def test_tiny_packets_cannot_bypass_message_count_limit(self):
        session = StreamSession(Mock())
        for _ in range(4096):
            session.append(bytes(2))
        with self.assertRaises(StreamError) as failure:
            session.append(bytes(2))
        self.assertEqual(failure.exception.code, "limit")


def reference_engine():
    """Use NVIDIA's processor and deterministic logits to verify feature-window and cache wiring."""
    import torch
    from transformers import Nemotron3DiarizationProcessor, NemotronAsrStreamingFeatureExtractor

    processor = Nemotron3DiarizationProcessor(NemotronAsrStreamingFeatureExtractor(feature_size=128))
    received_caches = []
    returned_caches = []

    def forward(input_features, speaker_cache=None, num_lookahead_frames=0, **kwargs):
        received_caches.append(speaker_cache)
        returned_caches.append(object())
        frames = input_features.shape[1] - num_lookahead_frames * processor.subsampling_factor
        logits = torch.full((1, frames, 8), -4.0)
        logits[0, :, 0] = 4.0
        return SimpleNamespace(logits=logits, speaker_cache=returned_caches[-1])

    return SimpleNamespace(processor=processor, model=forward), received_caches, returned_caches


class ScoringWindowTests(unittest.TestCase):
    def test_stream_advances_cache_once_and_scores_each_interval_once(self):
        engine, received_caches, returned_caches = reference_engine()
        session = StreamSession(engine)
        events = []
        # Deliberately split across feature windows and finish with a partial window.
        for samples in [16000, 14720]:
            session.append(bytes(samples * 2))
            while session.has_chunk:
                events.extend(session.score(final=False))
        events.extend(session.score(final=True))
        self.assertEqual(session.duration_ms, 1920)
        self.assertEqual(session.scored_ms, 1920)
        self.assertEqual(received_caches, [None, returned_caches[0], returned_caches[1]])
        self.assertEqual(
            [(event["start_ms"], event["end_ms"]) for event in events],
            [(0, 720), (720, 1440), (1440, 1920)],
        )
        for event in events:
            self.assertEqual(len(event["segments"]), 1)
            active = event["segments"][0]
            self.assertEqual(active["speaker"], "S1")
            self.assertEqual((active["start_ms"], active["end_ms"]), (event["start_ms"], event["end_ms"]))
            self.assertGreater(active["probability"], 0.9)


@unittest.skipUnless(os.environ.get("NETH_TEST_MODEL_DIR"), "set NETH_TEST_MODEL_DIR for real model inference")
class ModelStreamTests(unittest.TestCase):
    def test_same_speech_gets_stable_scores_across_transport_packet_sizes(self):
        if __package__:
            from .test_engine import speech_excerpt
        else:
            from test_engine import speech_excerpt

        engine = Engine(os.environ["NETH_TEST_MODEL_DIR"], num_threads=2)
        speech = speech_excerpt("en-Alice_woman.wav")[:32000 * 2 + 4000]

        def stream(packet_bytes):
            session = StreamSession(engine)
            events = []
            for index in range(0, len(speech), packet_bytes):
                session.append(speech[index : index + packet_bytes])
                while session.has_chunk:
                    events.extend(session.score(final=False))
            events.extend(session.score(final=True))
            return session, events

        first, reference = stream(640)
        second, actual = stream(32000)
        self.assertEqual(first.duration_ms, second.duration_ms)
        self.assertEqual(first.duration_ms, 2125)
        self.assertEqual(first.scored_ms, second.scored_ms)
        self.assertLessEqual(first.duration_ms - first.scored_ms, 9)
        self.assertLessEqual(first.scored_ms, first.duration_ms)
        self.assertEqual(actual, reference)
        self.assertEqual(actual[0]["start_ms"], 0)
        self.assertEqual(actual[-1]["end_ms"], first.scored_ms)
        self.assertTrue(all(a["end_ms"] == b["start_ms"] for a, b in zip(actual, actual[1:])))
        self.assertTrue(any(event["segments"] for event in actual))
