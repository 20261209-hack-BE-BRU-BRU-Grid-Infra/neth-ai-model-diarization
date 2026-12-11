"""Checkpoint regressions for the native Sortformer shared by HTTP and live turns."""

import json
import os
import unittest
from unittest.mock import patch

from src.api import diarize
from src.engine import Engine
from src.live import StreamSession

if __package__:
    from .test_engine import speech_excerpt
    from .test_service import request
else:
    from test_engine import speech_excerpt
    from test_service import request


@unittest.skipUnless(os.environ.get("NETH_TEST_MODEL_DIR"), "set NETH_TEST_MODEL_DIR for native model inference")
class NativeInterleaveTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(os.environ["NETH_TEST_MODEL_DIR"], num_threads=2)
        cls.voices = [speech_excerpt(name) for name in ("en-Alice_woman.wav", "en-Carter_man.wav")]

    def begin_turn(self, audio):
        session = StreamSession(self.engine)
        session.append(audio[:32000])
        session.append(audio[32000:])
        self.assertTrue(session.has_chunk)
        events = session.score(final=False)
        self.assertEqual([(event["start_ms"], event["end_ms"]) for event in events], [(0, 720)])
        self.assertFalse(session.has_chunk)
        return session, events

    async def test_interleaved_streams_survive_successful_and_failed_http_clips(self):
        samples = [voice[24000 : 24000 + 32 * 1327] for voice in self.voices]
        reference = []
        for sample in samples:
            session, first = self.begin_turn(sample)
            reference.append(first + session.score(final=True))

        (alice, alice_events), (carter, carter_events) = [self.begin_turn(sample) for sample in samples]
        self.assertIsNot(alice.cache, carter.cache)
        self.assertNotEqual(alice.cache.fifo.data_ptr(), carter.cache.fifo.data_ptr())

        adapter = self.engine.model
        native = adapter.model
        modules = native.sortformer_modules

        def profile():
            return (modules.chunk_len, modules.chunk_right_context, modules.fifo_len,
                    modules.spkcache_update_period, native.async_streaming, native.async_pad_to_max)

        clip_profile = (*adapter.clip_profile, *adapter.clip_cache_mode)
        live_profile = (*adapter.live_profile, True, False)
        self.assertEqual(profile(), live_profile)

        async def submit_clip():
            clip = request(samples[0])
            clip.app.state.engine = self.engine
            return await diarize(clip)

        forward = native.forward
        observed = []

        def score_with_profile(**kwargs):
            observed.append(profile())
            return forward(**kwargs)

        with patch.object(native, "forward", side_effect=score_with_profile):
            response = await submit_clip()
        self.assertEqual(response.status_code, 200, response.body)
        payload = json.loads(response.body)
        self.assertEqual((payload["scope"], payload["duration_ms"]), ("clip", 1327))
        self.assertEqual(observed, [clip_profile])
        self.assertEqual(profile(), live_profile)

        with patch.object(native, "forward", side_effect=RuntimeError("injected clip failure")):
            with self.assertLogs("src.api", level="ERROR"):
                failure = await submit_clip()
        self.assertEqual((failure.status_code, json.loads(failure.body)), (503, {"error": "model_inference_failed"}))
        self.assertEqual(profile(), live_profile)

        carter_events += carter.score(final=True)
        alice_events += alice.score(final=True)
        self.assertEqual([alice_events, carter_events], reference)
        self.assertEqual((alice.scored_ms, carter.scored_ms), (1320, 1320))

    async def test_final_only_turn_crops_encoder_padding_to_complete_mel_frames(self):
        for duration_ms in (10, 37, 1037):
            with self.subTest(duration_ms=duration_ms):
                turn = StreamSession(self.engine)
                audio = self.voices[0][:32 * duration_ms]
                for start in range(0, len(audio), 32000):
                    turn.append(audio[start : start + 32000])
                self.assertFalse(turn.has_chunk)
                [result] = turn.score(final=True)
                self.assertEqual((result["start_ms"], result["end_ms"]), (0, duration_ms // 10 * 10))
                self.assertTrue(all(segment["end_ms"] <= result["end_ms"] for segment in result["segments"]))
