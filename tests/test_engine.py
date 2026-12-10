import hashlib
import io
import os
from collections import Counter
from pathlib import Path
import unittest
from urllib.request import urlopen
import wave

import numpy as np

from src.engine import Engine, SAMPLE_RATE, segments_from_probabilities


class ActivityTests(unittest.TestCase):
    def test_overlapping_segments_and_padded_tail(self):
        frames = np.zeros((4, 8), dtype=np.float32)
        frames[:, 0] = [0.8, 0.9, 0.5, 0.99]
        frames[:, 1] = [0, 0.7, 0.9, 0.99]
        actual = segments_from_probabilities(frames, duration_ms=27, offset_ms=100)
        self.assertEqual(
            [(item["speaker"], item["start_ms"], item["end_ms"]) for item in actual],
            [("S1", 100, 120), ("S2", 110, 127)],
        )
        self.assertAlmostEqual(actual[0]["probability"], 0.85)
        self.assertAlmostEqual(actual[1]["probability"], 0.8)


_DATASET = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/"
    "fc67780d297bce1a105fd36ec8d4b75aa00a7767/"
)
_FIXTURES = {
    "en-Alice_woman.wav": "c27ae47421436287a6bd2c3062de2dc2a2855b78c0bb626d472202c359704203",
    "en-Carter_man.wav": "9dd7b12f25bf279d878a9f7a3125f64bff2b312a189959090acff9138a55e8dd",
}


def speech_excerpt(name: str) -> bytes:
    # The two MIT-licensed reference clips have different sample rates.
    if fixture_dir := os.environ.get("NETH_TEST_AUDIO_DIR"):
        data = (Path(fixture_dir) / name).read_bytes()
    else:
        with urlopen(_DATASET + name, timeout=45) as response:
            data = response.read(1_400_000)
    if hashlib.sha256(data).hexdigest() != _FIXTURES[name]:
        raise ValueError(f"Fixture integrity check failed for {name}")
    with wave.open(io.BytesIO(data), "rb") as clip:
        if clip.getsampwidth() != 2 or clip.getnchannels() != 1:
            raise ValueError(f"Expected mono PCM16 WAV in {name}")
        rate = clip.getframerate()
        samples = np.frombuffer(clip.readframes(6 * rate), dtype="<i2")
    positions = np.arange(6 * SAMPLE_RATE) * (rate / SAMPLE_RATE)
    return np.interp(positions, np.arange(len(samples)), samples).astype("<i2").tobytes()


def dominant_speaker(segments: list[dict], start: int, end: int) -> tuple[str, int]:
    durations = Counter()
    for segment in segments:
        shared = min(segment["end_ms"], end) - max(segment["start_ms"], start)
        if shared > 0:
            durations[segment["speaker"]] += shared
    return durations.most_common(1)[0] if durations else ("", 0)


@unittest.skipUnless(os.environ.get("NETH_TEST_MODEL_DIR"), "set NETH_TEST_MODEL_DIR for real model inference")
class ModelTests(unittest.TestCase):
    def test_two_distinct_voices_in_arrival_order(self):
        engine = Engine(os.environ["NETH_TEST_MODEL_DIR"], num_threads=2)
        first = speech_excerpt("en-Alice_woman.wav")
        second = speech_excerpt("en-Carter_man.wav")
        gap = bytes(SAMPLE_RATE)  # half a second of PCM16 silence
        segments = engine.diarize(first + gap + second)
        speaker_a, coverage_a = dominant_speaker(segments, 0, 6000)
        speaker_b, coverage_b = dominant_speaker(segments, 6500, 12500)
        self.assertGreater(coverage_a, 1000, segments)
        self.assertGreater(coverage_b, 1000, segments)
        self.assertNotEqual(speaker_a, speaker_b, segments)
        self.assertTrue(all(0 <= s["start_ms"] < s["end_ms"] <= 12500 for s in segments))
        self.assertTrue(all(0.5 < s["probability"] <= 1 for s in segments))


if __name__ == "__main__":
    unittest.main()
