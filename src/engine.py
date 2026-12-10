"""Offline CPU inference with the published NVIDIA Nemotron 3 Diarization weights."""

import hashlib
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16_000
FRAME_MS = 10
MAX_SECONDS = 30
MODEL_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
MODEL_FILES = {
    "model.safetensors": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    "config.json": "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873",
    "processor_config.json": "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e",
}


def verify_model_files(directory: Path) -> None:
    for filename, expected in MODEL_FILES.items():
        with (directory / filename).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Integrity check failed for {filename} in model revision {MODEL_REVISION}")


def segments_from_probabilities(
    probabilities: np.ndarray, duration_ms: int, *, offset_ms: int = 0
) -> list[dict]:
    """Return independent, possibly overlapping speaker runs and their mean activity."""
    if probabilities.ndim != 2 or probabilities.shape[1] != 8:
        raise ValueError("Expected eight speaker probabilities per audio frame")
    if duration_ms < 0 or offset_ms < 0:
        raise ValueError("Audio timestamps must be nonnegative")
    # Ignore padding, including any final model frame beyond the audio duration.
    frames = probabilities[: (duration_ms + FRAME_MS - 1) // FRAME_MS]
    if not np.isfinite(frames).all() or np.any((frames < 0) | (frames > 1)):
        raise ValueError("Model emitted invalid speaker activity probabilities")
    active = np.pad((frames > 0.5).astype(np.int8), ((1, 1), (0, 0)))
    edges = np.diff(active, axis=0)
    segments = []
    for channel in range(frames.shape[1]):
        starts = np.flatnonzero(edges[:, channel] == 1)
        stops = np.flatnonzero(edges[:, channel] == -1)
        for start, stop in zip(starts, stops, strict=True):
            segments.append({
                "speaker": f"S{channel + 1}",
                "start_ms": offset_ms + int(start) * FRAME_MS,
                "end_ms": offset_ms + min(int(stop) * FRAME_MS, duration_ms),
                "probability": float(frames[start:stop, channel].mean(dtype=np.float64)),
            })
    return sorted(segments, key=lambda item: (item["start_ms"], item["speaker"]))


class Engine:
    def __init__(self, model_dir: str, num_threads: int = 1):
        import torch
        from transformers import (
            Nemotron3DiarizationForAudioFrameClassification,
            Nemotron3DiarizationProcessor,
        )

        if num_threads < 1:
            raise ValueError("The inference thread count must be positive")
        directory = Path(model_dir)
        verify_model_files(directory)
        torch.set_num_threads(num_threads)
        self.processor = Nemotron3DiarizationProcessor.from_pretrained(directory, local_files_only=True)
        self.model = Nemotron3DiarizationForAudioFrameClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()
        extractor = self.processor.feature_extractor
        if extractor.sampling_rate != SAMPLE_RATE or extractor.hop_length * 1000 != SAMPLE_RATE * FRAME_MS:
            raise ValueError("The model processor uses an unsupported sample rate or frame duration")

    def diarize(self, pcm: bytes) -> list[dict]:
        """Analyze a complete mono signed little-endian PCM16 turn. Labels are turn-local."""
        import torch

        if len(pcm) % 2 or len(pcm) > 2 * SAMPLE_RATE * MAX_SECONDS:
            raise ValueError(f"Expected aligned PCM16 audio of at most {MAX_SECONDS} seconds")
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        duration_ms = len(audio) * 1000 // SAMPLE_RATE
        if duration_ms < FRAME_MS:
            return []
        with torch.inference_mode():
            inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            logits = self.model(**inputs).logits
            valid = inputs.attention_mask[0, :logits.shape[1]].bool()
            probabilities = logits[0, valid].sigmoid().cpu().numpy()
        return segments_from_probabilities(probabilities, duration_ms)
