"""Offline CPU inference with the published NVIDIA Nemotron 3 Diarization weights."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np


SAMPLE_RATE = 16_000
FRAME_MS = 10
MAX_SECONDS = 30
MODEL_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
MODEL_FILES = {
    "Nemotron-3-Diarization.nemo": "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d",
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


class NativeSortformer:
    """Share native weights across clips and streams. Each caller owns its speaker cache."""

    def __init__(self, model, config: dict, processor):
        self.model = model
        self.lock = Lock()
        streaming = config["streaming_config"]
        self.factor = model.encoder.subsampling_factor
        feature = processor.feature_extractor
        if (not model.high_resolution or model.output_subsampling_factor != 1
                or model.sortformer_modules.n_spk != 8 or self.factor != processor.subsampling_factor
                or model.cfg.preprocessor.sample_rate != SAMPLE_RATE or feature.sampling_rate != SAMPLE_RATE
                or model.preprocessor.featurizer.hop_length != 160 or feature.hop_length != 160):
            raise ValueError("Checkpoint does not support eight speakers on the 16 kHz / 10 ms grid")
        chunk = processor.num_mel_frames_per_step // self.factor
        right = processor.num_mel_frames_per_audio_chunk // self.factor - chunk
        modules = model.sortformer_modules
        modules.spkcache_len = streaming["speaker_cache_length"]
        modules.chunk_left_context = 0
        # These are the two profiles packaged with this model. The same
        # checkpoint serves both, while each live turn keeps its own tensors.
        self.live_profile = (chunk, right, streaming["fifo_length"], streaming["speaker_cache_update_period"])
        self.clip_profile = (config["chunk_length"], config["chunk_right_context"],
                             config["fifo_length"], config["speaker_cache_update_period"])
        model.streaming_mode = True
        self.clip_cache_mode = (model.async_streaming, model.async_pad_to_max)
        self._apply_profile(self.clip_profile)
        self._apply_profile(self.live_profile)
        # Native async mode tracks each caller's valid cache and FIFO lengths.
        # Dynamic padding avoids running the encoder over unused cache capacity.
        model.async_streaming, model.async_pad_to_max = True, False

    def _apply_profile(self, profile) -> None:
        modules = self.model.sortformer_modules
        modules.chunk_len, modules.chunk_right_context, modules.fifo_len, modules.spkcache_update_period = profile
        self.model._check_streaming_parameters()

    @contextmanager
    def _clip_settings(self):
        try:
            self.model.async_streaming, self.model.async_pad_to_max = self.clip_cache_mode
            self._apply_profile(self.clip_profile)
            yield
        finally:
            self.model.async_streaming, self.model.async_pad_to_max = True, False
            self._apply_profile(self.live_profile)

    def batch(self, waveform: np.ndarray) -> np.ndarray:
        import torch

        signal = torch.from_numpy(waveform).unsqueeze(0)
        samples = torch.tensor([waveform.size], dtype=torch.long)
        with self.lock, torch.inference_mode(), self._clip_settings():
            probabilities = self.model.forward(audio_signal=signal, audio_signal_length=samples)
        return probabilities[0].cpu().numpy()

    def __call__(self, input_features, attention_mask, speaker_cache=None, num_lookahead_frames=0):
        """Consume one spectrogram window using NeMo's streaming step and native logits."""
        import torch

        length = attention_mask.sum(dim=1, dtype=torch.long)
        with self.lock, torch.inference_mode():
            if speaker_cache is None:
                speaker_cache = self.model.sortformer_modules.init_streaming_state(
                    batch_size=1, async_streaming=self.model.async_streaming, device=self.model.device,
                )
            # The caller has already emitted all previous frames. NeMo's
            # total_preds argument only concatenates output; history lives in the cache.
            empty = input_features.new_empty((1, 0, 8))
            speaker_cache, _, logits, _ = self.model.forward_streaming_step(
                processed_signal=input_features.contiguous(), processed_signal_length=length,
                streaming_state=speaker_cache, total_preds=empty,
                right_offset=num_lookahead_frames * self.factor, return_logits=True,
                update_state=num_lookahead_frames > 0,
            )
        return SimpleNamespace(logits=logits, speaker_cache=speaker_cache)


class Engine:
    def __init__(self, model_dir: str, num_threads: int = 1):
        import torch
        from nemo.collections.asr.models.sortformer_diar_models import SortformerEncLabelModel
        from transformers import Nemotron3DiarizationProcessor

        if num_threads < 1:
            raise ValueError("The inference thread count must be positive")
        directory = Path(model_dir)
        verify_model_files(directory)
        torch.set_num_threads(num_threads)
        config = json.loads((directory / "config.json").read_text())
        self.processor = Nemotron3DiarizationProcessor.from_pretrained(directory, local_files_only=True)
        checkpoint = directory / "Nemotron-3-Diarization.nemo"
        model = SortformerEncLabelModel.restore_from(str(checkpoint), map_location="cpu", strict=True)
        self.model = NativeSortformer(model.float().eval(), config, self.processor)

    def diarize(self, pcm: bytes) -> list[dict]:
        """Analyze a complete mono signed little-endian PCM16 turn. Labels are turn-local."""
        if len(pcm) % 2 or len(pcm) > 2 * SAMPLE_RATE * MAX_SECONDS:
            raise ValueError(f"Expected aligned PCM16 audio of at most {MAX_SECONDS} seconds")
        duration_ms = len(pcm) * 1000 // (2 * SAMPLE_RATE)
        if duration_ms < FRAME_MS:
            return []
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        probabilities = self.model.batch(waveform)
        return segments_from_probabilities(probabilities, duration_ms)
