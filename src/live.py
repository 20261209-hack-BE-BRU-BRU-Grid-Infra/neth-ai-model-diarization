"""Turn-scoped speaker activity from Nemotron's streaming speaker cache."""

import asyncio
import logging

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect

from .engine import Engine, FRAME_MS, MAX_SECONDS, SAMPLE_RATE, segments_from_probabilities


class StreamError(Exception):
    def __init__(self, code: str, close_code: int):
        super().__init__(code)
        self.code = code
        self.close_code = close_code


class StreamSession:
    """One bounded microphone turn. The checkpoint is shared, the cache is private."""

    def __init__(self, engine: Engine):
        self.processor = engine.processor
        self.model = engine.model
        self.audio = bytearray()
        self.cache = None
        self.frames = 0
        self.packets = 0

    @property
    def duration_ms(self) -> int:
        return len(self.audio) * 1000 // (2 * SAMPLE_RATE)

    @property
    def scored_ms(self) -> int:
        return self.frames * FRAME_MS

    def append(self, pcm: bytes) -> None:
        if not pcm or len(pcm) % 2:
            raise StreamError("invalid_audio", 1008)
        if len(pcm) > 2 * SAMPLE_RATE or len(self.audio) + len(pcm) > 2 * SAMPLE_RATE * MAX_SECONDS:
            raise StreamError("limit", 1009)
        if self.packets >= 4096:
            raise StreamError("limit", 1009)
        self.audio.extend(pcm)
        self.packets += 1

    def _sample_window(self) -> tuple[int, int]:
        if self.frames == 0:
            return 0, self.processor.num_samples_first_audio_chunk
        start = self.processor.audio_chunk_start(self.frames)
        return start, start + self.processor.num_samples_per_audio_chunk

    @property
    def has_chunk(self) -> bool:
        _, stop = self._sample_window()
        return stop * 2 <= len(self.audio)

    def score(self, final: bool) -> list[dict]:
        if self.duration_ms < FRAME_MS:
            raise StreamError("invalid_audio", 1008)
        if self.duration_ms - self.scored_ms < FRAME_MS:
            return []
        start, stop = self._sample_window()
        end_byte = len(self.audio) if final else stop * 2
        window = np.frombuffer(self.audio, dtype="<i2", count=end_byte // 2 - start, offset=start * 2)
        waveform = window.astype(np.float32) / 32768.0
        probabilities = self._predict(waveform, final)
        remaining_frames = (self.duration_ms - self.scored_ms) // FRAME_MS
        probabilities = probabilities[:remaining_frames]
        if not final and len(probabilities) != self.processor.num_mel_frames_per_step:
            raise RuntimeError("The streaming model returned an unexpected number of frames")
        if final and len(probabilities) != remaining_frames:
            raise RuntimeError("The streaming model did not score the end of the turn")
        start_ms = self.scored_ms
        self.frames += len(probabilities)
        segments = segments_from_probabilities(probabilities, self.scored_ms - start_ms, offset_ms=start_ms)
        return [{"type": "segments", "start_ms": start_ms, "end_ms": self.scored_ms, "segments": segments}]

    def _predict(self, waveform: np.ndarray, final: bool) -> np.ndarray:
        import torch

        with torch.inference_mode():
            inputs = self.processor(
                waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt", is_streaming=True,
                is_first_audio_chunk=self.frames == 0, is_last_audio_chunk=final,
            )
            # A turn shorter than the initial window still uses the streaming profile.
            if final:
                inputs["num_lookahead_frames"] = 0
            result = self.model(**inputs, speaker_cache=self.cache)
            self.cache = result.speaker_cache
            return result.logits[0].sigmoid().cpu().numpy()


async def _emit_scores(socket: WebSocket, session: StreamSession, final: bool) -> None:
    async with socket.app.state.inference:
        worker = asyncio.create_task(asyncio.to_thread(session.score, final))
        try:
            events = await asyncio.shield(worker)
        except asyncio.CancelledError:
            # The native call keeps running when its awaiter is cancelled.
            # Keep exclusive model access until that bounded call completes.
            await asyncio.shield(worker)
            raise
    for event in events:
        await socket.send_json(event)


async def _receive_turn(socket: WebSocket, session: StreamSession) -> None:
    await socket.send_json({
        "type": "ready", "scope": "stream", "sample_rate": SAMPLE_RATE,
        "latency_ms": session.processor.streaming_latency_ms,
    })
    while True:
        message = await asyncio.wait_for(socket.receive(), timeout=15)
        if message["type"] == "websocket.disconnect":
            return
        if message.get("bytes") is not None:
            session.append(message["bytes"])
            while session.has_chunk:
                await _emit_scores(socket, session, final=False)
            continue
        if message.get("text") != "flush":
            raise StreamError("command", 1008)
        await _emit_scores(socket, session, final=True)
        await socket.send_json({"type": "final", "duration_ms": session.duration_ms, "scored_ms": session.scored_ms})
        await socket.close(code=1000)
        return


async def _serve(socket: WebSocket) -> None:
    if socket.query_params.get("sample_rate", str(SAMPLE_RATE)) != str(SAMPLE_RATE):
        raise StreamError("sample_rate", 1008)
    state = socket.app.state
    if state.engine is None:
        raise StreamError("unavailable", 1013)
    if state.stream_slots.locked():
        raise StreamError("busy", 1013)
    async with state.stream_slots:
        async with asyncio.timeout(90):
            await _receive_turn(socket, StreamSession(state.engine))


async def live(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        await _serve(websocket)
        return
    except WebSocketDisconnect:
        return
    except StreamError as exc:
        error = exc
    except TimeoutError:
        error = StreamError("timeout", 1008)
    except Exception:
        logging.getLogger(__name__).exception("Speaker stream processing failed")
        error = StreamError("inference_failed", 1011)
    try:
        await websocket.send_json({"type": "error", "code": error.code})
        await websocket.close(code=error.close_code)
    except WebSocketDisconnect:
        return
