import asyncio
import hmac
import logging
from contextlib import asynccontextmanager

import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute

from .audio import normalize, overlap_duration
from .config import Config
from .engine import Engine, MAX_SECONDS, MODEL_REVISION
from .live import live


def authorized(connection) -> bool:
    token = connection.app.state.config.token
    incoming = connection.headers.get("authorization", "").encode()
    return bool(token) and hmac.compare_digest(incoming, f"Bearer {token}".encode())


async def health(request):
    return JSONResponse({"status": "ok"})


async def ready(request):
    state = request.app.state
    available = state.engine is not None and bool(state.config.token)
    return JSONResponse({"ready": available, "revision": MODEL_REVISION}, status_code=200 if available else 503)


async def read_audio(request: Request, rate: int) -> bytes:
    limit = MAX_SECONDS * rate * 2
    content = bytearray()
    async with asyncio.timeout(15):
        async for part in request.stream():
            if len(part) + len(content) > limit:
                raise ValueError("audio_too_long")
            content.extend(part)
    if len(content) < rate // 5 or len(content) % 2:
        raise ValueError("expected_aligned_pcm16_at_least_100ms")
    return bytes(content)


def infer(engine: Engine, content: bytes, rate: int) -> dict:
    segments = engine.diarize(normalize(content, rate))
    return {
        "model": "nvidia/Nemotron-3-Diarization", "revision": MODEL_REVISION,
        "scope": "clip", "duration_ms": len(content) * 1000 // (rate * 2),
        "segments": segments, "overlap_ms": overlap_duration(segments),
    }


async def diarize(request: Request):
    if not authorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    state = request.app.state
    if state.engine is None:
        return JSONResponse({"error": "model_unavailable"}, status_code=503)
    if request.headers.get("content-type", "").partition(";")[0].strip() != "application/octet-stream":
        return JSONResponse({"error": "expected_application_octet_stream"}, status_code=415)
    rate = request.query_params.get("sample_rate", "16000")
    if rate not in {"16000", "24000", "48000"}:
        return JSONResponse({"error": "unsupported_sample_rate"}, status_code=422)
    if state.clip_slots.locked():
        return JSONResponse({"error": "busy"}, status_code=429, headers={"Retry-After": "1"})
    async with state.clip_slots:
        return await score_clip(request, int(rate))


async def score_clip(request: Request, rate: int):
    try:
        content = await read_audio(request, rate)
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=422)
    except (ClientDisconnect, TimeoutError):
        return JSONResponse({"error": "incomplete_audio"}, status_code=408)
    state = request.app.state
    async with state.inference:
        worker = asyncio.create_task(asyncio.to_thread(infer, state.engine, content, rate))
        try:
            return JSONResponse(await asyncio.shield(worker))
        except asyncio.CancelledError:
            await asyncio.shield(worker)
            raise
        except Exception:
            logging.getLogger(__name__).exception("Speaker inference failed")
            return JSONResponse({"error": "model_inference_failed"}, status_code=503)


async def stream(connection):
    if not authorized(connection):
        await connection.close(code=1008)
        return
    await live(connection)


@asynccontextmanager
async def lifespan(application):
    state = application.state
    state.config = Config.from_env()
    state.inference = asyncio.Lock()
    state.stream_slots = asyncio.Semaphore(2)
    state.clip_slots = asyncio.Semaphore(2)
    state.engine = None
    state.engine = await asyncio.to_thread(Engine, str(state.config.model_dir), state.config.threads)
    try:
        yield
    finally:
        state.engine = None


app = Starlette(routes=[
    Route("/healthz", health), Route("/readyz", ready),
    Route("/v1/diarize", diarize, methods=["POST"]), WebSocketRoute("/v1/stream", stream),
], lifespan=lifespan)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=Config.from_env().port, ws="websockets",
                ws_max_size=32000, ws_max_queue=4, limit_concurrency=32, access_log=False)
