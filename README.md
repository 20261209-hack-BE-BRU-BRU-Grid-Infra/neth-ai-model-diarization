# Neth speaker diarization

The service scores overlapping speaker activity using the pinned NVIDIA Nemotron 3 Diarization checkpoint. Each clip or WebSocket turn has its own arrival-ordered set of labels, S1 through S8.

## Build and run

Build the standalone Dockerfile in an Azure Linux/amd64 sandbox. Pass a fresh `--build-arg NETH_AUDIT_RUN_ID=<unique-run-id>` on each build (or set that variable when building with Compose). This invalidates the advisory scan cache. Before installing dependencies, the build checks every registry package in `uv.lock` against OSV, including the public PyPI version of the PyTorch CPU wheel. Advisory matches and scanner errors stop the build. The default target runs the regression suite and tests the real checkpoint against two checksum-pinned speech samples. The service image contains the weights, the OpenMDW-1.1 license, and the CPU runtime. Startup inference does not fetch model or Python code.

Set a dedicated random `NETH_DIARIZATION_TOKEN` in your environment and configure the backend with the same secret. Both inference routes require it as an HTTP bearer token. Keep the service on internal ingress. Configuration defaults appear in `.env.example`. Use `GET /healthz` and `GET /readyz` for process and model readiness. The image runs as UID 10001. For a prebuilt image in the Apple container runtime, use `container run --env-file .env -p 127.0.0.1:8080:8080 neth-diarization:0.1.0` after setting the dedicated token in the local env file.

## Audio

`POST /v1/diarize?sample_rate=16000` accepts 100 milliseconds through 30 seconds of mono PCM16 little-endian audio using `Content-Type: application/octet-stream`. Accepted rates are 16, 24, and 48 kHz. Responses carry clip duration, model revision, detected speech intervals and their mean activity probability, plus total time with at least two active speakers.

`/v1/stream?sample_rate=16000` accepts an authenticated WebSocket connection for one turn. Each binary frame carries up to one second of 16 kHz mono PCM16LE. Send the text `flush` to score the remaining audio and close the turn. The server sends `ready`, zero or more `segments` messages, and `final`, or an `error` and a close code. Timestamp windows use milliseconds since the turn began. The processor carries a private speaker cache across windows and reports the number of scored milliseconds. Both modes discard input audio after the turn.
