import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    port: int
    model_dir: Path
    threads: int
    token: str

    @classmethod
    def from_env(cls):
        config = cls(
            port=int(os.getenv("PORT", "8080")),
            model_dir=Path(os.getenv("MODEL_DIR", "/opt/neth/model")),
            threads=int(os.getenv("NETH_TORCH_THREADS", "2")),
            token=os.getenv("NETH_DIARIZATION_TOKEN", ""),
        )
        if not 1 <= config.port <= 65535 or not 1 <= config.threads <= 8:
            raise ValueError("PORT or NETH_TORCH_THREADS is outside its supported range")
        return config
