"""Package the pinned, checksum-verified checkpoint during the image build."""
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen

from .engine import MODEL_FILES, MODEL_REVISION, verify_model_files

destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
for filename in MODEL_FILES:
    url = f"https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/{MODEL_REVISION}/{filename}"
    with urlopen(url, timeout=180) as origin, (destination / filename).open("wb") as target:
        shutil.copyfileobj(origin, target, length=1024 * 1024)
verify_model_files(destination)
