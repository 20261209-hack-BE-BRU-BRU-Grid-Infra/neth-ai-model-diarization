"""Verify scoped local wheel paths, public identities and signed source metadata."""
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from email.parser import BytesParser

base = Path.cwd()
origins = json.loads(Path(__file__).with_name("native-origins.json").read_text())
assert set(origins) == {"nemo-toolkit", "antlr4-python3-runtime"}
local = {name:"wheels/" + spec["filename"] for name,spec in origins.items()}


def remote(url, value=None):
    data = None if value is None else json.dumps(value).encode()
    request = Request(url,data,{"Accept":"application/json","Content-Type":"application/json",
                               "User-Agent":"Neth-native-runtime-audit"})
    with urlopen(request,timeout=25) as result:
        return json.load(result)


def verify_installed_inputs():
    for name,spec in origins.items():
        path = base / local[name]
        assert path.resolve() == path and path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        with ZipFile(path) as f:
            metadata_name, = [x for x in f.namelist() if x.endswith(".dist-info/METADATA")]
            meta = BytesParser().parsebytes(f.read(metadata_name))
            assert meta['Name'].lower().replace('_','-') == name and meta['Version'] == spec['version']


def verify_upstream():
    n = origins["nemo-toolkit"]
    g = remote("https://api.github.com/repos/NVIDIA-NeMo/Speech/commits/"+n["commit"])
    assert g["sha"] == n["commit"] and g["commit"]["tree"]["sha"] == n["tree"]
    verified = g["commit"]["verification"]
    assert verified["verified"] is True and verified["reason"] == "valid" and verified["signature"] and verified["payload"]
    assert not remote("https://api.osv.dev/v1/query",{"commit":n["commit"]}).get("vulns")
    a = origins["antlr4-python3-runtime"]
    files = remote("https://pypi.org/pypi/antlr4-python3-runtime/"+a["version"]+"/json")["urls"]
    source, = [item for item in files if item["packagetype"] == "sdist" and not item["yanked"]]
    assert source["digests"]["sha256"] == a["source_sha256"]
    print("Verified the upstream NeMo commit and current advisory status.")


if sys.argv[1:] == ["wheels"]:
    verify_installed_inputs()
elif sys.argv[1:] == ["upstream"]:
    verify_upstream()
else:
    raise SystemExit("Expected wheels or upstream")
