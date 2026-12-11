"""Recover verified diarization inputs on a private Azure Ubuntu amd64 builder."""
import base64
import csv
import ctypes
import errno
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from email import message_from_bytes
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

COMMIT = "02ed29300b280f677657cd1f4316f9b955f9255c"
TREE = "0e8b2ca0747988c6bfac92fa5a4a6674581f81b6"
MODEL_REV = "52a432672732425e4c19765b9fec9b5810e6f4ba"
MODEL_HASH = "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
NEMO_WHEEL = "nemo_toolkit-3.1.0+02ed29300b28-py3-none-any.whl"
ANTLR_WHEEL = "antlr4_python3_runtime-4.9.3-py3-none-any.whl"
EXPECTED = {
    NEMO_WHEEL: "9e30034f94ed7b12c41ac0dddb0fab7d7d71d5179c94c8dd805f7e13635d7a03",
    ANTLR_WHEEL: "993cd23e069c8b766d5ef92a95ff8a5ca8dbdc9332df94430329402d4ffa4d88",
}
# Versions, registry artifact bytes and release SHA-256. Wheels are universal Python 3.
PYPI = {
    "pip": ("26.3.1", 1951159, "5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb"),
    "packaging": ("26.4", 140049, "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2"),
    "setuptools": ("84.2.1", 876263, "ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2"),
    "wheel": ("0.48.0", 33320, "3217dcc807155e45db462d7ef2431f5ddda0d7273b700d05a67b271ceb1287ab"),
    "antlr4-python3-runtime": ("4.9.3", 117034, "f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b"),
}
SDIST = Path("/incoming/antlr4-python3-runtime-4.9.3.tar.gz")
LICENSES = Path("/upstream/licenses")
CHECKOUT = Path("/checkout")
WORK = Path("/work")


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Accept": "application/json", "Content-Type": "application/json",
                                          "User-Agent": "Neth-diarization-inputs"})
    with urlopen(req, timeout=30) as reply:
        return json.load(reply)


def fetch_file(url, dest, size, digest):
    assert urlsplit(url).scheme == "https"
    with urlopen(url, timeout=180) as reply, dest.open("xb") as output:
        assert urlsplit(reply.geturl()).scheme == "https"
        # Bound both streamed and declared sizes before any downloaded bytes are used.
        if reply.headers.get("Content-Length") is not None:
            assert int(reply.headers["Content-Length"]) == size
        remaining = size
        while remaining:
            chunk = reply.read(min(1 << 20, remaining))
            assert chunk, (dest.name, "early EOF")
            remaining -= output.write(chunk)
        assert not reply.read(1), (dest.name, "unexpected trailing bytes")
    assert sha_file(dest) == digest, (dest.name, "unexpected digested contents")


def git(*args):
    return subprocess.check_output(["git", "-C", str(CHECKOUT), *args], text=True).strip()


def fetch():
    assert sys.version_info[:2] == (3, 12) and platform.machine() == "x86_64"
    commit = read_json("https://api.github.com/repos/NVIDIA-NeMo/Speech/commits/" + COMMIT)
    assert commit["sha"] == COMMIT and commit["commit"]["tree"]["sha"] == TREE
    check = commit["commit"]["verification"]
    assert check["verified"] is True and check["reason"] == "valid" and check["signature"] and check["payload"]
    queries = [{"commit": COMMIT}] + [{"package": {"ecosystem": "PyPI", "name": name},
                                       "version": entry[0]} for name, entry in PYPI.items()]
    results = read_json("https://api.osv.dev/v1/querybatch", {"queries": queries})["results"]
    assert len(results) == len(queries)
    for query, result in zip(queries, results):
        assert not result.get("vulns"), ("advisory", query, [v["id"] for v in result["vulns"]])
    incoming = SDIST.parent
    incoming.mkdir()
    tools = Path("/tools")
    tools.mkdir()
    for name, (version, size, digest) in PYPI.items():
        filename = SDIST.name if name == "antlr4-python3-runtime" else f"{name}-{version}-py3-none-any.whl"
        release = read_json(f"https://pypi.org/pypi/{name}/{version}/json")
        row, = [row for row in release["urls"] if row["filename"] == filename]
        assert row["digests"]["sha256"] == digest and row["size"] == size
        assert urlsplit(row["url"]).hostname == "files.pythonhosted.org"
        artifact = incoming / filename
        fetch_file(row["url"], artifact, size, digest)
        if artifact != SDIST:
            with ZipFile(artifact) as wheel:
                assert all(tools in (tools / p).resolve().parents for p in wheel.namelist())
                wheel.extractall(tools)
    CHECKOUT.mkdir()
    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/NVIDIA-NeMo/Speech.git")
    git("config", "remote.origin.promisor", "true")
    git("config", "remote.origin.partialclonefilter", "blob:none")
    git("fetch", "-q", "--depth=1", "--filter=blob:none", "--no-tags", "origin", COMMIT)
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "nemo")
    git("checkout", "--quiet", "--detach", "FETCH_HEAD")
    assert git("rev-parse", "HEAD") == COMMIT and git("rev-parse", "HEAD^{tree}") == TREE
    for file, blob in {"LICENSE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
                       "THIRD-PARTY-NOTICES": "8f8b7cf04b41885587c07dcc1031b87a750c26e0"}.items():
        assert git("hash-object", file) == blob
        shutil.copyfile(CHECKOUT / file, LICENSES / file)
    git("config", "core.abbrev", "12")
    git("remote", "remove", "origin")
    assert sha_file(LICENSES / "model.txt") == "c05a26ed248da66d77c00437db1dc2d3cba1fe272058ed3acb22ed807f05f8cc"
    assert sha_file(LICENSES / "OpenMDW-1.1.txt") == "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"
    fetch_file("https://raw.githubusercontent.com/antlr/antlr4/e4c1a74c66bd5290364ea2b36c97cd724b247357/LICENSE.txt",
               LICENSES / "ANTLR-LICENSE.txt", 2699, "b1b379fcaf3219593a4c433feb1b35c780bed23fafaae440b1ae2771a9521e3a")
    model = Path("/upstream/model/Nemotron-3-Diarization.nemo")
    model.parent.mkdir()
    fetch_file(f"https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/{MODEL_REV}/{model.name}",
               model, 198676480, MODEL_HASH)
    print("NETH_RECOVER_FETCH", json.dumps({"provider_verified": COMMIT, "tree": TREE, "osv_queries": len(queries),
                                           "weight_bytes": model.stat().st_size, "weight_sha256": MODEL_HASH}), flush=True)


def disable_network():
    """Apply an inherited kernel socket filter to the unprivileged amd64 wheel builder."""
    assert platform.machine() == "x86_64" and sys.byteorder == "little" and os.geteuid() == 10001

    class Instruction(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("instructions", ctypes.POINTER(Instruction))]

    # Reject other syscall ABIs, then block sockets, socket pairs, sends and io_uring.
    ins = [Instruction(0x20, 0, 0, 4), Instruction(0x15, 1, 0, 0xc000003e), Instruction(0x06, 0, 0, 0x80000000),
           Instruction(0x20, 0, 0, 0), Instruction(0x35, 0, 1, 0x40000000), Instruction(0x06, 0, 0, 0x80000000)]
    for call in (41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 288, 299, 307, 425):
        ins.extend((Instruction(0x15, 0, 1, call), Instruction(0x06, 0, 0, 0x50000 | errno.EPERM)))
    ins.append(Instruction(0x06, 0, 0, 0x7fff0000))
    code = (Instruction * len(ins))(*ins)
    prog = Program(len(ins), code)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(prog), 0, 0):
        raise OSError(ctypes.get_errno(), "could not enforce the offline build")
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except PermissionError:
        return
    raise RuntimeError("offline wheel build retained network access")


def verify_wheel(wheel, epoch):
    digest = sha_file(wheel)
    assert digest == EXPECTED[wheel.name], (wheel.name, digest, EXPECTED[wheel.name])
    nemo = wheel.name == NEMO_WHEEL
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        assert len(set(names)) == len(names) and all(not n.startswith("/") and ".." not in PurePosixPath(n).parts for n in names)
        record, = [name for name in names if name.endswith(".dist-info/RECORD")]
        meta = message_from_bytes(archive.read(record.rpartition("/")[0] + "/METADATA"))
        identity = ("nemo-toolkit", "3.1.0+02ed29300b28") if nemo else ("antlr4-python3-runtime", "4.9.3")
        assert (meta["Name"].replace("_", "-").lower(), meta["Version"]) == identity
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert len(rows) == len(names) and {r[0] for r in rows} == set(names)
        for name, encoded, size in rows:
            if name == record:
                assert encoded == size == ""
            else:
                data = archive.read(name)
                assert encoded == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                assert int(size) == len(data)
        date, = {item.date_time for item in archive.infolist()}
        assert date == time.gmtime(epoch - epoch % 2)[:6], ("wheel ZIP timestamp mismatch", date, epoch)
        prefix = "nemo/" if nemo else "antlr4/"
        modules = {name: archive.read(name) for name in names if name.startswith(prefix) and name.endswith(".py")}
        if nemo:
            assert len(modules) == 792 and all((CHECKOUT / key).read_bytes() == value for key, value in modules.items())
        else:
            with tarfile.open(SDIST, "r:gz") as tar:
                sources = {"antlr4/" + member.name.split("/src/antlr4/", 1)[1]: tar.extractfile(member).read()
                           for member in tar.getmembers() if member.isfile() and "/src/antlr4/" in member.name and member.name.endswith(".py")}
            assert len(modules) == 56 and modules == sources
    return {"file": wheel.name, "sha256": digest, "zip_utc": list(date), "record_rows": len(rows),
            "source_python_modules": len(modules)}


def build():
    disable_network()
    nemo_epoch = int(git("show", "-s", "--format=%ct", "HEAD"))
    env = {**os.environ, "HOME": str(WORK), "TMPDIR": str(WORK), "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0",
           "PYTHONPATH": "/tools", "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": os.devnull}
    pairs = ((NEMO_WHEEL, CHECKOUT, nemo_epoch, Path("/upstream/wheels")),
             (ANTLR_WHEEL, SDIST, 1636502400, Path("/wheelhouse")))
    for name, source, epoch, out in pairs:
        receipts = []
        for number in (1, 2):
            stage = WORK / f"{name.split('-', 1)[0]}-{number}"
            stage.mkdir()
            if source == CHECKOUT:
                git("clean", "-ffdqx")
            subprocess.run([sys.executable, "-m", "pip", "--isolated", "wheel", "--no-build-isolation", "--no-deps",
                            "--no-index", "--no-cache-dir", "--wheel-dir", str(stage), str(source)],
                           cwd=stage, env={**env, "SOURCE_DATE_EPOCH": str(epoch)}, check=True)
            receipts.append(verify_wheel(stage / name, epoch))
            if number == 1:
                shutil.copyfile(stage / name, out / name)
        assert receipts[0] == receipts[1]
        print("NETH_RECOVER_WHEEL", json.dumps({**receipts[0], "two_clean_builds": True, "build_uid": os.geteuid(),
                                                "socket_seccomp": True}), flush=True)


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]]()
