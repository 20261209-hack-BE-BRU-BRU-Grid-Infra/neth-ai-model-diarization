"""Write public PyPI package identities for advisory checks without installing packages."""

import json
import re
import sys
import tomllib
from pathlib import Path

PROJECT = "neth-ai-model-diarization"
PYPI = {"registry": "https://pypi.org/simple"}
CPU_INDEX = {"registry": "https://download.pytorch.org/whl/cpu"}
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# uv writes normalized public PEP 440 versions. Local versions identify builds.
PUBLIC = re.compile(r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?")


def native_origin(name, version, source, wheels):
    path = Path(__file__).with_name("native-origins.json")
    origins = json.loads(path.read_text())
    origin = origins[name]
    wheel_path = "wheels/" + origin["filename"]
    if version != origin["version"] or source != {"path": wheel_path}:
        raise ValueError("Unexpected native wheel identity for " + name)
    if wheels != [{"filename": origin["filename"], "hash": "sha256:" + origin["sha256"]}]:
        raise ValueError("Native wheel does not match its exact audited artifact")
    return origin


def public_version(name, version, source):
    if name == "torch" and source == CPU_INDEX and version.endswith("+cpu"):
        version = version.removesuffix("+cpu")
    elif source != PYPI or name == "torch":
        raise ValueError(f"Unexpected source for {name}")
    if not PUBLIC.fullmatch(version):
        raise ValueError(f"Unsupported public version for {name}")
    return version


def requirements(lock):
    if lock.get("version") != 1 or not isinstance(lock.get("package"), list):
        raise ValueError("Expected a version 1 uv lockfile")
    found_root = False
    packages = {}
    seen = set()
    for row in lock["package"]:
        name, version, source = row["name"], row["version"], row["source"]
        if not NAME.fullmatch(name) or name in seen:
            raise ValueError(f"Invalid or ambiguous package identity: {name!r}")
        seen.add(name)
        if name == PROJECT:
            if found_root or source != {"virtual": "."} or not PUBLIC.fullmatch(version):
                raise ValueError("Unexpected local project identity")
            found_root = True
            continue
        if name in {"nemo-toolkit", "antlr4-python3-runtime"}:
            native_origin(name, version, source, row.get("wheels", []))
            # NeMo is unreleased upstream Git content, checked by audit_native.py.
            if name == "antlr4-python3-runtime":
                packages[name] = version
        else:
            packages[name] = public_version(name, version, source)
    if not found_root or "torch" not in packages or not {"nemo-toolkit", "antlr4-python3-runtime"} <= seen:
        raise ValueError("Incomplete product lock or missing pinned native package")
    return [f"{name}=={version}" for name, version in sorted(packages.items())]


def self_test():
    def row(name, version, source):
        return {"name": name, "version": version, "source": source}

    local = row(PROJECT, "0.1.0", {"virtual": "."})
    cpu = row("torch", "2.15.0+cpu", CPU_INDEX)
    origins = json.loads(Path(__file__).with_name("native-origins.json").read_text())
    def local_wheel(name):
        metadata = origins[name]
        return dict(row(name, metadata["version"], {"path": "wheels/" + metadata["filename"]}),
                    wheels=[{"filename": metadata["filename"], "hash": "sha256:" + metadata["sha256"]}])
    antlr = local_wheel("antlr4-python3-runtime")
    nemo = local_wheel("nemo-toolkit")
    deps = [local, cpu, row("numpy", "2.5.5", PYPI), antlr, nemo]
    if requirements({"version": 1, "package": deps}) != ["antlr4-python3-runtime==4.9.3", "numpy==2.5.5", "torch==2.15.0"]:
        raise AssertionError("CPU public version projection failed")
    invalid = [
        deps[:-1], deps[:-2] + [nemo], deps[:-1] + [dict(nemo, wheels=[{"hash":"sha256:bad"}])],
        deps + [cpu], [cpu], [local], deps + [local], [local, row("torch", "2.15.0", PYPI)],
        [local, row("torch", "2.15.0+cuda", CPU_INDEX)],
        deps + [row("unsafe", "1.0", {"git": "git+https://invalid.invalid/x"})],
        deps + [row("inject\n--index-url", "1.0", PYPI)], deps + [row("a", "1.0\n--requirement", PYPI)],
        deps + [row("a", "1.0+local", PYPI)], deps + [row("a", "1.0", {"virtual": "."})],
    ]
    for rows in invalid:
        try:
            requirements({"version": 1, "package": rows})
        except ValueError:
            continue
        raise AssertionError("Unsupported lockfile fixture was accepted")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 2:
        with Path(sys.argv[1]).open("rb") as stream:
            print(*requirements(tomllib.load(stream)), sep="\n")
    else:
        raise SystemExit("Usage: audit_lock.py <uv.lock> | --self-test")
