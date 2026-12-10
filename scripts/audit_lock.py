"""Write public PyPI package identities for advisory checks without installing packages."""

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
    for row in lock["package"]:
        name, version, source = row["name"], row["version"], row["source"]
        if not NAME.fullmatch(name) or name in packages:
            raise ValueError(f"Invalid or ambiguous package identity: {name!r}")
        if name == PROJECT:
            if found_root or source != {"virtual": "."} or not PUBLIC.fullmatch(version):
                raise ValueError("Unexpected local project identity")
            found_root = True
            continue
        packages[name] = public_version(name, version, source)
    if not found_root or "torch" not in packages:
        raise ValueError("Missing local project or PyTorch CPU in the lock")
    return [f"{name}=={version}" for name, version in sorted(packages.items())]


def self_test():
    def row(name, version, source):
        return {"name": name, "version": version, "source": source}

    local = row(PROJECT, "0.1.0", {"virtual": "."})
    cpu = row("torch", "2.15.0+cpu", CPU_INDEX)
    deps = [local, cpu, row("numpy", "2.5.5", PYPI)]
    if requirements({"version": 1, "package": deps}) != ["numpy==2.5.5", "torch==2.15.0"]:
        raise AssertionError("CPU public version projection failed")
    invalid = [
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
