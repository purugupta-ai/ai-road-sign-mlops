"""Every pinned package (name==version) in the requirements files must be installed at that version."""
import re
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(p for p in ROOT.glob("requirements*.txt") if p.name not in ("requirements-lock.txt", "requirements-all.txt", "requirements.txt"))
PIN = re.compile(r"^\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*==\s*([^\s;#]+)")


def pins():
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            match = PIN.match(line)
            if match:
                yield path.name, match.group(1), match.group(3)


@pytest.mark.parametrize("file,name,version", list(pins()) or [pytest.param("-", "-", "-", marks=pytest.mark.skip(reason="no pinned requirements"))])
def test_installed_version_matches_the_pin(file, name, version):
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        pytest.fail(f"{name} is pinned in {file} but not installed")
    assert installed.split("+")[0] == version.split("+")[0], f"{name}: {file} pins {version}, installed {installed}"


def test_the_combined_file_includes_every_layer():
    combined = ROOT / "requirements.txt"
    if not combined.is_file():                      # before the rename of requirements-all.txt
        combined = ROOT / "requirements-all.txt"
    text = combined.read_text(encoding="utf-8")
    for layer in FILES:
        if layer.name.startswith("requirements-docker-"):      # what a container image installs; not part of the laptop environment
            continue
        assert f"-r {layer.name}" in text or layer.name == "requirements-serve.txt", f"{layer.name} is not included"
