"""Zero-dependency stdlib PEP 517 / PEP 660 build backend for TRSD."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import zipfile

NAME = "trsd"
VERSION = "0.2.0"
DIST_INFO = f"{NAME}-{VERSION}.dist-info"
METADATA = (
    f"Metadata-Version: 2.1\n"
    f"Name: {NAME}\n"
    f"Version: {VERSION}\n"
    f"Summary: Tensor Rank Syndrome Decoding (TRSD v0.2) research reference and TZK2 prototype\n"
    f"Requires-Python: >=3.10\n"
)
WHEEL_META = (
    "Wheel-Version: 1.0\n"
    "Generator: trsd-stdlib-backend\n"
    "Root-Is-Purelib: true\n"
    "Tag: py3-none-any\n"
)


def _record_line(path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{path},sha256={digest},{len(data)}\n"


def get_requires_for_build_wheel(config_settings=None):
    return []


def get_requires_for_build_editable(config_settings=None):
    return []


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path(__file__).resolve().parent
    whl_name = f"{NAME}-{VERSION}-py3-none-any.whl"
    whl_path = Path(wheel_directory) / whl_name
    pth_name = f"{NAME}.pth"
    pth_data = (str(root) + "\n").encode("utf-8")
    meta_bytes = METADATA.encode("utf-8")
    wheel_bytes = WHEEL_META.encode("utf-8")

    records = [
        _record_line(pth_name, pth_data),
        _record_line(f"{DIST_INFO}/METADATA", meta_bytes),
        _record_line(f"{DIST_INFO}/WHEEL", wheel_bytes),
        f"{DIST_INFO}/RECORD,,\n",
    ]
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(pth_name, pth_data)
        zf.writestr(f"{DIST_INFO}/METADATA", meta_bytes)
        zf.writestr(f"{DIST_INFO}/WHEEL", wheel_bytes)
        zf.writestr(f"{DIST_INFO}/RECORD", "".join(records).encode("utf-8"))
    return whl_name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path(__file__).resolve().parent
    whl_name = f"{NAME}-{VERSION}-py3-none-any.whl"
    whl_path = Path(wheel_directory) / whl_name
    meta_bytes = METADATA.encode("utf-8")
    wheel_bytes = WHEEL_META.encode("utf-8")

    records = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pkg in ("src", "experiments"):
            for path in sorted((root / pkg).rglob("*.py")):
                rel = path.relative_to(root).as_posix()
                data = path.read_bytes()
                zf.writestr(rel, data)
                records.append(_record_line(rel, data))
        zf.writestr(f"{DIST_INFO}/METADATA", meta_bytes)
        records.append(_record_line(f"{DIST_INFO}/METADATA", meta_bytes))
        zf.writestr(f"{DIST_INFO}/WHEEL", wheel_bytes)
        records.append(_record_line(f"{DIST_INFO}/WHEEL", wheel_bytes))
        records.append(f"{DIST_INFO}/RECORD,,\n")
        zf.writestr(f"{DIST_INFO}/RECORD", "".join(records).encode("utf-8"))
    return whl_name
