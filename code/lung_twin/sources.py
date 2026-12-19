from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import IncompleteRead
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from uuid import UUID
from xml.etree import ElementTree

from . import RELEASE

TRANSFER_ERRORS = (OSError, IncompleteRead)


@contextmanager
def atomic(file: Path) -> Iterator[Path]:
    file.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=file.parent, delete=False) as handle:
        scratch = Path(handle.name)
    try:
        yield scratch
        with scratch.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(scratch, file)
    finally:
        scratch.unlink(missing_ok=True)


def save_json(file: Path, value: object) -> None:
    with atomic(file) as temp:
        temp.write_text(
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf8",
        )


def digest(file: Path) -> str:
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_record(file: Path) -> dict[str, Any]:
    return {"sha256": digest(file), "bytes": file.stat().st_size}


def structure_record(folder: Path) -> dict[str, Any]:
    records = [file_record(f) for f in folder.rglob("*.dcm")]
    hashes = sorted(row["sha256"] for row in records)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate DICOM objects")
    payload = (json.dumps(hashes, indent=2) + "\n").encode()
    return {
        "files": len(records),
        "bytes": sum(row["bytes"] for row in records),
        "sorted_digest_list_sha256": hashlib.sha256(payload).hexdigest(),
    }


def read_public(address: str, limit: int) -> bytes:
    info = urlsplit(address)
    if info.scheme != "https" or info.username or info.password or not info.hostname:
        raise ValueError("Expected a public source")
    with urlopen(address, timeout=60) as answer:
        if urlsplit(answer.geturl()).scheme != "https":
            raise ValueError("Unprotected redirect")
        payload: bytes = answer.read(limit + 1)
    if not 0 < len(payload) <= limit:
        raise ValueError("Unexpected response size")
    return payload


@dataclass(frozen=True)
class PublicPlane:
    address: str
    size: int
    etag: str

    def materialize(self, file: Path) -> None:
        if file.is_symlink():
            raise ValueError("Unexpected link in image destination")
        if file.exists():
            body = file.read_bytes()
        else:
            for attempt in range(4):
                try:
                    body = read_public(self.address, self.size)
                    break
                except TRANSFER_ERRORS:
                    if attempt == 3:
                        raise OSError("Indexed DICOM download failed") from None
                    time.sleep(2**attempt)
        if (
            len(body) != self.size
            or hashlib.md5(body, usedforsecurity=False).hexdigest() != self.etag
        ):
            raise ValueError("Object integrity failure")
        if not file.exists():
            with atomic(file) as target:
                target.write_bytes(body)


def objects_in_series(base: str, identifier: str, expected: int) -> list[PublicPlane]:
    prefix = str(UUID(identifier)) + "/"
    listing = read_public(base + "?" + urlencode({"prefix": prefix}), 2_000_000)
    root = ElementTree.fromstring(listing)
    objects = root.findall("{*}Contents")
    if len(objects) != expected or root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete or ambiguous series listing")
    items = {}
    for obj in objects:
        key = obj.findtext("{*}Key", "")
        if key in items or key != prefix + str(UUID(Path(key).stem)) + ".dcm":
            raise ValueError("Unexpected object location")
        size = int(obj.findtext("{*}Size", "0"))
        if not 0 < size <= 64000000:
            raise ValueError("Unexpected object size")
        items[key] = PublicPlane(base + key, size, obj.findtext("{*}ETag", "").strip('"'))
    return [items[key] for key in sorted(items)]


def fetch_contours(root: Path, base: str) -> None:
    from .contours import plans
    from .records import load_series

    for item in plans(load_series(root, "4d_lung")):
        output = root / "rt" / (str(UUID(item.object_prefix)) + ".dcm")
        if not output.exists():
            objects_in_series(base, item.object_prefix, 1)[0].materialize(output)


def inputs(root: Path, fetch: bool, structures: bool) -> dict[str, Any]:
    register = json.loads((RELEASE / "source_register.json").read_text())
    urls = (RELEASE / "dataset_urls.txt").read_text().splitlines()
    received = {}
    for name, spec in register["tables"].items():
        if Path(name).name != name:
            raise ValueError("Invalid table name")
        path = root / name
        expected = spec["file"]
        if fetch and not path.exists():
            if name == "series.parquet":
                body = files("idc_index_data").joinpath("idc_index.parquet").read_bytes()
            else:
                body = read_public(urls[spec["url_line"] - 1], expected["bytes"])
            with atomic(path) as target:
                target.write_bytes(body)
                if file_record(target) != expected:
                    raise ValueError("Unexpected source version")
        received[name] = file_record(path)
        if received[name] != expected:
            raise ValueError("Table differs from the audited release")
    if structures:
        if (
            fetch
            and len(list((root / "rt").glob("*.dcm")))
            != register["structure_set"]["files"]["files"]
        ):
            fetch_contours(root, urls[register["structure_set"]["line"] - 1].split("?")[0])
        received["structures"] = structure_record(root / "rt")
        if received["structures"] != register["structure_set"]["files"]:
            raise ValueError("Incomplete or changed structure set")
    return received
