from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import RELEASE
from .sources import file_record, save_json

INVENTORY = "integrity_manifest.json"
EXTENSIONS = {".json", ".txt", ".py", ".yaml", ".yml", ".toml"}
PLAIN = {"Dockerfile", "LICENSE", "README.md", ".dockerignore", ".gitignore"}
ENTRYPOINTS = {
    "audit",
    "training",
    "reconciliation",
    "crosscheck",
    "longitudinal",
    "endpoints",
    "acquisition",
    "archive",
    "development",
    "integrity",
    "verification",
}


def members(root: Path) -> list[Path]:
    items = []
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("Unexpected symlink")
        if file.is_dir():
            if file.relative_to(root).as_posix() not in {"code", "code/lung_twin"}:
                raise ValueError("Unregistered directory")
            continue
        if file == root / INVENTORY:
            continue
        if file.name not in PLAIN and file.suffix not in EXTENSIONS:
            raise ValueError("Unexpected file type in release")
        if file.suffix == ".py" and not file.is_relative_to(root / "code"):
            raise ValueError("Code outside the implementation directory")
        items.append(file)
    return items


def source_lines(text: str) -> set[int]:
    tokens = tokenize.generate_tokens(io.StringIO(text).readline)
    active = set()
    for item in tokens:
        if item.type == tokenize.COMMENT:
            raise ValueError("Unexpected comment")
        if item.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING):
            for index in range(item.start[0], item.end[0] + 1):
                active.add(index)
    return active


def definitions(path: Path) -> dict[str, tuple[int, int]]:
    unit = ast.parse(path.read_text())
    spans = {}
    for item in unit.body:
        if isinstance(item, (ast.ClassDef, ast.FunctionDef)):
            spans[item.name] = (item.lineno, item.end_lineno or item.lineno)
            if isinstance(item, ast.ClassDef):
                for method in item.body:
                    if isinstance(method, ast.FunctionDef):
                        spans[item.name + "." + method.name] = (
                            method.lineno,
                            method.end_lineno or method.lineno,
                        )
    return spans


def verify_references(root: Path) -> dict[str, int]:
    mapping = json.loads((root / "claim_to_code.json").read_text())
    claims = mapping["claims"]
    names = [claim["id"] for claim in claims]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate claim")
    required = {
        f"{prefix}{index}"
        for prefix, n in (("E", 30), ("T", 13), ("A", 14))
        for index in range(1, n + 1)
    }
    if not required.issubset(names):
        raise ValueError("Incomplete equation, table or perturbation coverage")
    sources = {
        file.relative_to(root).as_posix(): definitions(file)
        for file in (root / "code").rglob("*.py")
    }
    count = 0
    for claim in claims:
        if not claim["location"] or not claim["targets"] or not claim["statement"]:
            raise ValueError("Missing claim context")
        for target in claim["targets"]:
            span = sources[target["file"]][target["symbol"]]
            if tuple(target["lines"]) != span:
                raise ValueError("Stale claim location for " + claim["id"])
            count += 1
    return {"claims": len(names), "references": count}


def url_register(root: Path) -> dict[str, int]:
    lines = (root / "dataset_urls.txt").read_text().splitlines()
    metadata = json.loads((root / "source_register.json").read_text())
    referenced = {int(item["line"]) for item in metadata["collections"] if "line" in item}
    referenced.update(
        item["metadata_line"] for item in metadata["collections"] if "metadata_line" in item
    )
    referenced.update(v["url_line"] for v in metadata["tables"].values() if "url_line" in v)
    referenced.add(metadata["structure_set"]["line"])
    referenced.update(group["line"] for group in metadata["spatial_sample"]["series_groups"])
    if referenced != set(range(1, len(lines) + 1)) or len(lines) != len(set(lines)):
        raise ValueError("Unused or repeated dataset location")
    for address in lines:
        parts = urlsplit(address)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.fragment
        ):
            raise ValueError("Invalid public dataset reference")
    return {"dataset_locations": len(lines)}


def dependencies(root: Path) -> dict[str, int]:
    package = root / "code" / "lung_twin"
    graph: dict[str, set[str]] = {}
    for file in package.glob("*.py"):
        name = file.stem
        node = ast.parse(file.read_text())
        graph[name] = {
            imp.module
            for imp in ast.walk(node)
            if isinstance(imp, ast.ImportFrom) and imp.level == 1 and imp.module
        }
        if name in ENTRYPOINTS and "main" not in definitions(file):
            raise ValueError("Missing command entry")
    pending = list(ENTRYPOINTS)
    visited = {"__init__"}
    while pending:
        entry = pending.pop()
        if entry not in visited:
            visited.add(entry)
            pending.extend(graph[entry])
    if visited != set(graph):
        raise ValueError("Unreferenced module in package")
    return {"modules": len(graph), "commands": len(ENTRYPOINTS)}


def inspect_bodies(unit: ast.Module) -> list[str]:
    results = []
    for block in ast.walk(unit):
        if isinstance(block, ast.Pass):
            raise ValueError("Unexpected inactive implementation")
        if isinstance(block, ast.If) and isinstance(block.test, ast.Constant):
            raise ValueError("Constant conditional")
        if not isinstance(block, ast.FunctionDef):
            continue
        if len(block.body) == 1:
            line = block.body[0]
            if isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant):
                raise ValueError("Empty function")
            if isinstance(line, ast.Return) and (
                line.value is None or isinstance(line.value, ast.Constant)
            ):
                raise ValueError("Constant-only function")
        structure = ast.dump(ast.Module(body=block.body, type_ignores=[]))
        results.append(hashlib.sha256(structure.encode()).hexdigest())
    return results


def code_audit(paths: list[Path]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    functions: Counter[str] = Counter()
    sequences: Counter[tuple[str, ...]] = Counter()
    for file in paths:
        if file.suffix != ".py":
            continue
        text = file.read_text()
        unit = ast.parse(text)
        active = source_lines(text)
        lines = text.splitlines()
        kept = [
            line.strip()
            for i, line in enumerate(lines, 1)
            if i in active and any(c.isalnum() for c in line)
        ]
        counts["package"] += len(kept)
        functions.update(inspect_bodies(unit))
        sequences.update(tuple(kept[i : i + 9]) for i in range(len(kept) - 8))
    clones = sum(v > 1 for v in functions.values())
    windows = sum(v > 1 for v in sequences.values())
    if clones or windows:
        raise ValueError("Repeated body or repeated run of nine source lines")
    return {
        "package_lines": counts["package"],
        "active_lines": counts.total(),
        "functions": functions.total(),
        "duplicate_bodies": clones,
        "duplicate_windows": windows,
    }


def text_audit(paths: list[Path]) -> None:
    absolute = re.compile(r"(?<![\w:/.])/(?:[\w.~-]+/){2,}")
    credentials = re.compile(r"(?i)(?:password|api[_-]?key|access[_-]?token)\s*=\s*['\"][^'\"]{8,}")
    mailbox = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
    for path in paths:
        raw = path.read_text(encoding="utf8")
        if "\x00" in raw or credentials.search(raw) or mailbox.search(raw):
            raise ValueError("Review sensitive text in " + path.name)
        if path.name != "dataset_urls.txt" and (absolute.search(raw) or "https" + "://" in raw):
            raise ValueError("Unexpected location in " + path.name)
        if path.suffix == ".json":
            json.loads(raw, parse_constant=reject_nonfinite)


def reject_nonfinite(value: str) -> None:
    raise ValueError("Invalid JSON numeric value " + value)


def index(root: Path) -> dict[str, Any]:
    paths = members(root)
    text_audit(paths)
    files = {p.relative_to(root).as_posix(): file_record(p) for p in paths}
    if len({item["sha256"] for item in files.values()}) != len(files):
        raise ValueError("Duplicate release files")
    counts = {
        **code_audit(paths),
        **dependencies(root),
        **url_register(root),
        **verify_references(root),
    }
    return {
        "scope": "Every distributed file except this inventory. Hash each file as bytes.",
        "line_rule": "Python source rows containing a name, number or literal with alphanumeric content. Excludes blank, punctuation-only and comment lines.",
        "counts": counts,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify source coverage and release digests")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    inventory = index(RELEASE)
    target = RELEASE / INVENTORY
    if args.write:
        save_json(target, inventory)
    elif inventory != json.loads(target.read_text()):
        raise ValueError("Release contents differ from the recorded inventory")


if __name__ == "__main__":
    main()
