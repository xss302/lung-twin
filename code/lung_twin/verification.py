from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import RELEASE
from .archive import visits
from .archive_review import verify_clinical, verify_pixels
from .audit import analyze
from .crosscheck import trace_checks
from .integrity import (
    code_audit,
    dependencies,
    members,
    text_audit,
    url_register,
    verify_references,
)
from .reconciliation import compare
from .sources import digest, save_json
from .training import settings

Result = dict[str, Any]


def execute(command: list[str], scratch: Path) -> Result:
    if not shutil.which(command[0]):
        return {"status": "BLOCKED", "reason": "Missing executable"}
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["RUFF_CACHE_DIR"] = str(scratch / "ruff")
    environment.setdefault("MYPY_CACHE_DIR", str(scratch / "mypy"))
    completed = subprocess.run(
        command, cwd=RELEASE / "code", env=environment, capture_output=True, check=False
    )
    return {
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "returncode": completed.returncode,
    }


def quality(scratch: Path) -> Result:
    commands = {
        "ruff": ["ruff", "check", "."],
        "black": ["black", "--check", "."],
        "isort": ["isort", "--check-only", "."],
        "mypy": ["mypy", "--strict", "lung_twin"],
    }
    result = {name: execute(command, scratch) for name, command in commands.items()}
    return result


def unavailable(reason: str) -> Result:
    return {"status": "NOT_RUN", "reason": reason}


def container_result(request: bool, scratch: Path) -> Result:
    if not shutil.which("docker"):
        return {"status": "BLOCKED", "reason": "Docker executable unavailable"}
    if not request:
        return unavailable("Build not requested")
    return execute(["docker", "build", "--file", "Dockerfile", ".."], scratch)


def replay(root: Path) -> Result:
    output = RELEASE / "observations.json"
    observations = analyze(root)
    save_json(output, observations)
    evidence = trace_checks(root, output)
    save_json(RELEASE / "numerical_review.json", evidence)
    targets = RELEASE / "code" / "published.json"
    differences = compare(output, targets)
    save_json(RELEASE / "agreement.json", differences)
    return {
        "tables": {
            "status": "PASS",
            "summary_sha256": digest(output),
            "source_files": len(observations["receipt"]) - 1,
            "structure_files": observations["receipt"]["structures"]["files"],
        },
        "numerical_review": {"status": evidence["status"], "tests": evidence["tests"]},
        "article_comparison": {
            "status": differences["status"],
            "checked": differences["checked"],
            "matched": differences["matched"],
            "discrepancies": differences["discrepancies"],
        },
    }


def report(data: Path, build: bool, images: Path | None = None) -> Result:
    actual = replay(data)
    config = settings()
    index = visits(data, config)
    clinical = verify_clinical(data, index, config)
    pixels = unavailable("Raw reference pairs not supplied")
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        if images is not None:
            pixels = verify_pixels(images, index, config, scratch)
        software = quality(scratch)
        software["container"] = container_result(build, scratch)
    files = members(RELEASE)
    text_audit(files)
    structure = {
        **dependencies(RELEASE),
        **verify_references(RELEASE),
        **url_register(RELEASE),
        **code_audit(files),
    }
    pending = {
        "full_protocol_training": unavailable(
            "The complete cohort and reviewed localization and registration are unavailable"
        ),
        "D2_H1": unavailable("Locked evaluation requires a completed frozen development run"),
        "H2": unavailable("No fitted imaging comparisons"),
        "H3_H4": unavailable("No reviewed longitudinal registration fields and airway masks"),
        "H5_population_transport": unavailable("Finite tests only. No fitted trajectories"),
        "ventilation_and_repeatability": unavailable("Acquisition census and metric tests only"),
        "multi_process_and_mixed_precision": unavailable(
            "Training verification uses one CPU process"
        ),
    }
    verified = actual["numerical_review"]["status"] == "PASS" and clinical["status"] == "PASS"
    return {
        "overall": "PARTIALLY_VERIFIED" if verified else "UNVERIFIED",
        "scope": "Public records and structures. The optional raw spatial test is a single engineering update with sample-only clipping. M0 uses all eligible D1 participants without requiring lesion localization. Neither test estimates the full imaging protocol.",
        "layer_one": {
            "mapping": {"status": "PASS", **structure},
            "reported_numbers": actual["article_comparison"],
            "engineering_decisions": "engineering_choices.json",
        },
        "layer_two": {
            "source_replay": actual["tables"],
            "clinical_linkage": clinical,
            "real_image_batch": pixels,
            "independent_checks": actual["numerical_review"],
            "tools": software,
        },
        "remaining": pending,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeat the data checks and software tests")
    parser.add_argument("data", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    result = report(args.data, args.build, args.images)
    save_json(RELEASE / "verification_report.json", result)


if __name__ == "__main__":
    main()
