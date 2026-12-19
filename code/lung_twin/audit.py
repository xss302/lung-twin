from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from . import PROTOCOL
from .contours import image_audit
from .courses import radiation, surgical
from .pairing import exhaustive
from .records import primary
from .sources import inputs, save_json


def analyze(root: Path, fetch: bool = False, structures: bool = True) -> dict[str, Any]:
    config = OmegaConf.load(PROTOCOL)
    result = {
        "receipt": inputs(root, fetch, structures),
        "acrin": primary(root, config.reported),
        "sbrt": radiation(root / "s1.xlsx", config.reported),
        "surgery": surgical(root / "surgery.xlsx"),
        "game": exhaustive(),
    }
    if structures:
        result["images"] = image_audit(root, config.archive)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the clinical and acquisition tables")
    parser.add_argument("directory", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    save_json(args.summary, analyze(args.directory, args.fetch, not args.tables_only))


if __name__ == "__main__":
    main()
