#!/usr/bin/env python3
"""Swap exact black and white in a vector PDF while preserving other colors."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


BLACK = "rgb(0%, 0%, 0%)"
WHITE = "rgb(100%, 100%, 100%)"
PLACEHOLDER = "__STINGRAY_COLOR_SWAP__"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def require_command(command: str) -> str:
    path = shutil.which(command)
    if path is None:
        raise FileNotFoundError(f"Required command is unavailable: {command}")
    return path


def swap_black_and_white(source: Path, output: Path) -> None:
    """Swap black and white in SVG presentation attributes."""

    tree = ET.parse(source)
    root = tree.getroot()
    for element in root.iter():
        for attribute, value in list(element.attrib.items()):
            if BLACK not in value and WHITE not in value:
                continue
            element.set(
                attribute,
                value.replace(BLACK, PLACEHOLDER)
                .replace(WHITE, BLACK)
                .replace(PLACEHOLDER, WHITE),
            )
    tree.write(output, encoding="utf-8", xml_declaration=True)


def main() -> None:
    args = parse_args()
    input_pdf = args.input.expanduser().resolve()
    output_pdf = args.output.expanduser().resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    pdftocairo = require_command("pdftocairo")
    rsvg_convert = require_command("rsvg-convert")
    with TemporaryDirectory(prefix="dark-pdf-") as temporary:
        temporary_root = Path(temporary)
        source_svg = temporary_root / "source.svg"
        dark_svg = temporary_root / "dark.svg"
        subprocess.run(
            [pdftocairo, "-svg", str(input_pdf), str(source_svg)],
            check=True,
        )
        swap_black_and_white(source_svg, dark_svg)
        subprocess.run(
            [
                rsvg_convert,
                "--format=pdf",
                f"--output={output_pdf}",
                str(dark_svg),
            ],
            check=True,
        )

    print(f"saved: {output_pdf}")


if __name__ == "__main__":
    main()
