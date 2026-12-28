"""Prepare an ordered sequence of undistorted RGB JPEGs with a shared focal length."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spansfm.photos import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Folder of JPEGs in capture order by filename"
    )
    parser.add_argument(
        "output", type=Path, help="New directory for images and input.json"
    )
    parser.add_argument(
        "--fx", required=True, type=float, help="Horizontal focal length in pixels"
    )
    parser.add_argument(
        "--fy", type=float, help="Vertical focal length, defaults to fx"
    )
    parser.add_argument(
        "--copy", action="store_true", help="Copy files instead of symlinking"
    )
    args = parser.parse_args()
    try:
        prepare(args.source, args.output, args.fx, args.fy, args.copy)
    except (ValueError, OSError) as error:
        parser.error(str(error))
