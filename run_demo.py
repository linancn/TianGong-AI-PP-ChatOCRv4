"""Minimal CLI to run seal recognition using PP-ChatOCRv4."""

from __future__ import annotations

import argparse
from pathlib import Path

from seal_recognizer import SealRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seal recognition demo built on PaddleOCR PP-ChatOCRv4.",
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to the seal image to be analyzed.",
    )
    parser.add_argument(
        "--paddlex-config",
        type=Path,
        help="Optional custom PP-ChatOCRv4 configuration file.",
    )
    parser.add_argument(
        "--visualize-dir",
        type=Path,
        help="Directory to store visualization outputs (json and annotated images).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    recognizer = SealRecognizer(paddlex_config=args.paddlex_config)
    predictions = recognizer.recognize(
        image_path=args.image,
        visualize_dir=args.visualize_dir,
    )

    if not predictions:
        print("No seal text was detected.")
        return

    print(f"Detected {len(predictions)} seal text fragment(s):")
    for idx, pred in enumerate(predictions, start=1):
        polygon = pred.polygon if pred.polygon is not None else "N/A"
        bbox = pred.bbox if pred.bbox is not None else "N/A"
        print(
            f"[{idx}] text='{pred.text}' score={pred.score:.3f} polygon={polygon} bbox={bbox}"
        )


if __name__ == "__main__":
    main()
