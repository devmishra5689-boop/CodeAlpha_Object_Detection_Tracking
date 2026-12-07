"""
CodeAlpha Task 4: Object Detection and Tracking
YOLO11 + ByteTrack using Ultralytics.

Example:
    python app.py --source vtest.avi
    python app.py --source /content/vtest.avi --conf 0.30
"""

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect and track objects in a video using YOLO11."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("vtest.avi"),
        help="Path to the input video (default: vtest.avi).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="YOLO model/weights path (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        choices=("bytetrack.yaml", "botsort.yaml"),
        default="bytetrack.yaml",
        help="Tracking algorithm configuration (default: bytetrack.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold from 0.0 to 1.0 (default: 0.25).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/detect"),
        help="Parent folder for saved results (default: runs/detect).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="object_tracking",
        help="Name of the output run folder (default: object_tracking).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Validate user-provided settings before loading the model.
    if not args.source.is_file():
        print(f"ERROR: Input video was not found: {args.source}", file=sys.stderr)
        print("Check the file name or provide its full path with --source.",
              file=sys.stderr)
        return 1

    if not 0.0 <= args.conf <= 1.0:
        print("ERROR: --conf must be between 0.0 and 1.0.", file=sys.stderr)
        return 1

    if not args.name.strip():
        print("ERROR: --name cannot be empty.", file=sys.stderr)
        return 1

    output_dir = args.output / args.name

    try:
        print("Loading YOLO model...")
        model = YOLO(args.model)

        print(f"Input video: {args.source}")
        print(f"Tracker: {args.tracker}")
        print(f"Confidence threshold: {args.conf:.2f}")
        print("Starting object detection and tracking...")

        model.track(
            source=str(args.source),
            tracker=args.tracker,
            conf=args.conf,
            save=True,
            show=False,
            project=str(args.output),
            name=args.name,
            exist_ok=True,
            verbose=True,
        )

        print("\nTracking completed successfully.")
        print(f"Check the saved output in: {output_dir.resolve()}")
        return 0

    except Exception as error:
        print(f"\nERROR: Detection/tracking failed: {error}", file=sys.stderr)
        print(
            "Check that the video is readable, the model can be loaded, "
            "and the required packages are installed.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
