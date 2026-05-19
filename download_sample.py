"""
Prepare a small public MR DICOM sample set for smoke testing the viewer.

The clinical 4D Flow datasets used during development are intentionally not
stored in this repository. This helper copies lightweight MR examples shipped
with pydicom into data/sample_series.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from pydicom.data import get_testdata_file

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "sample_series"
SAMPLE_FILES = ["MR_small.dcm"]


def clear_existing_dicoms(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for dicom_path in output_dir.rglob("*.dcm"):
        dicom_path.unlink()
    for child in sorted((path for path in output_dir.rglob("*") if path.is_dir()), reverse=True):
        try:
            child.rmdir()
        except OSError:
            pass


def copy_sample_file(file_name: str, output_dir: Path) -> Path:
    source = get_testdata_file(file_name)
    if not source:
        raise RuntimeError(f"pydicom test data file is unavailable: {file_name}")

    source_path = Path(source)
    output_path = output_dir / file_name
    shutil.copy2(source_path, output_path)
    return output_path


def prepare_samples(output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clear_existing_dicoms(output_dir)
    saved_paths: list[Path] = []

    for file_name in SAMPLE_FILES:
        output_path = copy_sample_file(file_name, output_dir)
        print(f"Saved {output_path.name} ({output_path.stat().st_size // 1024} KB)")
        saved_paths.append(output_path)

    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare public MR DICOM samples for the MRI viewer.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination folder. Defaults to data/sample_series under the repository root.",
    )
    args = parser.parse_args()

    output_dir = args.output if args.output.is_absolute() else (PROJECT_ROOT / args.output)
    saved_paths = prepare_samples(output_dir.resolve())
    print(f"\nDone. Prepared {len(saved_paths)} files.")
    print(f"Load this folder in the app:\n  {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
