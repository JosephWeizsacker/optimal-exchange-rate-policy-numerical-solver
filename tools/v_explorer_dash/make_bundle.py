"""Package the Dash app and run artifacts into a zip bundle."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path


REQUIRED_FILES = [
    "V_final.npy",
    "meta.json",
    "grids.json",
    "history.npy",
]

REQUIRED_GRID_GLOB = "grid_*.npy"
OPTIONAL_POLICY_GLOB = "policy_*.npy"


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _ensure_run_files(run_dir: Path) -> list[Path]:
    missing = [name for name in REQUIRED_FILES if not (run_dir / name).exists()]
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(f"Missing required files in run_dir: {missing_str}")

    grid_files = sorted(run_dir.glob(REQUIRED_GRID_GLOB))
    if not grid_files:
        raise FileNotFoundError("Missing grid_*.npy files in run_dir")

    return grid_files


def build_bundle(run_dir: Path, out_zip: Path) -> None:
    run_dir = run_dir.resolve()
    out_zip = out_zip.resolve()

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    _ensure_run_files(run_dir)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        bundle_root = tmp_path / "v_explorer_dash"
        bundle_root.mkdir(parents=True, exist_ok=True)

        # Copy app files
        project_root = Path(__file__).resolve().parents[2]
        _copy_file(Path(__file__).parent / "app.py", bundle_root / "app.py")
        _copy_file(project_root / "scripts" / "utils_load_run.py", bundle_root / "utils_load_run.py")
        _copy_file(Path(__file__).parent / "requirements.txt", bundle_root / "requirements.txt")
        _copy_file(Path(__file__).parent / "README.txt", bundle_root / "README.txt")

        assets_dir = Path(__file__).parent / "assets"
        for asset in assets_dir.rglob("*"):
            if asset.is_file():
                relative = asset.relative_to(Path(__file__).parent)
                _copy_file(asset, bundle_root / relative)

        # Copy run artifacts
        run_out = bundle_root / "run"
        for name in REQUIRED_FILES:
            _copy_file(run_dir / name, run_out / name)

        for grid_file in run_dir.glob(REQUIRED_GRID_GLOB):
            _copy_file(grid_file, run_out / grid_file.name)

        for policy_file in run_dir.glob(OPTIONAL_POLICY_GLOB):
            _copy_file(policy_file, run_out / policy_file.name)

        # Create zip
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in bundle_root.rglob("*"):
                if file_path.is_file():
                    arcname = file_path.relative_to(bundle_root)
                    zf.write(file_path, arcname=arcname)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a VFI Explorer Dash zip bundle.")
    parser.add_argument(
        "--run_dir",
        required=True,
        help="Path to a saved run directory (e.g., out/production_vfi_howard_strict/...).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output zip path (e.g., v_explorer_dash.zip)",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_zip = Path(args.out)

    try:
        build_bundle(run_dir, out_zip)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Bundle created: {out_zip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
