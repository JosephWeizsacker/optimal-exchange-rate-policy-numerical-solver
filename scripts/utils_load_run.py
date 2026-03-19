"""Helpers to load saved VFI run artifacts without importing model code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def load_run(run_dir: str | Path) -> Dict[str, Any]:
    """Load a saved VFI run directory into a single dictionary."""
    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    data: Dict[str, Any] = {"run_dir": str(run_path)}

    v_path = run_path / "V_final.npy"
    data["V_final"] = np.load(v_path)

    history_path = run_path / "history.npy"
    data["history"] = np.load(history_path) if history_path.exists() else None

    meta_path = run_path / "meta.json"
    data["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else None

    grids_path = run_path / "grids.json"
    data["grids_info"] = json.loads(grids_path.read_text()) if grids_path.exists() else None

    grids: Dict[str, np.ndarray] = {}
    for name in ("b", "d", "lam", "ze", "n", "q"):
        grid_path = run_path / f"grid_{name}.npy"
        if not grid_path.exists():
            raise FileNotFoundError(f"Missing grid file: {grid_path}")
        grids[name] = np.load(grid_path)
    data["grids"] = grids

    # Load policy files if present
    policies: Dict[str, np.ndarray] = {}
    for name in ("ibprime", "isig2", "idprime", "ilamprime"):
        policy_path = run_path / f"policy_{name}.npy"
        if policy_path.exists():
            policies[name] = np.load(policy_path)
    data["policies"] = policies if policies else None

    return data
