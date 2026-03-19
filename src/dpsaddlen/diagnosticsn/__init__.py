"""Diagnostics utilities for the refactor namespace.

Diagnostic functionality (I/O, plotting, profiling) lives in scripts/ rather
than in this package, to keep the solver package dependency-free and importable
without matplotlib or other visualization libraries.

  scripts/utils_load_run.py      — load saved VFI run artifacts
  scripts/run_full_vfi_howard.py — production run with convergence plots
  tools/v_explorer_dash/app.py   — interactive value function explorer
"""
