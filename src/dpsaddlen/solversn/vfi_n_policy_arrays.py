"""Backward-compatible import shim."""
from dpsaddlen.solversn.vfin import vfi_n as _vfi_n


def vfi_n_policy_arrays(V0, state_grids, shock_grids, params, **kwargs):
    """Convenience wrapper: calls vfi_n with return_policy_arrays=True."""
    return _vfi_n(V0, state_grids, shock_grids, params, return_policy_arrays=True, **kwargs)
