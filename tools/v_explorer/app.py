"""Interactive explorer for VFI outputs (strict production runs)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils_load_run import load_run


AXIS_ORDER = ("b", "d", "lam", "ze", "n", "q")
AXIS_LABELS = {
    "b": "b (net foreign assets)",
    "d": "d (transformed policy)",
    "lam": "lam (Lagrange multiplier)",
    "ze": "ze (risk expectations)",
    "n": "n (shock)",
    "q": "q (shock)",
}


st.set_page_config(page_title="VFI Explorer", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;600&family=Space+Grotesk:wght@400;600&display=swap');
    :root {
        --bg: #f6f4ef;
        --panel: #ffffff;
        --ink: #1b1f24;
        --muted: #5c6570;
        --accent: #2f5f8f;
        --grid: #e2e5ea;
    }
    html, body, [class*="st-"] {
        font-family: "IBM Plex Sans", sans-serif !important;
        color: var(--ink);
    }
    .stApp {
        background: radial-gradient(1200px 600px at 10% 10%, #f9fafb 0%, var(--bg) 55%, #eef1f5 100%);
    }
    .block-container {
        max-width: 1050px;
        margin-left: auto;
        margin-right: auto;
        padding-top: 2rem;
    }
    .vfi-card {
        background: var(--panel);
        border: 1px solid #e7eaef;
        border-radius: 16px;
        padding: 14px 18px;
        box-shadow: 0 8px 24px rgba(20, 28, 40, 0.08);
    }
    .vfi-card h3 {
        font-family: "Space Grotesk", sans-serif;
        margin: 0 0 6px 0;
        font-size: 18px;
        letter-spacing: 0.2px;
    }
    .vfi-card p {
        margin: 0;
        color: var(--muted);
        font-size: 14px;
    }
    .vfi-subtitle {
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_run_cached(run_dir: str) -> Dict[str, object]:
    return load_run(run_dir)


def _validate_grids(V: np.ndarray, grids: Dict[str, np.ndarray]) -> None:
    """Validate that grid lengths match V.shape dimensions."""
    for i, name in enumerate(AXIS_ORDER):
        expected = V.shape[i]
        actual = grids[name].size
        if actual != expected:
            raise ValueError(
                f"Grid length mismatch for axis '{name}': "
                f"V.shape[{i}]={expected} but grid_{name}.size={actual}"
            )


def value_to_index(grid: np.ndarray, v: float) -> int:
    """Find index of grid value closest to v."""
    return int(np.argmin(np.abs(grid - v)))


def _mid_value(grid: np.ndarray) -> float:
    """Return the middle grid value."""
    return float(grid[grid.size // 2])


def _build_slice(
    V: np.ndarray,
    grids: Dict[str, np.ndarray],
    x_axis: str,
    values: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a 1D slice of V along x_axis, fixing other dimensions at given values."""
    axis_idx = AXIS_ORDER.index(x_axis)
    indices = [value_to_index(grids[name], values[name]) for name in AXIS_ORDER]
    indices[axis_idx] = slice(None)
    slice_vals = V[tuple(indices)]
    return grids[x_axis], slice_vals


def _state_summary(values: Dict[str, float], grids: Dict[str, np.ndarray]) -> str:
    """Build a compact summary of selected state (value + index)."""
    parts = []
    for name in AXIS_ORDER:
        val = values[name]
        idx = value_to_index(grids[name], val)
        parts.append(f"{name}={val:.4f} (i={idx})")
    return " | ".join(parts)


def _ensure_state(grids: Dict[str, np.ndarray]) -> None:
    """Initialize session state with midpoint grid values."""
    for name in AXIS_ORDER:
        key = f"val_{name}"
        if key not in st.session_state:
            st.session_state[key] = _mid_value(grids[name])
    if "x_axis" not in st.session_state:
        st.session_state["x_axis"] = "b"


def _apply_midpoints(grids: Dict[str, np.ndarray]) -> None:
    """Reset all dimensions to midpoint values."""
    for name in AXIS_ORDER:
        st.session_state[f"val_{name}"] = _mid_value(grids[name])


def _apply_preset(preset_name: str, grids: Dict[str, np.ndarray]) -> None:
    """Apply a preset (midpoints, low/high extremes)."""
    if preset_name == "midpoints":
        _apply_midpoints(grids)
        return
    if preset_name == "low-b":
        st.session_state["val_b"] = float(grids["b"][0])
    if preset_name == "high-b":
        st.session_state["val_b"] = float(grids["b"][-1])
    if preset_name == "low-ze":
        st.session_state["val_ze"] = float(grids["ze"][0])
    if preset_name == "high-ze":
        st.session_state["val_ze"] = float(grids["ze"][-1])


def main() -> None:
    st.title("Value Function Explorer")
    st.markdown("Explore high-dimensional VFI outputs with precise grid controls.")

    with st.sidebar:
        st.header("Controls")
        run_dir = st.text_input("Run directory", value="./run")

        if st.button("Reset to midpoints"):
            st.session_state["reset_requested"] = True

        cols = st.columns(5)
        preset_map = [
            ("midpoints", "midpoints"),
            ("low-b", "low-b"),
            ("high-b", "high-b"),
            ("low-ze", "low-ze"),
            ("high-ze", "high-ze"),
        ]
        for col, (label, key) in zip(cols, preset_map):
            if col.button(label):
                st.session_state["preset_requested"] = key

    with st.spinner("Loading run artifacts..."):
        try:
            run_data = load_run_cached(run_dir)
        except Exception as e:
            st.error(f"Could not load run directory: {e}")
            st.stop()

    grids = run_data["grids"]
    V = run_data["V_final"]

    try:
        _validate_grids(V, grids)
    except ValueError as e:
        st.error(f"Grid validation failed: {e}")
        st.stop()

    _ensure_state(grids)

    if st.session_state.pop("reset_requested", False):
        _apply_midpoints(grids)
    if "preset_requested" in st.session_state:
        _apply_preset(st.session_state.pop("preset_requested"), grids)

    with st.sidebar:
        x_axis = st.selectbox(
            "x-axis",
            options=list(AXIS_ORDER),
            format_func=lambda name: AXIS_LABELS[name],
            index=list(AXIS_ORDER).index(st.session_state["x_axis"]),
        )
        st.session_state["x_axis"] = x_axis

        fix_shocks = st.toggle("Fix shocks at median", value=True)
        if fix_shocks:
            st.session_state["val_n"] = _mid_value(grids["n"])
            st.session_state["val_q"] = _mid_value(grids["q"])

        tight_y = st.toggle("Tight y-range", value=False)

        with st.expander("Run summary", expanded=False):
            st.write(f"**V.shape**: {V.shape}")
            st.write("**Grids**:")
            for name in AXIS_ORDER:
                grid = grids[name]
                st.write(f"  - {name}: length={grid.size}, min={grid.min():.4f}, max={grid.max():.4f}")
            st.write("**Axis order**: (b, d, lam, ze, n, q)")

        st.markdown("**Grid Controls**")
        
        # Row 1: b | d
        col1, col2 = st.columns(2)
        for col, name in zip([col1, col2], ["b", "d"]):
            if name == x_axis:
                continue
            with col:
                val_key = f"val_{name}"
                grid = grids[name]
                current_val = st.session_state[val_key]
                idx = value_to_index(grid, current_val)
                label = f"{name} (i={idx})"
                disabled = fix_shocks and name in ("n", "q")
                st.session_state[val_key] = st.select_slider(
                    label,
                    options=list(grid),
                    value=current_val,
                    disabled=disabled,
                    format_func=lambda v: f"{v:.4f}",
                    key=f"slider_{name}",
                )
        
        # Row 2: lam | ze
        col1, col2 = st.columns(2)
        for col, name in zip([col1, col2], ["lam", "ze"]):
            if name == x_axis:
                continue
            with col:
                val_key = f"val_{name}"
                grid = grids[name]
                current_val = st.session_state[val_key]
                idx = value_to_index(grid, current_val)
                label = f"{name} (i={idx})"
                disabled = fix_shocks and name in ("n", "q")
                st.session_state[val_key] = st.select_slider(
                    label,
                    options=list(grid),
                    value=current_val,
                    disabled=disabled,
                    format_func=lambda v: f"{v:.4f}",
                    key=f"slider_{name}",
                )
        
        # Row 3: n | q
        col1, col2 = st.columns(2)
        for col, name in zip([col1, col2], ["n", "q"]):
            if name == x_axis:
                continue
            with col:
                val_key = f"val_{name}"
                grid = grids[name]
                current_val = st.session_state[val_key]
                idx = value_to_index(grid, current_val)
                label = f"{name} (i={idx})"
                disabled = fix_shocks and name in ("n", "q")
                st.session_state[val_key] = st.select_slider(
                    label,
                    options=list(grid),
                    value=current_val,
                    disabled=disabled,
                    format_func=lambda v: f"{v:.4f}",
                    key=f"slider_{name}",
                )

    values = {name: float(st.session_state[f"val_{name}"]) for name in AXIS_ORDER}
    x_vals, v_slice = _build_slice(V, grids, x_axis, values)

    st.markdown(
        f"<div class='vfi-card'><h3>Selected State</h3><p>{_state_summary(values, grids)}</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='vfi-subtitle'>Axis order: (b, d, lam, ze, n, q). Slice vs {x_axis}.</div>",
        unsafe_allow_html=True,
    )

    tab_value, tab_policies = st.tabs(["Value", "Policies"])

    with tab_value:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=v_slice,
                mode="lines+markers",
                line=dict(color="#2f5f8f", width=2),
                marker=dict(size=6),
                hovertemplate=f"{x_axis}=%{{x:.4f}}<br>V=%{{y:.6f}}<extra></extra>",
            )
        )
        
        y_range = None
        if tight_y:
            y_min, y_max = v_slice.min(), v_slice.max()
            y_margin = (y_max - y_min) * 0.05
            y_range = [y_min - y_margin, y_max + y_margin]
        
        fig.update_layout(
            template="plotly_white",
            title=f"Value Function Slice<br><span style='font-size:12px;color:#5c6570;'>vs {AXIS_LABELS[x_axis]}</span>",
            xaxis_title=AXIS_LABELS[x_axis],
            yaxis_title="V",
            height=600,
            margin=dict(l=40, r=20, t=60, b=40),
            yaxis=dict(range=y_range) if y_range else {},
        )
        fig.update_xaxes(showgrid=True, gridcolor="#e2e5ea")
        fig.update_yaxes(showgrid=True, gridcolor="#e2e5ea")

        st.plotly_chart(fig, use_container_width=True)

    with tab_policies:
        st.info("Policy slices will appear here in Phase 3 once policy plots are added.")


if __name__ == "__main__":
    main()
