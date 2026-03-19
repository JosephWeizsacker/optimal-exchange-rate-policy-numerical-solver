"""Professional Dash app for VFI exploration - Phase 2."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import dash
from dash import dcc, html, Input, Output, State
from dash.dependencies import ALL
import numpy as np
import plotly.graph_objects as go

try:
    from utils_load_run import load_run
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.utils_load_run import load_run


AXIS_ORDER = ("b", "d", "lam", "ze", "n", "q")
AXIS_LABELS = {
    "b": "b (net foreign assets)",
    "d": "d (transformed policy)",
    "lam": "λ (Lagrange multiplier)",
    "ze": "ze (risk expectations)",
    "n": "n (shock)",
    "q": "q (shock)",
}

# Policy name mappings
POLICY_LABELS = {
    "ibprime": "b' (next period b)",
    "isig2": "σ² (variance choice)",
    "idprime": "d' (next period d)",
    "ilamprime": "λ' (next period λ)",
}

# Mapping from policy to grid for value lookup
POLICY_TO_GRID = {
    "ibprime": "b",
    "idprime": "d",
    "ilamprime": "lam",
    "isig2": "sig2",  # Special case: will reconstruct
}

app = dash.Dash(__name__, suppress_callback_exceptions=True)


def value_to_index(grid: np.ndarray, v: float) -> int:
    """Find index of grid value closest to v."""
    return int(np.argmin(np.abs(grid - v)))


def compute_slice(
    V: np.ndarray,
    grids: Dict[str, np.ndarray],
    x_axis: str,
    indices: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1D slice along x_axis with other dims fixed at indices."""
    axis_idx = AXIS_ORDER.index(x_axis)
    slicer = [indices[name] for name in AXIS_ORDER]
    slicer[axis_idx] = slice(None)
    slice_vals = V[tuple(slicer)]
    return grids[x_axis], slice_vals


def compute_policy_slice(
    policy: np.ndarray,
    grids: Dict[str, np.ndarray],
    x_axis: str,
    indices: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1D policy slice along x_axis with other dims fixed at indices."""
    axis_idx = AXIS_ORDER.index(x_axis)
    slicer = [indices[name] for name in AXIS_ORDER]
    slicer[axis_idx] = slice(None)
    policy_indices = policy[tuple(slicer)]
    return grids[x_axis], policy_indices


def get_sig2_grid(size: int = 7) -> np.ndarray:
    """Reconstruct sig2 grid based on default parameters."""
    return np.linspace(0.0, 0.005, size)


def create_dropdown_options(grid: np.ndarray):
    """Create dropdown options with grid values as labels and indices as values."""
    return [
        {"label": f"{grid[i]:.4f} (i={i})", "value": i}
        for i in range(len(grid))
    ]


def build_layout():
    """Build the Dash app layout."""
    return html.Div([
        html.Div([
            html.H1("Value Function Explorer", style={"margin": "0 0 10px 0", "fontFamily": "'Space Grotesk', sans-serif"}),
            html.P("Explore high-dimensional VFI outputs", className="text-muted"),
        ], style={"marginBottom": "30px"}),
        
        dcc.Loading(
            id="loading-data",
            type="circle",
            children=[dcc.Store(id="data-store")]
        ),
        
        html.Div([
            # Control Panel
            html.Div([
                html.H3("Controls"),
                
                html.Label("Run directory"),
                dcc.Input(
                    id="run-dir-input",
                    type="text",
                    value="./run",
                    className="mb-20"
                ),
                
                html.Label("x-axis"),
                dcc.Dropdown(
                    id="x-axis-dropdown",
                    options=[{"label": AXIS_LABELS[ax], "value": ax} for ax in AXIS_ORDER],
                    value="b",
                    clearable=False,
                    className="mb-20"
                ),
                
                html.Div([
                    dcc.Checklist(
                        id="fix-shocks-toggle",
                        options=[{"label": " Fix shocks at median (n, q)", "value": "fix"}],
                        value=[],
                        className="mb-20"
                    )
                ]),
                
                html.Button(
                    "Reset to Midpoints",
                    id="reset-button",
                    n_clicks=0,
                    className="btn-primary mb-20",
                    style={"width": "100%"}
                ),
                
                html.Div(id="dim-controls-container"),
                
                html.Hr(style={"margin": "20px 0"}),
                
                html.Div(id="state-summary", className="state-summary")
            ], className="card control-panel"),
            
            # Plot Area
            html.Div([
                dcc.Tabs(id="tabs", value="value-tab", children=[
                    dcc.Tab(label="Value", value="value-tab", className="custom-tab"),
                    dcc.Tab(label="Policies", value="policies-tab", className="custom-tab"),
                ]),
                
                html.Div(id="tabs-content")
            ], className="card plot-container")
        ], style={
            "display": "flex",
            "gap": "20px"
        })
    ], className="app-container")


app.layout = build_layout()


@app.callback(
    Output("data-store", "data"),
    Input("run-dir-input", "value")
)
def load_run_data(run_dir: str):
    """Load run data when directory changes."""
    try:
        data = load_run(run_dir)
        
        # Check which policies are available
        available_policies = []
        if data.get("policies"):
            available_policies = list(data["policies"].keys())
        
        return {
            "success": True,
            "run_dir": run_dir,
            "V_shape": data["V_final"].shape,
            "grids": {name: data["grids"][name].tolist() for name in AXIS_ORDER},
            "has_policies": len(available_policies) > 0,
            "policies": available_policies,
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "run_dir": run_dir,
            "error": str(e)
        }


@app.callback(
    Output("dim-controls-container", "children"),
    [Input("x-axis-dropdown", "value"),
     Input("data-store", "data"),
     Input("reset-button", "n_clicks"),
     Input("fix-shocks-toggle", "value")]
)
def update_dim_controls(x_axis: str, data_store, n_clicks, fix_shocks):
    """Generate dimension control dropdowns based on selected x-axis and loaded data."""
    if not data_store or not data_store.get("success"):
        return html.Div("Load a valid run directory first", className="text-muted")
    
    grids = data_store["grids"]
    controls = []
    fix_shocks_enabled = "fix" in (fix_shocks or [])
    
    for name in AXIS_ORDER:
        if name == x_axis:
            continue
        
        grid = np.array(grids[name])
        mid_idx = len(grid) // 2
        
        # Disable shock controls if fix-shocks is enabled
        disabled = fix_shocks_enabled and name in ("n", "q")
        
        controls.append(html.Div([
            html.Label(name),
            dcc.Dropdown(
                id={"type": "dim", "name": name},
                options=create_dropdown_options(grid),
                value=mid_idx,
                clearable=False,
                disabled=disabled,
                className="mb-20"
            )
        ]))
    
    return controls


@app.callback(
    Output("tabs-content", "children"),
    [Input("tabs", "value"),
     Input("x-axis-dropdown", "value"),
     Input("data-store", "data"),
     Input({"type": "policy", "name": ALL}, "value"),
     Input({"type": "dim", "name": ALL}, "value")],
    State({"type": "policy", "name": ALL}, "id"),
    State({"type": "dim", "name": ALL}, "id")
)
def update_tabs_content(
    active_tab,
    x_axis: str,
    data_store,
    policy_values,
    dim_values,
    policy_ids,
    dim_ids,
):
    """Update tab content based on selected tab and controls."""
    if active_tab == "policies-tab":
        if not data_store or not data_store.get("success"):
            return html.Div(
                html.P(f"Error: {data_store.get('error', 'No data loaded')}", className="error-message"),
                style={"padding": "20px"}
            )

        run_dir = data_store.get("run_dir", "./run")
        data = load_run(run_dir)
        policies = data.get("policies") or {}
        if not policies:
            return html.Div([
                html.P("No policy files found for this run.",
                       className="text-muted",
                       style={"textAlign": "center", "padding": "40px"})
            ])

        grids = {name: np.array(data_store["grids"][name]) for name in AXIS_ORDER}

        policy_keys = sorted(policies.keys())
        selected_policy = policy_keys[0]
        if policy_values:
            selected_policy = policy_values[0] or selected_policy

        # Build indices dict from dropdown values (fallback to midpoints)
        indices = {name: len(grids[name]) // 2 for name in AXIS_ORDER}
        for dim_id, dim_value in zip(dim_ids or [], dim_values or []):
            name = dim_id.get("name") if isinstance(dim_id, dict) else None
            if name in indices:
                indices[name] = int(dim_value)
        indices[x_axis] = 0  # Will be sliced, value doesn't matter

        policy_array = policies[selected_policy]
        x_vals, policy_idx_slice = compute_policy_slice(policy_array, grids, x_axis, indices)
        policy_idx_slice = np.asarray(policy_idx_slice, dtype=int)

        grid_name = POLICY_TO_GRID.get(selected_policy, "b")
        if grid_name == "sig2":
            sig2_size = int(policy_idx_slice.max()) + 1 if policy_idx_slice.size else 1
            target_grid = get_sig2_grid(size=sig2_size)
        else:
            target_grid = grids[grid_name]

        mapped_vals = target_grid[policy_idx_slice]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=mapped_vals,
            customdata=policy_idx_slice,
            mode="lines+markers",
            line=dict(color="#1f7a5a", width=2),
            marker=dict(size=6),
            hovertemplate=(
                f"{x_axis}=%{{x:.4f}}<br>"
                f"index=%{{customdata}}<br>"
                f"value=%{{y:.6f}}<extra></extra>"
            )
        ))
        fig.update_layout(
            template="plotly_white",
            title=f"Policy Slice vs {AXIS_LABELS[x_axis]}",
            xaxis_title=AXIS_LABELS[x_axis],
            yaxis_title=POLICY_LABELS.get(selected_policy, selected_policy),
            height=600,
            margin=dict(l=50, r=30, t=60, b=50),
            font=dict(family="IBM Plex Sans, sans-serif")
        )
        fig.update_xaxes(showgrid=True, gridcolor="#e5e5e5")
        fig.update_yaxes(showgrid=True, gridcolor="#e5e5e5")

        policy_options = [
            {"label": POLICY_LABELS.get(key, key), "value": key}
            for key in policy_keys
        ]

        caption = (
            "Policy arrays store indices into grids. "
            "Example: ibprime=5 means b' = grid_b[5]. "
            "For σ², the grid is reconstructed from [0.0, 0.005]."
        )

        return html.Div([
            html.Div([
                html.Label("Policy"),
                dcc.Dropdown(
                    id={"type": "policy", "name": "select"},
                    options=policy_options,
                    value=selected_policy,
                    clearable=False,
                    className="mb-20"
                ),
            ]),
            dcc.Loading(
                type="circle",
                children=[dcc.Graph(figure=fig, config={"displayModeBar": False})]
            ),
            html.P(caption, className="text-muted", style={"marginTop": "12px"})
        ])
    
    # Value tab
    if not data_store or not data_store.get("success"):
        return html.Div(
            html.P(f"Error: {data_store.get('error', 'No data loaded')}", className="error-message"),
            style={"padding": "20px"}
        )
    
    try:
        # Reconstruct grids and load V
        grids = {name: np.array(data_store["grids"][name]) for name in AXIS_ORDER}
        run_dir = data_store.get("run_dir", "./run")
        data = load_run(run_dir)
        V = data["V_final"]
        
        # Build indices dict from dropdown values (fallback to midpoints)
        indices = {name: len(grids[name]) // 2 for name in AXIS_ORDER}
        for dim_id, dim_value in zip(dim_ids or [], dim_values or []):
            name = dim_id.get("name") if isinstance(dim_id, dict) else None
            if name in indices:
                indices[name] = int(dim_value)
        indices[x_axis] = 0  # Will be sliced, value doesn't matter
        
        # Compute slice
        x_vals, v_slice = compute_slice(V, grids, x_axis, indices)
        
        # Create plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=v_slice,
            mode="lines+markers",
            line=dict(color="#2f5f8f", width=2),
            marker=dict(size=6),
            hovertemplate=f"{x_axis}=%{{x:.4f}}<br>V=%{{y:.6f}}<extra></extra>"
        ))
        
        fig.update_layout(
            template="plotly_white",
            title=f"Value Function Slice vs {AXIS_LABELS[x_axis]}",
            xaxis_title=AXIS_LABELS[x_axis],
            yaxis_title="V",
            height=600,
            margin=dict(l=50, r=30, t=60, b=50),
            font=dict(family="IBM Plex Sans, sans-serif")
        )
        fig.update_xaxes(showgrid=True, gridcolor="#e5e5e5")
        fig.update_yaxes(showgrid=True, gridcolor="#e5e5e5")
        
        # Build state summary
        return dcc.Loading(
            type="circle",
            children=[dcc.Graph(figure=fig, config={"displayModeBar": False})]
        )
        
    except Exception as e:
        return html.Div(
            html.P(f"Error computing slice: {str(e)}", className="error-message"),
            style={"padding": "20px"}
        )


@app.callback(
    Output("state-summary", "children"),
    [Input("x-axis-dropdown", "value"),
     Input("data-store", "data"),
     Input({"type": "dim", "name": ALL}, "value")],
    State({"type": "dim", "name": ALL}, "id")
)
def update_state_summary(x_axis: str, data_store, dim_values, dim_ids):
    """Update state summary display."""
    if not data_store or not data_store.get("success"):
        return "No data loaded"
    
    try:
        grids = {name: np.array(data_store["grids"][name]) for name in AXIS_ORDER}
        
        indices = {name: len(grids[name]) // 2 for name in AXIS_ORDER}
        for dim_id, dim_value in zip(dim_ids or [], dim_values or []):
            name = dim_id.get("name") if isinstance(dim_id, dict) else None
            if name in indices:
                indices[name] = int(dim_value)
        indices[x_axis] = len(grids[x_axis]) // 2
        
        summary_parts = []
        for name in AXIS_ORDER:
            idx = indices[name]
            val = grids[name][idx]
            summary_parts.append(f"{name}={val:.4f} (i={idx})")
        
        return html.Div([
            html.Div(part, style={"marginBottom": "4px"}) 
            for part in summary_parts
        ])
    except Exception:
        return "Error computing summary"


if __name__ == "__main__":
    print("\n" + "="*70)
    print("VFI Explorer (Dash) - Phase 2")
    print("="*70)
    print("\nStarting server...")
    print("Open http://127.0.0.1:8050 in your browser\n")
    app.run(debug=True, host="127.0.0.1", port=8050)
