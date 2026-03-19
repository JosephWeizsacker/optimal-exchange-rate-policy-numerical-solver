# Value Function Explorer (Dash)

## Context (Already Implemented)

The strict production solver automatically saves outputs in:

out/production_vfi_howard_strict/{timestamp}/


Typical contents:

- `V_final.npy`
- `history.npy`
- `meta.json`
- `grids.json`
- `grid_b.npy`
- `grid_d.npy`
- `grid_lam.npy`
- `grid_ze.npy`
- `grid_n.npy`
- `grid_q.npy`
- `policy_*.npy` (if present)

Axis order is invariant:

(b, d, lam, ze, n, q)
V[ib, id, ilam, ize, in, iq]


A helper exists and MUST be used:

scripts/utils_load_run.py


Function:

```python
load_run(run_dir)
It loads:

V

grids

meta

history

policies (if present)

The UI must not import model/solver code; it should only consume saved artifacts.

Objective
Build a beautiful, professor-proof, email-sendable interactive UI to explore the high-dimensional VFI results.

The UI must:

Look elegant and modern (not “widget soup”)

Be intuitive without explanation

Run locally

Require only two commands

Use only saved artifacts

Handle full-resolution tensors efficiently (no huge precomputation required)

We are switching from Streamlit to Dash (Plotly Dash) for better layout + styling control.

Architecture (Dash)
Create a new tool folder:

tools/v_explorer_dash/
  app.py
  requirements.txt
  README.txt
  make_bundle.py
  assets/
    style.css
Dash uses assets/style.css automatically.

App should default to reading a run folder at ./run inside the bundle.

For development, allow RUN_DIR env var and/or a text input in the UI.

Non-Negotiable UX Requirements (Dash version)
Layout
Full-width page background, centered content container with max width (e.g. 1050–1200px).

Two-column layout:

Left: compact control panel card(s)

Right: plot card

Tabs: Value / Policies (Policies can be hidden/disabled if no policy files exist).

Controls
Run directory input (default ./run; also allow absolute paths)

X-axis selector: any axis among {b,d,lam,ze,n,q}

Controls for remaining dims should be compact dropdowns (not bulky sliders):

Use dcc.Dropdown with formatted labels like 0.1500 (i=5)

Internally store indices for slicing (exact mapping from selected value to index)

Toggle: “Fix shocks at median (n,q)”

Buttons:

Reset to midpoints

Low / high for currently selected x-axis

Show selected state summary as a small “chip” row or single compact line.

Visual Design
Use clean typography + spacing

Control panel should feel like a polished dashboard card

Plot should look like an academic figure (good height, clear labels, subtle grid)

No unnecessary debug panels

Optional: “Run summary” in a collapsible section (small)

Performance
Load arrays once at startup (or first interaction) and keep in memory

Slice views only

No repeated disk reads when moving controls

Use dcc.Loading spinners for any heavy step (initial load)

Professor-Proof
Friendly error display if run dir missing or incomplete

No stack traces in UI

Two-command startup from zip

Updated Phases (Dash)
PHASE 0 — Loader Validation (unchanged)
Use existing:

scripts/utils_load_run.py
Do NOT modify solver logic.

Add:

tests/new/test_load_run.py
Test:

Load real run: out/production_vfi_howard_strict/20260212T063505

Assert:

V_final.shape == (len(b), len(d), len(lam), len(ze), len(n), len(q))

axis order correct

policies loaded if present

errors are clean if files missing

Run:

pytest tests/new/test_load_run.py -q
PHASE 1 — Minimal Dash App (value slice only)
Create:

tools/v_explorer_dash/app.py
Requirements:

Minimal Dash app with one plot.

Control panel: run directory, x-axis selector, dropdowns for fixed dims.

Slice V along chosen x-axis and plot with Plotly.

Show selected state summary line.

Implementation notes:

Use scripts.utils_load_run.load_run to load data.

For UI dropdown options, display grid values, but store index as the value.

Option label: "{grid[i]: .4f} (i={i})"

Option value: i (int)

When x-axis = b, produce x = grid_b, y = V[:, id, ilam, ize, in, iq], etc.

Test manually:

python tools/v_explorer_dash/app.py
Expected:

Dash prints a local URL (http://127.0.0.1:8050)

Loads run folder and displays plot

Clean UI without weird spacing

PHASE 2 — Proper UX & Styling
Add:

tools/v_explorer_dash/assets/style.css
Style requirements:

centered max-width container

card styling (border radius, light shadow, padding)

readable fonts

consistent spacing

Enhancements:

Tabs: Value / Policies (Policies placeholder ok for now)

Reset button

Fix-shocks toggle

Ensure plot is tall enough (e.g. 600px)

Add dcc.Loading around plot and around run loading section

No debug dumps.

PHASE 3 — Policies Tab
If policy files exist, implement:

Policies tab lists available policy arrays:

policy_ibprime.npy, policy_isig2.npy, policy_idprime.npy, policy_ilamprime.npy

Dropdown: choose policy

Plot policy slice vs chosen x-axis:

If plotting an index policy (e.g. ibprime), optionally map to economic value using corresponding grid.

Add a short caption in UI explaining mapping.

PHASE 4 — Packaging for Email (Dash)
Create:

tools/v_explorer_dash/make_bundle.py
CLI:

python tools/v_explorer_dash/make_bundle.py \
  --run_dir out/production_vfi_howard_strict/20260212T063505 \
  --out v_explorer_dash.zip
Zip must contain:

app.py
requirements.txt
README.txt
assets/style.css
run/
  V_final.npy
  grid_*.npy
  meta.json
  grids.json
  history.npy
  policy_*.npy
Add:

tools/v_explorer_dash/README.txt
Content (two commands):

pip install -r requirements.txt
python app.py
Test:

unzip into a fresh folder

run those two commands

confirm UI loads immediately

Reporting Requirements (After Each Phase)
After each phase, report:

Files added/changed

Tests run + results

Exact commands to run locally

UI description (what changed visually)

Confirm requirements met for that phase

Final UX Checklist (Dash)
 Centered container, not full-width stretched

 Clean control panel card, not widget soup

 Dropdowns show grid values + indices

 Any x-axis among {b,d,lam,ze,n,q}

 Reset works

 Fix shocks toggle works

 Plot is tall enough and readable on laptop

 No debug/arrow junk

 Friendly errors

 Works from zip with two commands

 Looks professional enough to send to professor

Final Objective
Deliver a polished, research-grade Dash explorer that:

makes the 6D VFI results explorable

looks like a real tool (not a prototype)

is effortless to use

can be emailed and run locally

Quality matters: this is part of the research presentation pipeline.



