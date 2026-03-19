"""Quick validation that app structure is correct for Phase 2."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 70)
print("PHASE 2 QUICK VALIDATION")
print("=" * 70)
print()

# 1. Import check
try:
    from tools.v_explorer_dash.app import app
    print("✓ App imports successfully")
except Exception as e:
    print(f"✗ App import failed: {e}")
    exit(1)

# 2. Loader check
try:
    from scripts.utils_load_run import load_run
    run_dir = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"
    if run_dir.exists():
        data = load_run(str(run_dir))
        has_policies = data.get("policies") is not None
        print(f"✓ Loader works (policies={'present' if has_policies else 'absent'})")
    else:
        print("○ Run directory not found (skipping loader test)")
except Exception as e:
    print(f"✗ Loader failed: {e}")
    exit(1)

# 3. CSS check
try:
    css_path = PROJECT_ROOT / "tools" / "v_explorer_dash" / "assets" / "style.css"
    if css_path.exists():
        content = css_path.read_text()
        has_container = ".app-container" in content
        has_card = ".card" in content
        print(f"✓ CSS exists ({len(content)} chars, container={has_container}, card={has_card})")
    else:
        print("✗ CSS file missing")
        exit(1)
except Exception as e:
    print(f"✗ CSS check failed: {e}")
    exit(1)

# 4. Requirements check
try:
    req_path = PROJECT_ROOT / "tools" / "v_explorer_dash" / "requirements.txt"
    if req_path.exists():
        reqs = req_path.read_text()
        has_dash = "dash" in reqs
        has_plotly = "plotly" in reqs
        print(f"✓ requirements.txt exists (dash={has_dash}, plotly={has_plotly})")
    else:
        print("✗ requirements.txt missing")
        exit(1)
except Exception as e:
    print(f"✗ Requirements check failed: {e}")
    exit(1)

# 5. Symlink check
try:
    symlink_path = PROJECT_ROOT / "tools" / "v_explorer_dash" / "run"
    if symlink_path.exists() or symlink_path.is_symlink():
        target = symlink_path.resolve()
        print(f"✓ ./run symlink exists → {target.name}")
    else:
        print("○ ./run symlink not found (optional)")
except Exception as e:
    print(f"⚠ Symlink check warning: {e}")

# 6. Layout structure check
try:
    from tools.v_explorer_dash.app import app
    layout_str = str(app.layout)
    
    components = {
        "run-dir-input": "run-dir-input" in layout_str,
        "x-axis-dropdown": "x-axis-dropdown" in layout_str,
        "tabs": '"tabs"' in layout_str or "'tabs'" in layout_str,
        "reset-button": "reset-button" in layout_str,
        "fix-shocks-toggle": "fix-shocks-toggle" in layout_str,
    }
    
    all_present = all(components.values())
    if all_present:
        print(f"✓ All UI components present in layout")
    else:
        missing = [k for k, v in components.items() if not v]
        print(f"⚠ Some components missing: {missing}")
except Exception as e:
    print(f"⚠ Layout structure check warning: {e}")

print()
print("=" * 70)
print("PHASE 2 VALIDATION COMPLETE ✓")
print("=" * 70)
print()
print("Next steps:")
print("1. cd tools/v_explorer_dash")
print("2. python app.py")
print("3. Open http://127.0.0.1:8050")
print("4. Run manual tests from MANUAL_TEST_CHECKLIST.txt")
print()
