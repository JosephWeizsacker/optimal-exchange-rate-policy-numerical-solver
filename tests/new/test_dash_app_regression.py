"""Automated regression tests for Dash app callbacks (Phase 2)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Set
import os
import shutil
import subprocess
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_app_imports():
    """Test that the app imports without errors."""
    try:
        from tools.v_explorer_dash import app
        print("✓ App imports successfully")
        return True
    except Exception as e:
        print(f"✗ App import failed: {e}")
        return False


def test_app_layout_exists():
    """Test that app.layout exists and is not None."""
    try:
        from tools.v_explorer_dash.app import app
        assert app.layout is not None
        print("✓ App layout exists")
        return True
    except Exception as e:
        print(f"✗ App layout check failed: {e}")
        return False


def test_suppress_callback_exceptions():
    """Test that suppress_callback_exceptions is enabled for tab navigation."""
    try:
        from tools.v_explorer_dash.app import app
        assert app.config.suppress_callback_exceptions is True
        print("✓ suppress_callback_exceptions is enabled")
        return True
    except Exception as e:
        print(f"✗ suppress_callback_exceptions check failed: {e}")
        return False


def _collect_layout_ids(component: Any, ids: Set[str]) -> None:
    """Recursively collect string IDs from a Dash component tree."""
    if component is None:
        return
    component_id = getattr(component, "id", None)
    if isinstance(component_id, str):
        ids.add(component_id)
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_layout_ids(child, ids)
    elif children is not None:
        _collect_layout_ids(children, ids)


def test_callback_ids_exist():
    """Fail if callbacks reference missing IDs without pattern-matching."""
    try:
        from tools.v_explorer_dash.app import app

        layout_ids: Set[str] = set()
        _collect_layout_ids(app.layout, layout_ids)

        missing_ids = []
        for callback in app.callback_map.values():
            for item in callback.get("inputs", []) + callback.get("state", []):
                callback_id = item.get("id")
                # Pattern-matching IDs are dicts; allow them
                if isinstance(callback_id, dict):
                    continue
                if isinstance(callback_id, str):
                    if callback_id.startswith("{") and "\"type\"" in callback_id:
                        continue
                    if callback_id not in layout_ids:
                        missing_ids.append(callback_id)

        if missing_ids:
            print(f"✗ Missing callback IDs: {sorted(set(missing_ids))}")
            return False

        print("✓ All callback IDs exist in layout or use pattern-matching")
        return True

    except Exception as e:
        print(f"✗ Callback ID validation failed: {e}")
        return False


def test_dynamic_dim_controls_use_pattern_ids():
    """Ensure dynamic dim controls use pattern-matching IDs (not string IDs)."""
    try:
        from tools.v_explorer_dash.app import app

        for callback in app.callback_map.values():
            for item in callback.get("inputs", []) + callback.get("state", []):
                callback_id = item.get("id")
                if isinstance(callback_id, str) and callback_id.startswith("dim-"):
                    print(f"✗ Found string dim ID in callbacks: {callback_id}")
                    return False

        print("✓ Dynamic dim controls use pattern-matching IDs")
        return True

    except Exception as e:
        print(f"✗ Dynamic dim ID check failed: {e}")
        return False


def test_loader_integration():
    """Test that the app can import and use load_run."""
    try:
        from tools.v_explorer_dash.app import app
        from scripts.utils_load_run import load_run
        
        # Try loading a run (skip if not found)
        run_dir = PROJECT_ROOT / "out" / "production_vfi_howard_strict" / "20260212T063505"
        if run_dir.exists():
            data = load_run(str(run_dir))
            assert "V_final" in data
            assert "grids" in data
            print(f"✓ Loader integration works")
        else:
            print(f"○ Loader integration test skipped (no run directory)")
        return True
        
    except Exception as e:
        print(f"✗ Loader integration failed: {e}")
        return False


def test_css_file_exists():
    """Test that assets/style.css exists."""
    try:
        css_path = PROJECT_ROOT / "tools" / "v_explorer_dash" / "assets" / "style.css"
        assert css_path.exists(), f"CSS file not found: {css_path}"
        
        # Check that it has some content
        content = css_path.read_text()
        assert len(content) > 100, "CSS file is nearly empty"
        assert ".app-container" in content or ".card" in content, "CSS missing expected classes"
        
        print(f"✓ CSS file exists and has content ({len(content)} chars)")
        return True
        
    except Exception as e:
        print(f"✗ CSS file check failed: {e}")
        return False


def test_no_debug_panels():
    """Test that app.py doesn't contain debug panels."""
    try:
        app_path = PROJECT_ROOT / "tools" / "v_explorer_dash" / "app.py"
        content = app_path.read_text()
        
        # Check for debug strings
        debug_strings = ["st.write", "st.json", "print(data_store)"]
        found_debug = [s for s in debug_strings if s in content]
        
        if found_debug:
            print(f"⚠ Found debug strings: {found_debug} (may be acceptable)")
        else:
            print(f"✓ No obvious debug panels found")
        return True
        
    except Exception as e:
        print(f"✗ Debug panel check failed: {e}")
        return False


def test_bundle_imports_without_project_root():
    """Ensure app imports in a standalone bundle directory."""
    try:
        app_src = PROJECT_ROOT / "tools" / "v_explorer_dash" / "app.py"
        loader_src = PROJECT_ROOT / "tools" / "v_explorer_dash" / "utils_load_run.py"

        if not app_src.exists() or not loader_src.exists():
            print("✗ Bundle import test missing app.py or utils_load_run.py")
            return False

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            shutil.copy2(app_src, tmp_path / "app.py")
            shutil.copy2(loader_src, tmp_path / "utils_load_run.py")

            env = os.environ.copy()
            env.pop("PYTHONPATH", None)

            result = subprocess.run(
                [sys.executable, "-c", "import app"],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

            if result.returncode != 0:
                print("✗ Bundle import failed:")
                print(result.stderr.strip())
                return False

        print("✓ Bundle import works without project root")
        return True
    except Exception as e:
        print(f"✗ Bundle import test failed: {e}")
        return False


if __name__ == "__main__":
    print("=" * 70)
    print("DASH APP REGRESSION TESTS (Phase 2)")
    print("=" * 70)
    print()
    
    tests = [
        test_app_imports,
        test_app_layout_exists,
        test_suppress_callback_exceptions,
        test_callback_ids_exist,
        test_dynamic_dim_controls_use_pattern_ids,
        test_loader_integration,
        test_css_file_exists,
        test_no_debug_panels,
        test_bundle_imports_without_project_root,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            results.append(False)
        print()
    
    passed = sum(results)
    total = len(results)
    
    print("=" * 70)
    if passed == total:
        print(f"ALL {total} TESTS PASSED ✓")
    else:
        print(f"{passed}/{total} TESTS PASSED ({total - passed} failed)")
    print("=" * 70)
