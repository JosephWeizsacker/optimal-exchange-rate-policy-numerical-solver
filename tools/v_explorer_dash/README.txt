# VFI Explorer (Dash) - Phase 4 Bundle

## What You Need Before Running

You will run the commands in a terminal (macOS Terminal, Windows PowerShell, or Linux shell).

You need:
- Python 3.10 or newer installed on your machine.
- A working internet connection the first time (to download Python packages).

You do not need Docker for this app. It runs locally with Python.

If anything goes wrong, the most common fixes are:
- Make sure `python` points to Python 3 (run `python --version`).
- Use `pip` that matches your Python (run `python -m pip --version`).
- If a package install fails, try again or use a clean virtual environment.

## Quick Start (Bundle)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
python app.py
```

3. Open your browser to: http://127.0.0.1:8050

## Default Run Directory

The app looks for `./run` by default. The bundle includes a `run/` folder with the saved artifacts.

This bundle is self-contained and includes `utils_load_run.py`, so `app.py` runs without the full repository.

You can also enter an absolute path in the "Run directory" input field.

## Create a Bundle

From the project root:

```bash
python tools/v_explorer_dash/make_bundle.py \
	--run_dir out/production_vfi_howard_strict/20260212T063505 \
	--out v_explorer_dash.zip
```
