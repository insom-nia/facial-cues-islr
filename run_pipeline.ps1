# Full pipeline. Run from the project root with the virtual environment active.
# Safe to rerun: finished extraction and training runs are skipped.
$ErrorActionPreference = "Stop"

function Invoke-Step {
    python @args
    if ($LASTEXITCODE -ne 0) { throw "Step failed: python $args" }
}

Invoke-Step -m pytest -q
Invoke-Step scripts\build_wlasl_manifest.py
Invoke-Step scripts\extract_landmarks.py
Invoke-Step scripts\train.py
Invoke-Step scripts\analyze.py
