# Runs the learning-code suite (rl/tests) on .venv-rl from the repo root, wherever it is
# started. Extra arguments go to pytest: scripts\test_rl.ps1 -k legal -x
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-rl\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error ".venv-rl not found; docs/installation.md#learning-environment sets it up"
    exit 1
}
Push-Location $root
try {
    & $python -m pytest rl\tests -q @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
