# setup_laya.ps1 -- a separate venv for Laya, so the main .venv is untouched.
#
# Why separate: Laya 0.5 needs vegaml, which needs transformers >= 5.17.
# Upgrading transformers in .venv could break the Qwen book search
# (sentence-transformers + bitsandbytes). The router test needs none of that:
# tests\eval_agent_router.py --router laya imports only agent_router and title_match.
#
# CPU torch is enough (57 one-line requests; roughly half a second each) and
# is a ~200 MB download instead of ~2.5 GB for CUDA.
#
# Run from the repo root:   powershell -ExecutionPolicy Bypass -File tests\setup_laya.ps1
# Then:                     .venv-laya\Scripts\python.exe -u tests\eval_agent_router.py --router laya
# Add .venv-laya/ to .gitignore.

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
$env:PYTHONUTF8 = "1"

if (-not (Test-Path ".venv-laya\Scripts\python.exe")) {
    Write-Host "creating .venv-laya"
    python -m venv .venv-laya
}
$py = ".venv-laya\Scripts\python.exe"

& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install laya

& $py -c "import torch, transformers, laya; print('torch', torch.__version__, '| transformers', transformers.__version__, '| laya OK')"
Write-Host ""
Write-Host "Done. The English checkpoint (~0.8 GB) downloads on the first run of:"
Write-Host "  .venv-laya\Scripts\python.exe -u tests\eval_agent_router.py --router laya"
