# Copy the bge_qwen_cat50 film files from data\processed\alt to data\processed
# (where app.py, the tests and upload_data.py look) and check them.
# Run from the repo root with the venv on:   .\scripts\promote_film_cat50.ps1
# Safe to rerun. Changes nothing live: the Space only switches once the index
# is uploaded AND the patched app.py is pushed.

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$alt = "data\processed\alt"
$dst = "data\processed"
$files = @("movie_embeddings_bge_qwen_cat50.npy", "movie_faiss_bge_qwen_cat50.index")

foreach ($f in $files) {
    if (-not (Test-Path "$alt\$f")) {
        Write-Host "Missing $alt\$f"
        Write-Host "Rebuild it with:  python notebooks\pipeline\combine_embeddings.py --kind movie"
        exit 1
    }
}
foreach ($f in $files) {
    Copy-Item "$alt\$f" "$dst\$f" -Force
    $mb = [math]::Round((Get-Item "$dst\$f").Length / 1MB)
    Write-Host "copied $f ($mb MB)"
}

python -u scripts\check_film_cat50.py
