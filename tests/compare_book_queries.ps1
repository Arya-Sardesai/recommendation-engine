# compare_book_queries.ps1 -- run tests\compare_book_queries.py in the
# rec-engine-pipeline image with the GPU (the 4B model needs it, 8-bit).
#
#   Unblock-File .\tests\compare_book_queries.ps1      # once, after downloading
#   .\tests\compare_book_queries.ps1
#
# Docker Desktop must be running. Run from the repo root.
# Mounts: repo -> /work, ..\hf-space -> /hf-space (where space_ranker looks),
# Downloads -> /root/Downloads (your profile), HF cache (no re-download).
# Writes tests\book_query_compare.txt. No API key needed.

$repo  = (Get-Location).Path
$space = (Resolve-Path "$repo\..\hf-space").Path
$dl    = "$env:USERPROFILE\Downloads"
$hf    = "$env:USERPROFILE\.cache\huggingface"

$inner = "pip install -q bitsandbytes accelerate anthropic || exit 1; " +
         "python -c 'import faiss' 2>/dev/null || pip install -q faiss-cpu; " +
         "python -u tests/compare_book_queries.py"

docker run --rm --gpus all `
    -v "${repo}:/work" -v "${space}:/hf-space" `
    -v "${dl}:/root/Downloads" -v "${hf}:/root/.cache/huggingface" `
    -e PYTHONUTF8=1 -w /work `
    rec-engine-pipeline bash -c $inner
