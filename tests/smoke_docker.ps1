# smoke_docker.ps1 -- run tests\smoke_agents.py inside the rec-engine-pipeline
# image, for when Smart App Control blocks faiss (or torch) on the host.
#
#   .\tests\smoke_docker.ps1                  # books, no query encoder
#   .\tests\smoke_docker.ps1 -Kinds "book movie tv"
#   .\tests\smoke_docker.ps1 -Embed           # also load BGE-M3 and print the free-text titles
#
# Run from the repo root. Mounts:
#   repo                -> /work       (space_ranker looks for ../hf-space, i.e. /hf-space)
#   ..\hf-space         -> /hf-space
#   your Downloads      -> /root/Downloads  (the default profile path inside the container)
#   HF cache            -> /root/.cache/huggingface  (BGE-M3 is not downloaded again)
# No API key is passed: smoke_agents makes no API calls.
param(
    [string]$Kinds = "book",
    [switch]$Embed
)

$repo  = (Get-Location).Path
$space = (Resolve-Path "$repo\..\hf-space").Path
$dl    = "$env:USERPROFILE\Downloads"
$hf    = "$env:USERPROFILE\.cache\huggingface"
$embedFlag = if ($Embed) { "" } else { "--no-embed" }

# anthropic is imported by agent_common; faiss-cpu only if the image lacks it.
$inner = "python -c 'import anthropic' 2>/dev/null || pip install -q anthropic; " +
         "python -c 'import faiss' 2>/dev/null || pip install -q faiss-cpu; " +
         "python -u tests/smoke_agents.py --kinds $Kinds $embedFlag"

docker run --rm `
    -v "${repo}:/work" -v "${space}:/hf-space" `
    -v "${dl}:/root/Downloads" -v "${hf}:/root/.cache/huggingface" `
    -e PYTHONUTF8=1 -w /work `
    rec-engine-pipeline sh -c $inner
