"""Series and position for every book in the catalogue, from Hardcover.

The catalogue's book_id is Hardcover's book id, and Hardcover books carry a
featured series and a position in it. The book rules (fix list B3) use it to
drop later volumes of a series the reader hasn't started: A Desolation Called
Peace, The Fall of Hyperion, Foundation and Empire... have no marker in their
title, subtitle or blurb.

Three stages, run in order:
  --stage probe   7 known books, tries a few query shapes and prints the raw
                  answers. Run this first and paste the output: the field
                  names are from Hardcover's docs, not tested yet.
  --stage fetch   every book id, 100 per request, about 1 request a second
                  (Hardcover allows 60 a minute): ~860 requests, ~15 min.
                  Resumable: re-run to continue.
  --stage build   writes data\\processed\\book_series.parquet
                  (book_id, series, position).

Needs a Hardcover API token in HARDCOVER_API_TOKEN (or HARDCOVER_TOKEN /
HARDCOVER_API_KEY), user or session level. With or without "Bearer ".
The token is never printed or written anywhere.

    $env:PYTHONUTF8 = "1"
    python -u notebooks\\pipeline\\fetch_book_series.py --stage probe
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "processed" / "books_v2_hc4.parquet"
RAW = ROOT / "data" / "raw" / "book_series_raw.jsonl"
STATE = ROOT / "data" / "raw" / "book_series_query.txt"
OUT = ROOT / "data" / "processed" / "book_series.parquet"
URL = "https://api.hardcover.app/v1/graphql"
BATCH = 100
PAUSE = 1.1                  # seconds between requests (limit: 60 a minute)

PROBE_IDS = [1377550, 369986, 347189, 55131, 1081973, 427553, 584791]
# A Desolation Called Peace, The Fall of Hyperion, Foundation and Empire,
# The Soldiers of Halla, Spook's: Alice, Children of Time, Children of Memory

# Query shapes to try, most informative first. Hardcover caps query depth at 3.
QUERIES = {
    "featured": """query ($ids: [Int!]) { books(where: {id: {_in: $ids}}) {
        id featured_series_position featured_series { position series { id name } } } }""",
    "book_series": """query ($ids: [Int!]) { books(where: {id: {_in: $ids}}) {
        id book_series { position series { id name } } } }""",
    "position_only": """query ($ids: [Int!]) { books(where: {id: {_in: $ids}}) {
        id featured_series_position } }""",
}


def token():
    for k in ("HARDCOVER_API_TOKEN", "HARDCOVER_TOKEN", "HARDCOVER_API_KEY"):
        v = os.environ.get(k)
        if not v and sys.platform == "win32":
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                    v = winreg.QueryValueEx(key, k)[0]
            except OSError:
                v = None
        if v:
            v = v.strip()
            return v if v.lower().startswith("bearer ") else "Bearer " + v
    sys.exit("No Hardcover token: set HARDCOVER_API_TOKEN (hardcover.app -> Settings -> API).")


def post(query, ids, tok):
    body = json.dumps({"query": query, "variables": {"ids": ids}}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": tok, "Content-Type": "application/json",
        "User-Agent": "recommendation-engine series fetch"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = 10 * (attempt + 1)
                print(f"   HTTP {e.code}; waiting {wait}s")
                time.sleep(wait)
                continue
            return {"errors": [{"message": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}]}
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"   network error ({type(e).__name__}); retrying")
            time.sleep(5 * (attempt + 1))
    return {"errors": [{"message": "gave up after 5 tries"}]}


def parse(book):
    """(series name, position) from one book in any of the query shapes."""
    fs = book.get("featured_series")
    pos = book.get("featured_series_position")
    if isinstance(fs, dict):
        s = fs.get("series") or {}
        return s.get("name"), fs.get("position", pos)
    bs = book.get("book_series")
    if isinstance(bs, list) and bs:
        firsts = sorted(bs, key=lambda x: (x.get("position") is None, x.get("position") or 0))
        s = firsts[0].get("series") or {}
        return s.get("name"), firsts[0].get("position")
    return None, pos


def stage_probe(tok):
    for name, q in QUERIES.items():
        print(f"\n=== query shape: {name}")
        res = post(q, PROBE_IDS, tok)
        print(json.dumps(res, indent=1, ensure_ascii=False)[:3000])
        books = (res.get("data") or {}).get("books")
        if books and not res.get("errors"):
            parsed = {b["id"]: parse(b) for b in books}
            print("parsed:", parsed)
            if any(p[1] is not None for p in parsed.values()):
                STATE.parent.mkdir(parents=True, exist_ok=True)
                STATE.write_text(name, encoding="utf-8")
                print(f"\n-> using '{name}' for the fetch (saved to {STATE.name}).")
                return
    print("\nNo query shape returned positions. Paste this output.")


def stage_fetch(tok):
    import pandas as pd
    if not STATE.exists():
        sys.exit("Run --stage probe first.")
    q = QUERIES[STATE.read_text(encoding="utf-8").strip()]
    # Only Hardcover ids are numbers; the Google Books rows ("gb_...") have no
    # Hardcover record, so they keep the title / subtitle markers only.
    all_ids = [str(b) for b in pd.read_parquet(CORPUS, columns=["book_id"])["book_id"]]
    ids = [int(b) for b in all_ids if b.isdigit()]
    print(f"{len(all_ids) - len(ids):,} non-Hardcover ids skipped (Google Books rows)")
    done = set()
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            done.update(json.loads(line)["asked"])
    todo = [i for i in ids if i not in done]
    batches = [todo[k:k + BATCH] for k in range(0, len(todo), BATCH)]
    print(f"{len(ids):,} books, {len(done):,} done, {len(batches)} requests to go "
          f"(~{len(batches) * PAUSE / 60:.0f} min)")
    with open(RAW, "a", encoding="utf-8") as fh:
        for n, b in enumerate(batches, 1):
            t = time.time()
            res = post(q, b, tok)
            if res.get("errors"):
                print(f"   request {n}: {res['errors'][0].get('message', '')[:200]} -- stopping; re-run to resume")
                return
            fh.write(json.dumps({"asked": b, "books": res["data"]["books"]}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 50 == 0 or n == len(batches):
                print(f"   {n}/{len(batches)}")
            time.sleep(max(0.0, PAUSE - (time.time() - t)))
    print("fetch done; now --stage build")


def stage_build():
    import pandas as pd
    if not RAW.exists():
        sys.exit("Nothing fetched yet: run --stage fetch first.")
    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        for b in json.loads(line)["books"]:
            name, pos = parse(b)
            if pos is not None:
                rows.append({"book_id": str(b["id"]), "series": name or "", "position": float(pos)})
    df = pd.DataFrame(rows).drop_duplicates("book_id")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    n = len(pd.read_parquet(CORPUS, columns=["book_id"]))
    print(f"wrote {OUT.name}: {len(df):,} of {n:,} books have a series position "
          f"({len(df) / n:.0%}); {int((df['position'] > 1).sum()):,} are past book 1")
    print(df.sample(min(15, len(df)), random_state=0).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["probe", "fetch", "build"])
    a = ap.parse_args()
    if a.stage == "build":
        return stage_build()
    tok = token()
    {"probe": stage_probe, "fetch": stage_fetch}[a.stage](tok)


if __name__ == "__main__":
    main()
