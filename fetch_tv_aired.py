"""
fetch_tv_aired.py -- how many seasons of each show have actually AIRED.

WHY
TMDB's number_of_seasons counts every season it has a page for, and TMDB adds
the page as soon as a season is announced or in production. Severance shows
3 seasons with season 3 not out (no trailer, no date). The season pills on
the TV tab come from that number, so they offered "S3" for a season you can't
have watched.

TMDB's show details also carry last_episode_to_air.season_number: the season
of the most recent episode that has actually aired. That is the number the
pills should use.

WHAT IT DOES
  fetch : one TMDB call per show that is NOT finished (status other than Ended
          or Canceled -- a finished show's count can't be inflated). Resumable,
          cached in data/raw/tv/aired_seasons.jsonl.
  merge : adds a `seasons_aired` column to tv_v3_meta.parquet. Row order is
          asserted unchanged (columns only, so embeddings and index stay valid).
          The old file is kept as tv_v3_meta.parquet.bak.

The app reads seasons_aired when it is there and falls back to
number_of_seasons when it is not, so the column is safe to upload before or
after the app change.

USAGE (repo root, TMDB key set the same way as for expand_tv.py):
    $env:TMDB_API_KEY = [Environment]::GetEnvironmentVariable("TMDB_API_KEY", "User")
    python fetch_tv_aired.py --stage fetch --limit 50     # quick look
    python fetch_tv_aired.py --stage fetch
    python fetch_tv_aired.py --stage merge                # dry run
    python fetch_tv_aired.py --stage merge --write
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PROCESSED = Path("data/processed")
CORPUS = PROCESSED / "tv_v3_meta.parquet"
RAW = Path("data/raw/tv/aired_seasons.jsonl")
API = "https://api.themoviedb.org/3/tv/{id}"
FINISHED = {"Ended", "Canceled"}
SLEEP = 0.03


def load_done():
    done = {}
    if RAW.exists():
        for line in RAW.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                done[str(d["id"])] = d
    return done


def stage_fetch(limit=None):
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        sys.exit("TMDB_API_KEY is not set in this window -- see USAGE at the top")
    df = pd.read_parquet(CORPUS, columns=["tmdb_id", "name", "status", "number_of_seasons"])
    ongoing = df[~df["status"].astype(str).isin(FINISHED)]
    done = load_done()
    todo = [str(t) for t in ongoing["tmdb_id"].astype(str) if str(t) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(df):,} series, {len(ongoing):,} not finished; "
          f"{len(done):,} already fetched, {len(todo):,} to do")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    with RAW.open("a", encoding="utf-8") as fh:
        n = 0
        while n < len(todo):
            tid = todo[n]
            try:
                r = requests.get(API.format(id=tid), params={"api_key": key}, timeout=30)
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", 5)))
                    continue                      # retry the same show
                if r.status_code == 404:
                    fh.write(json.dumps({"id": tid, "gone": True}) + "\n")
                    fail += 1
                    n += 1
                    continue
                r.raise_for_status()
                d = r.json()
                last = d.get("last_episode_to_air") or {}
                aired = [s for s in (d.get("seasons") or [])
                         if (s.get("season_number") or 0) > 0 and s.get("air_date")]
                fh.write(json.dumps({
                    "id": tid,
                    "last_aired_season": last.get("season_number"),
                    "last_air_date": last.get("air_date"),
                    "seasons_listed": d.get("number_of_seasons"),
                    "seasons_with_air_date": len(aired),
                    "status": d.get("status") or "",
                    "next_air_date": (d.get("next_episode_to_air") or {}).get("air_date"),
                }) + "\n")
                ok += 1
            except Exception as e:
                print(f"  {tid} failed ({type(e).__name__}: {e})")
                fail += 1
            n += 1
            if n % 250 == 0:
                fh.flush()
                print(f"  {n:,}/{len(todo):,}  ok={ok:,} fail={fail:,}")
            time.sleep(SLEEP)
    print(f"\nfetch done: ok={ok:,} fail={fail:,} -> {RAW}  (re-run to resume)")


def aired_count(d, listed):
    """Seasons that have actually aired. Prefer the last aired episode's season;
    if TMDB has no aired episode yet, nothing has aired."""
    if d is None or d.get("gone"):
        return None
    las = d.get("last_aired_season")
    if las is None:
        return 0 if d.get("status") in ("In Production", "Planned", "Pilot") else None
    las = int(las)
    return min(las, int(listed)) if listed and pd.notna(listed) else las


def stage_merge(write=False):
    df = pd.read_parquet(CORPUS)
    order = df["tmdb_id"].tolist()
    done = load_done()
    vals = [aired_count(done.get(str(t)), n) for t, n in zip(df["tmdb_id"], df["number_of_seasons"])]
    df["seasons_aired"] = pd.array(vals, dtype="Int64")
    assert df["tmdb_id"].tolist() == order, "row order changed -- refusing to write"

    have = df["seasons_aired"].notna()
    fewer = have & (df["seasons_aired"] < df["number_of_seasons"])
    print(f"{len(df):,} series; seasons_aired set on {int(have.sum()):,} "
          f"(finished shows keep number_of_seasons)")
    print(f"  {int(fewer.sum()):,} shows list more seasons than have aired, e.g.:")
    ex = df[fewer].sort_values("vote_count", ascending=False).head(15)
    for _, r in ex.iterrows():
        print(f"    {str(r['name'])[:36]:38s} listed {int(r['number_of_seasons'])}, "
              f"aired {int(r['seasons_aired'])}   ({r.get('status', '')})")
    if not write:
        print("\nDRY RUN -- re-run with --write")
        return
    shutil.copy2(CORPUS, CORPUS.with_suffix(".parquet.bak"))
    df.to_parquet(CORPUS, index=False)
    print(f"\nwrote {CORPUS} ({len(df):,} rows, same order). Backup: {CORPUS.name}.bak")
    print("Upload it: python scripts\\upload_data.py tv_v3_meta.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fetch", "merge"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    stage_fetch(a.limit) if a.stage == "fetch" else stage_merge(a.write)


if __name__ == "__main__":
    main()
