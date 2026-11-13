"""
check_new_films.py -- what did the quarterly fetch actually add?

Lists the rows appended after the live catalogue (row 121,303 onwards), most
voted first, and searches the whole catalogue for titles you name.

USAGE (repo root):
    python check_new_films.py
    python check_new_films.py --find Clayface "One Battle After Another"
    python check_new_films.py --kind tv --find "The Pitt"
"""
import argparse
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parent / "data" / "processed"
FILES = {"movie": ("movies_v3_meta.parquet", 121_303), "tv": ("tv_v3_meta.parquet", 30_235)}


def pick(df, *names):
    for n in names:
        if n in df.columns:
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=FILES, default="movie")
    ap.add_argument("--find", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    fname, live_rows = FILES[args.kind]
    df = pd.read_parquet(P / fname).reset_index(drop=True)
    t = pick(df, "title", "name")
    d = pick(df, "release_date", "first_air_date", "release_year", "year")
    v = pick(df, "vote_count", "votes")
    cols = [c for c in (t, d, v) if c]

    new = df.iloc[live_rows:]
    print(f"{fname}: {len(df):,} rows, {len(new):,} new (rows {live_rows:,}+)\n")
    if len(new):
        top = new.sort_values(v, ascending=False) if v else new
        print(top[cols].head(args.n).to_string())

    for q in args.find:
        hit = df[df[t].astype(str).str.contains(q, case=False, regex=False)]
        print(f"\n'{q}': {len(hit)} match(es)")
        if len(hit):
            out = hit[cols].copy()
            out["row"] = hit.index
            out["new"] = hit.index >= live_rows
            print(out.to_string())
        else:
            print("  not in the catalogue -- either outside the window, not out yet,"
                  " or dropped by a filter (vote floor, short overview, runtime)")


if __name__ == "__main__":
    main()
