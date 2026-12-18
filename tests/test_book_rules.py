"""Measure the book rules (fix list B2-B5) before they go into app.py.

Runs hf-space\\book_rules_block.py (the exact code the patch inserts) against
the real catalogue and every friend's profile. Read-only.

  1. NAMED CASES: each book from friends_round_issues.md, with the reason a
     rule gives (or "kept"), using the rating that matters for it.
  2. FRIENDS: for every book pick each friend was shown, would a rule have
     removed it? Split by their reaction. Saved picks removed = the rule is
     hurting; rejected picks removed = the rule is doing its job.
  3. CATALOGUE: how many books each rule flags with no ratings at all, and the
     30 most-read books flagged as "a later volume", to read for mistakes
     (The Lion, the Witch and the Wardrobe would be one).

Run:  $env:PYTHONUTF8 = "1"; python -u tests\\test_book_rules.py | Out-File -Encoding utf8 tests\\test_book_rules.txt
Optional: --series data\\processed\\book_series.parquet once fetch_book_series.py has run.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLOCK = ROOT.parent / "hf-space" / "book_rules_block.py"
CORPUS = ROOT / "data" / "processed" / "books_v2_hc4.parquet"
FORMS = ROOT / "data" / "processed" / "book_forms_v3.parquet"
FRIENDS = ROOT / "data" / "friends_profiles"

# (title, ratings that matter: list of titles the reader rated, expected)
CASES = [
    ("Cinema Speculation (audiobook)", ["Cinema Speculation"], "skip: edition"),
    ("Dune: The Graphic Novel, Book 1", ["Dune"], "skip: edition"),
    ("Red Rising (2 of 2) [Dramatized Adaptation]", ["Red Rising"], "skip: edition"),
    ("The Alchemist", ["The Alchemist"], "Lovecraft / Bacigalupi rows: keep"),
    ("The Archer", ["The Alchemist"], "skip: author of a rated book"),
    ("Manacled", [], "skip: fan fiction"),
    ("All The Young Dudes", [], "skip: fan fiction"),
    ("Morning Star", [], "skip: later volume"),
    ("False Gods", [], "skip: later volume"),
    ("Disquiet Gods", [], "skip: later volume"),
    ("Kingdoms of Death", [], "skip: later volume"),
    ("He Who Fights with Monsters 7", [], "skip: later volume"),
    ("Children of Memory", [], "skip: later volume"),
    ("A Desolation Called Peace", [], "needs series data"),
    ("The Fall of Hyperion", [], "needs series data"),
    ("Foundation and Empire", [], "needs series data"),
    ("The Soldiers of Halla", [], "needs series data"),
    ("Spook's: Alice", [], "needs series data"),
    ("Red Rising", [], "keep: book 1"),
    ("Dune", [], "keep: book 1"),
    ("Children of Time", [], "keep: book 1"),
    ("The Woman in Cabin 10", [], "keep: not a series number"),
    ("Catch-22", [], "keep"),
]


def load_block(series_path=None):
    ns = {"re": re, "unicodedata": unicodedata, "pd": pd}
    exec(compile(BLOCK.read_text(encoding="utf-8"), str(BLOCK), "exec"), ns)
    if series_path:
        s = pd.read_parquet(series_path)
        ns["BOOK_SERIES"].update({str(b): (n, p) for b, n, p in
                                  zip(s["book_id"], s["series"], s["position"])})
        print(f"series data: {len(s):,} books from {series_path}")
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", help="book_series parquet from fetch_book_series.py")
    args = ap.parse_args()
    ns = load_block(args.series)
    df = pd.read_parquet(CORPUS)
    forms = {}
    if FORMS.exists():
        fm = pd.read_parquet(FORMS)
        forms = dict(zip(fm["book_id"].astype(str), fm["form"].astype(str)))
    _BR = ns["BookRules"]
    ns["BookRules"] = lambda d, r: _BR(d, r, forms=forms)       # as app.py will call it
    print(f"catalogue {len(df):,} books; rules from {BLOCK.name}\n")
    by_norm = defaultdict(list)
    for i, t in enumerate(df["title"]):
        by_norm[ns["_br_norm"](t)].append(i)

    def ratings_for(titles):
        out = []
        for t in titles:
            rows = by_norm.get(ns["_br_norm"](t), [])
            # the exact title first ("Cinema Speculation", not its audiobook), then the most read
            rows = sorted(rows, key=lambda i: (df.iloc[i]["title"] != t, -df.iloc[i]["ratings_count"]))[:1]
            out += [{"corpus_index": i, "matched_title": df.iloc[i]["title"],
                     "matched_author": df.iloc[i]["primary_author"], "rating": 5.0} for i in rows]
        return out

    # 1. named cases
    print("=" * 100 + "\n1. NAMED CASES\n" + "=" * 100)
    for title, rated, want in CASES:
        rows = by_norm.get(ns["_br_norm"](title), [])
        if not rows:
            print(f"   {title:46s} not in catalogue")
            continue
        rules = ns["BookRules"](df, ratings_for(rated))
        for i in rows[:4]:
            b = df.iloc[i]
            if rated and any(r["corpus_index"] == i for r in ratings_for(rated)):
                continue
            why = rules.skip(b) or "kept"
            print(f"   {title[:46]:46s} {str(b['primary_author'])[:22]:22s} -> {why:34s} (want: {want})")

    # 2. friends
    pos = {str(b): i for i, b in enumerate(df["book_id"])}
    profiles = []
    for f in sorted(FRIENDS.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        D = d.get("data", {})
        ratings = [r for r in D.get("ratings", []) if r.get("corpus_index") is not None]
        saved = {str(x.get("book_id")) for x in D.get("watchlist", [])}
        rejected = {str(x) for x in D.get("skipped", [])}
        shown = {str(x["id"]) for x in D.get("shown_log", []) if x.get("kind") == "book"}
        for x in (d.get("books", {}).get("recommended", []) + d.get("books", {}).get("earlier_picks_you_reacted_to", [])):
            shown.add(str(x.get("id")))
        shown |= saved | rejected
        rated_ids = {str(r.get("book_id")) for r in ratings}
        shown = [b for b in shown if b in pos and b not in rated_ids]   # rated since: dropped anyway
        profiles.append((f.stem.split("-")[0], ratings, saved, rejected, shown))

    def label(i):
        b = df.iloc[i]
        s = ns["BOOK_SERIES"].get(str(b["book_id"]))
        ser = f"{s[0]} #{s[1]:g}" if s else "no series data"
        gs = ", ".join(str(g) for g in ns["_br_listy"](b.get("genres"))[:3])
        return f"{b['title'][:46]:46s} {ser[:34]:34s} {gs[:40]}"

    def friends_pass(verbose):
        tot = Counter()
        for name, ratings, saved, rejected, shown in profiles:
            rules = ns["BookRules"](df, ratings)
            hits = []
            for bid in shown:
                why = rules.skip(df.iloc[pos[bid]])
                if not why:
                    continue
                react = "SAVED" if bid in saved else "rejected" if bid in rejected else "-"
                tot[(why, react)] += 1
                if verbose or react == "SAVED":
                    hits.append(f"      {react:8s} {label(pos[bid])}  [{why}]")
            if verbose:
                print(f"   {name:10s} {len(ratings):>3} rated, {len(shown):>4} book picks shown, "
                      f"{len(hits)} would be removed")
            if hits:
                print("\n".join(sorted(hits)))
        return tot

    if ns["BOOK_SERIES"]:
        print("\n" + "=" * 100 + "\n2a. SERIES SAFEGUARDS COMPARED (umbrella series always kept)\n" + "=" * 100)
        bases = ns["_br_catalogue_bases"](df)
        for started, episodic in ((False, False), (True, False), (False, True), (True, True)):
            ns["BOOK_SERIES_KEEP_STARTED"], ns["BOOK_SERIES_KEEP_EPISODIC"] = started, episodic
            print(f"\n   keep started series: {started!s:5}  keep episodic genres: {episodic!s:5}")
            tot = friends_pass(verbose=False)
            later = {k[1]: v for k, v in tot.items() if k[0].startswith("a later")}
            print(f"   later-volume removals: saved {later.get('SAVED', 0)}, rejected {later.get('rejected', 0)}, "
                  f"no reaction {later.get('-', 0)}")
        ns["BOOK_SERIES_KEEP_STARTED"], ns["BOOK_SERIES_KEEP_EPISODIC"] = True, True

    print("\n" + "=" * 100 + "\n2. FRIENDS: book picks the rules would have removed (final settings)\n" + "=" * 100)
    tot = friends_pass(verbose=True)
    print("\n   totals (reason, reaction):")
    for (why, react), n in sorted(tot.items()):
        print(f"      {why:34s} {react:8s} {n}")

    # 3. catalogue
    print("\n" + "=" * 100 + "\n3. CATALOGUE (no ratings: fan fiction and later volumes only)\n" + "=" * 100)
    bases = ns["_br_catalogue_bases"](df)
    ff = df[[ns["is_fanfic"](r) for _, r in df.iterrows()]]
    print(f"   fan fiction: {len(ff)}   {list(ff['title'].head(15))}")
    vol = df.apply(lambda r: ns["book_volume"](r, bases), axis=1)
    norules = ns["BookRules"](df, [])
    removed = df.apply(lambda r: norules.skip(r) == "a later volume of a series", axis=1)
    print(f"   later volume by position alone: {int((vol > 1).sum()):,}; removed after the safeguards: "
          f"{int(removed.sum()):,} ({removed.mean():.1%})")
    later = df[removed]
    print(f"   later volume: {len(later):,} of {len(df):,} ({len(later) / len(df):.1%})")
    print("   the 40 most-read flagged as later volumes (check for mistakes):")
    for _, r in later.sort_values("ratings_count", ascending=False).head(40).iterrows():
        sub = r.get("subtitle")
        sub = f"  [{sub}]" if isinstance(sub, str) and sub.strip() else ""
        print(f"      {int(r['ratings_count']):>6}  {label(_)}  -> vol {vol[_]:g}")


if __name__ == "__main__":
    sys.exit(main())
