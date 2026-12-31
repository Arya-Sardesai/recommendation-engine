"""Measure C10 (learn from "Not interested") on the friends' exports.

Needs hf-space\\add_anchor_demote.py applied. Run from the repo root:
    $env:PYTHONUTF8 = "1"
    .\\.venv\\Scripts\\python.exe -u tests\\test_anchor_demote.py --dir data\\friends_profiles | Tee-Object tests\\test_anchor_demote.txt

1. REPLAY OF THE CLICKS (books, films, TV). Each export's shown_log says which
   anchor every pick came from and when it was first shown; the skipped list
   and the watchlist say what the person did with it. Walking each anchor's
   reacted picks in the order they were shown: once an anchor has 2 strikes
   (dismissed minus saved) it may show one more pick, at 4 none. Counts the
   reacted picks that would never have been shown, split into rejected (good
   to lose) and saved (a real cost). The click order inside one day is not in
   the export, so picks shown the same day go in list order (rank).
2. FILM LISTS. Each tester's For-you films with their own caps vs without:
   how many of the 20 slots came from anchors the rule turns down. Wayne's
   top 20 both ways.
Reads only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranker_loader import load_ranker, resolve_artifacts  # noqa: E402
import replay_friends as rf  # noqa: E402

KEYS = {   # kind -> (skipped key, watchlist key, watchlist id field)
    "book": ("skipped", "watchlist", "book_id"),
    "movie": ("movie_skipped", "movie_watchlist", "movie_id"),
    "tv": ("tv_skipped", "tv_watchlist", "tv_id"),
}


def reacted(d, kind):
    data = d.get("data") or {}
    sk, wk, wid = KEYS[kind]
    rej = {str(x) for x in data.get(sk) or []}
    sav = {str(w.get(wid)) for w in data.get(wk) or [] if isinstance(w, dict)}
    return data.get("shown_log") or [], rej, sav


def replay(log, rej, sav, kind, one, off):
    """(avoided rejected, avoided saved, total rejected, total saved, demoted anchors)."""
    by_anchor, seen = {}, set()
    for e in log:
        if not isinstance(e, dict) or e.get("kind") != kind:
            continue
        pid, a = str(e.get("id")), e.get("because_of")
        if not a or (pid, a) in seen or (pid not in rej and pid not in sav):
            continue
        seen.add((pid, a))
        by_anchor.setdefault(a, []).append((str(e.get("first_shown", "")), int(e.get("rank") or 0), pid))
    av_r = av_s = tot_r = tot_s = 0
    demoted = []
    for a, picks in by_anchor.items():
        strikes, after_one = 0, 0
        for _, _, pid in sorted(picks):
            blocked = strikes >= off or (strikes >= one and after_one >= 1)
            if strikes >= one and not blocked:
                after_one += 1
            if pid in rej:
                tot_r += 1
                av_r += blocked
                if not blocked:
                    strikes += 1
            else:
                tot_s += 1
                av_s += blocked
                if not blocked:
                    strikes -= 1
        if strikes >= one:
            demoted.append((a, strikes))
    return av_r, av_s, tot_r, tot_s, demoted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    ns = load_ranker(rf.SPACE_APP, require=("recommend_movies", "anchor_caps_from_log"), verbose=False)
    one, off = ns["ANCHOR_STRIKES_ONE"], ns["ANCHOR_STRIKES_OFF"]
    friends = rf.load_friends(args.dir)
    print(f"rule as patched: {one} strikes -> 1 pick from that anchor, {off} -> none")

    print(f"\n{'=' * 90}\n  1. REPLAY OF THE CLICKS: reacted picks the rule would have kept off the list\n{'=' * 90}")
    grand = [0, 0, 0, 0]
    for kind in ("book", "movie", "tv"):
        print(f"\n  {kind.upper()}")
        for name, d in friends.items():
            log, rej, sav = reacted(d, kind)
            ar, as_, tr, ts, dem = replay(log, rej, sav, kind, one, off)
            if tr + ts == 0:
                continue
            grand = [grand[0] + ar, grand[1] + as_, grand[2] + tr, grand[3] + ts]
            dtxt = "; ".join(f"{a[:28]} ({k})" for a, k in sorted(dem, key=lambda x: -x[1])[:4])
            print(f"    {name:<10} rejected avoided {ar}/{tr}   saved lost {as_}/{ts}"
                  + (f"   turned down: {dtxt}" if dtxt else ""))
    print(f"\n  ALL: rejected picks avoided {grand[0]}/{grand[2]}, saved picks lost {grand[1]}/{grand[3]}")
    print("\n  Other settings (strikes for 1 pick / for none): rejected avoided, saved lost")
    for o1, o2 in ((1, 2), (1, 3), (2, 3), (2, 4), (3, 5)):
        tot = [0, 0, 0, 0]
        for kind in ("book", "movie", "tv"):
            for d in friends.values():
                log, rej, sav = reacted(d, kind)
                ar, as_, tr, ts, _ = replay(log, rej, sav, kind, o1, o2)
                tot = [tot[0] + ar, tot[1] + as_, tot[2] + tr, tot[3] + ts]
        mark = "   <- as patched" if (o1, o2) == (one, off) else ""
        print(f"    {o1} / {o2}:   rejected {tot[0]}/{tot[2]}   saved {tot[1]}/{tot[3]}{mark}")

    print(f"\n{'=' * 90}\n  2. FILM LISTS with each tester's caps (rules as the Space runs them)\n{'=' * 90}")
    import faiss
    art = resolve_artifacts(rf.SPACE_APP, rf.PROCESSED, kind="movie", verbose=False)
    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)
    emb = np.load(art["EMB"]).astype("float32")
    index = faiss.read_index(str(art["FAISS"]))
    t = pd.read_parquet(art["TAGS"])
    t["movie_id"] = t["movie_id"].astype(str)
    tags_df = t.pivot_table(index="movie_id", columns="tag", values="score", fill_value=0.0)
    kw = {}
    if "AWARDS" in art and Path(art["AWARDS"]).exists() and "award_summaries" in ns:
        kw["awards"] = ns["award_summaries"](pd.read_parquet(art["AWARDS"]))
    pos = {str(v): i for i, v in enumerate(df["id"])}
    rec = ns["recommend_movies"]
    for name, d in friends.items():
        rs = [dict(r, corpus_index=pos[str(r.get("movie_id"))])
              for r in (d.get("data") or {}).get("movie_ratings") or [] if str(r.get("movie_id")) in pos]
        if len(rs) < 5:
            continue
        log, rej, sav = reacted(d, "movie")
        caps = ns["anchor_caps_from_log"](log, rej, sav, "movie")
        skips = list((d.get("data") or {}).get("movie_skipped") or [])
        before, _ = rec(rs, df, emb, index, tags_df=tags_df, n=20, skip_ids=skips, anchor_caps={}, **kw)
        after, _ = rec(rs, df, emb, index, tags_df=tags_df, n=20, skip_ids=skips, anchor_caps=caps, **kw)
        hit = sum(1 for b in before.get("because_of", []) if b in caps) if len(before) else 0
        print(f"  {name:<10} anchors turned down: {len(caps):>2}   slots they held in the top 20: {hit:>2}"
              f"   list changed: {len(set(before['id']) ^ set(after['id'])) // 2 if len(before) else 0}")
        if name == "wayne":
            wb, wa = before.reset_index(drop=True), after.reset_index(drop=True)
            print("\n  Wayne, without / with the rule:")
            for i in range(max(len(wb), len(wa))):
                left = f"{str(wb.at[i, 'title'])[:26]:28s}<- {str(wb.at[i, 'because_of'])[:16]:18s}" if i < len(wb) else " " * 48
                right = f"{str(wa.at[i, 'title'])[:26]:28s}<- {str(wa.at[i, 'because_of'])[:16]}" if i < len(wa) else ""
                print(f"   {i + 1:>3}. {left}| {right}")
            print(f"  Wayne's turned-down anchors: {caps}\n")
    print("\nDone. Nothing was written.")


if __name__ == "__main__":
    main()
