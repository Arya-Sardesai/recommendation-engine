"""Measure the film rules (B7 quality floor, B8 stand-up gate) before shipping.

Needs app.py patched with hf-space\\add_film_rules.py. Run from the repo root:
    $env:PYTHONUTF8 = "1"
    .\\.venv\\Scripts\\python.exe -u tests\\test_film_rules.py --dir data\\friends_profiles | Tee-Object tests\\test_film_rules.txt

Four parts:
  1. SHOWN PICKS. Every film pick a friend saved or rejected: which would the
     rules remove? Sweeps the quality gap and the anchor ceiling.
  2. SPECIALS. How many films count as stand-up specials, a random sample to
     eyeball, and Wayne's rated films marked yes / no.
  3. LEAVE-ONE-OUT, rules off vs on, paired (same protocol as
     replay_friends.py). Rules must not hide films people liked.
  4. LISTS. Saved / rejected picks still in each tester's top 50, off vs on;
     Wayne's top 20 both ways.
Uses the film vectors app.py serves (M_EMB / M_FAISS). Reads only.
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

MIN_VOTES, SHRINK, LIKE = 400, 1000, 4.0
OFF = dict(quality_gap=0.0, standup_gate=False)
ON = {}                                    # the patched defaults


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--no-loo", action="store_true", help="skip part 3 (the slow part)")
    args = ap.parse_args()

    ns = load_ranker(rf.SPACE_APP, require=("recommend_movies",), verbose=False)
    if "movie_special_mask" not in ns:
        sys.exit("app.py has no film rules: run hf-space\\add_film_rules.py first")
    rec = ns["recommend_movies"]
    art = resolve_artifacts(rf.SPACE_APP, rf.PROCESSED, kind="movie", verbose=False)
    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)
    special = ns["movie_special_mask"](df)
    print(f"films: {len(df):,}; vectors: {art['FAISS'].name}")
    print(f"rules as patched: gap {ns['MOVIE_QUALITY_GAP']}, ceiling {ns['MOVIE_QUALITY_CEIL']}, "
          f"stand-up gate {ns['MOVIE_STANDUP_GATE']}, special vote floor {ns['MOVIE_STANDUP_MIN_VOTES']}")

    C = float(df.loc[df["vote_count"] >= MIN_VOTES, "vote_average"].mean())
    va = df["vote_average"].astype(float).values
    vc = df["vote_count"].fillna(0).astype(float).values
    shr = (vc * va + SHRINK * C) / (vc + SHRINK)
    pos = {str(v): i for i, v in enumerate(df["id"])}

    friends = rf.load_friends(args.dir)
    cfg = rf.CFG["movie"]

    # ---------------------------------------------------------------- 1
    print(f"\n{'=' * 90}\n  1. SHOWN PICKS the friends reacted to\n{'=' * 90}")
    picks = []
    for name, d in friends.items():
        a2i = {str(r.get("matched_title", "")).strip().lower(): pos.get(str(r.get("movie_id")))
               for r in (d.get("data") or {}).get("movie_ratings") or []}
        sec = d.get("movies") or {}
        rows = list(sec.get("recommended") or []) + list(sec.get("earlier_picks_you_reacted_to") or [])
        for t in (sec.get("other_tabs") or {}).values():
            rows += list(t)
        seen = set()
        for r in rows:
            rx = str(r.get("your_reaction") or "")
            if rx not in ("saved", "not interested") or str(r.get("id")) in seen:
                continue
            seen.add(str(r.get("id")))
            pi, ai = pos.get(str(r.get("id"))), a2i.get(str(r.get("because_of") or "").strip().lower())
            if pi is None or ai is None:
                continue
            picks.append({"tester": name, "title": r.get("title"), "anchor": r.get("because_of"),
                          "v": "saved" if rx == "saved" else "rejected", "pi": pi, "ai": ai})
    ns_, nr_ = sum(p["v"] == "saved" for p in picks), sum(p["v"] == "rejected" for p in picks)
    print(f"{len(picks)} picks ({ns_} saved, {nr_} rejected)")

    print("\nB7 quality floor -- removed (saved / rejected):")
    print(f"  {'gap':>5}" + "".join(f"{'ceil ' + (str(c) if c < 99 else 'none'):>16}" for c in (7.5, 7.8, 8.0, 99)))
    for gap in (0.75, 1.0, 1.25):
        cells = []
        for ceil in (7.5, 7.8, 8.0, 99):
            s = r_ = 0
            for p in picks:
                if special[p["pi"]]:
                    continue
                if shr[p["pi"]] < min(shr[p["ai"]], ceil) - gap:
                    s += p["v"] == "saved"
                    r_ += p["v"] == "rejected"
            cells.append(f"{s:>3}/{ns_} {r_:>3}/{nr_}")
        print(f"  {gap:>5}" + "".join(f"{c:>16}" for c in cells))
    g, c = ns["MOVIE_QUALITY_GAP"], ns["MOVIE_QUALITY_CEIL"]
    print(f"\n  at the patched setting (gap {g}, ceiling {c}):")
    for p in picks:
        if g and not special[p["pi"]] and shr[p["pi"]] < min(shr[p["ai"]], c) - g:
            print(f"    [{p['v']}] {p['title']} ({va[p['pi']]:.1f}) <- {p['anchor']} ({va[p['ai']]:.1f})  {p['tester']}")

    print("\nB8 stand-up gate -- picks removed because pick and anchor differ (special vs not):")
    for p in picks:
        if bool(special[p["pi"]]) != bool(special[p["ai"]]):
            print(f"    [{p['v']}] {p['title']} <- {p['anchor']}  {p['tester']}")

    # ---------------------------------------------------------------- 2
    print(f"\n{'=' * 90}\n  2. SPECIALS\n{'=' * 90}")
    sp = df[special]
    print(f"specials: {len(sp):,}; with >= {ns['MOVIE_STANDUP_MIN_VOTES']} votes (can be shown): "
          f"{int((sp.vote_count >= ns['MOVIE_STANDUP_MIN_VOTES']).sum()):,}; >= 400: {int((sp.vote_count >= 400).sum())}")
    print("25 random showable specials (eyeball):")
    show = sp[sp.vote_count >= ns["MOVIE_STANDUP_MIN_VOTES"]]
    for _, r in show.sample(min(25, len(show)), random_state=7).iterrows():
        print(f"   {r['title']} ({r.get('release_year')}, {int(r['runtime'])} min, {int(r['vote_count'])} votes)")
    w = friends.get("wayne")
    if w:
        print("Wayne's rated films:")
        for r in w["data"].get("movie_ratings") or []:
            i = pos.get(str(r.get("movie_id")))
            if i is not None:
                print(f"   {'SPECIAL' if special[i] else '   -   '}  {df.at[i, 'title']} ({int(df.at[i, 'runtime'] or 0)} min)")

    # ---------------------------------------------------------------- 3 + 4
    import faiss
    emb = np.load(art["EMB"]).astype("float32") if "EMB" in art and Path(art["EMB"]).exists() else None
    index = faiss.read_index(str(art["FAISS"]))
    if emb is None:
        emb = ns["IndexVectors"](index)
    t = pd.read_parquet(art["TAGS"])
    t["movie_id"] = t["movie_id"].astype(str)
    tags_df = t.pivot_table(index="movie_id", columns="tag", values="score", fill_value=0.0)
    kw = {}
    if "AWARDS" in art and Path(art["AWARDS"]).exists() and "award_summaries" in ns:
        kw["awards"] = ns["award_summaries"](pd.read_parquet(art["AWARDS"]))

    people = {}
    for name, d in friends.items():
        rs = []
        for r in (d.get("data") or {}).get("movie_ratings") or []:
            i = pos.get(str(r.get("movie_id")))
            if i is not None:
                rs.append(dict(r, corpus_index=i))
        if len(rs) >= 5:
            v, titles = rf.verdicts(d, cfg)
            people[name] = {"rs": rs, "verd": v, "skips": list((d.get("data") or {}).get("movie_skipped") or [])}

    if not args.no_loo:
        print(f"\n{'=' * 90}\n  3. LEAVE-ONE-OUT, rules off vs on (paired)\n{'=' * 90}")
        res = {"off": [], "on": []}
        for name, p in people.items():
            for held in [r for r in p["rs"] if r["rating"] >= LIKE]:
                rest = [r for r in p["rs"] if r is not held]
                for key, extra in (("off", OFF), ("on", ON)):
                    try:
                        recs, _ = rec(rest, df, emb, index, tags_df=tags_df, n=rf.LOO_K,
                                      **dict(rf.MOVIE_PROTOCOL, **kw, **extra))
                        ids = [str(x) for x in recs["id"]] if len(recs) else []
                    except Exception as e:
                        print(f"    {name}: failed ({type(e).__name__}: {e})")
                        ids = []
                    tid = str(held["movie_id"])
                    res[key].append(ids.index(tid) + 1 if tid in ids else None)
            print(f"  {name} done")
        n = len(res["off"])
        for key in ("off", "on"):
            rk = res[key]
            print(f"  rules {key:<4} hit@20 {sum(1 for r in rk if r and r <= 20) / n:.3f}  "
                  f"hit@50 {sum(1 for r in rk if r) / n:.3f}  MRR {sum(1.0 / r for r in rk if r) / n:.3f}")
        lo, hi, pw = rf.boot(res["off"], res["on"])
        print(f"  MRR gain, on vs off: 95% CI [{lo:+.4f}, {hi:+.4f}], P(worse) {pw:.0%}"
              f"{'  <<' if (lo > 0 or hi < 0) else ''}")

    print(f"\n{'=' * 90}\n  4. SAVED / REJECTED still in the top 50 (as the Space ranks)\n{'=' * 90}")
    for name, p in people.items():
        if not p["verd"]:
            continue
        line = f"  {name:<10}"
        for key, extra in (("off", OFF), ("on", ON)):
            recs, _ = rec(p["rs"], df, emb, index, tags_df=tags_df, n=50, **kw, **extra)
            ids = set(map(str, recs["id"])) if len(recs) else set()
            s = sum(1 for i, v in p["verd"].items() if v == "saved" and i in ids)
            r_ = sum(1 for i, v in p["verd"].items() if v == "rejected" and i in ids)
            ts = sum(1 for v in p["verd"].values() if v == "saved")
            tr = sum(1 for v in p["verd"].values() if v == "rejected")
            line += f"   {key}: saved {s}/{ts} rejected {r_}/{tr}"
        print(line)
    if "wayne" in people:
        p = people["wayne"]
        for key, extra in (("off", OFF), ("on", ON)):
            recs, _ = rec(p["rs"], df, emb, index, tags_df=tags_df, n=20, skip_ids=p["skips"], **kw, **extra)
            print(f"\n  Wayne, rules {key}:")
            for i, r in recs.reset_index(drop=True).iterrows():
                print(f"   {i + 1:>3}. {str(r['title'])[:44]:46s}<- {str(r.get('because_of', ''))[:34]}")
    print("\nDone. Nothing was written.")


if __name__ == "__main__":
    main()
