"""Probe for the film / TV fixes on the friends' list (B6-B9). Reads only.

Run from the repo root (PowerShell):
    $env:PYTHONUTF8 = "1"
    .\\.venv\\Scripts\\python.exe -u tests\\probe_film_rules.py --dir data\\friends_profiles | Tee-Object tests\\probe_film_rules.txt

What it answers, so the rules are built on what the data actually has:
  B6 franchise cap -- is there a TMDB collection column? How full? Do the
     friends' rejected picks share a collection with their anchor more often
     than the saved ones?
  B7 quality floor -- for every saved / rejected film pick: TMDB rating of the
     pick minus its anchor's. How many saved vs rejected would a gap of
     0.5 / 1.0 / 1.5 remove?
  B8 stand-up gate -- which signal marks a special (keyword, title shape,
     runtime)? How many specials pass the ranker's 400-vote floor? (If almost
     none do, that alone explains "his lists contain no specials at all".)
  B9 duplicate TV rows -- titles that collide after normalising ("2" = "two",
     "&" = "and", punctuation), with year and votes.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranker_loader import resolve_artifacts  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
APP = REPO.parent / "hf-space" / "app.py"
PROCESSED = REPO / "data" / "processed"
MIN_VOTES, SHRINK = 400, 1000          # recommend_movies defaults
TV_MIN_VOTES = 300

NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
       "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}


def head(t):
    print(f"\n{'=' * 90}\n  {t}\n{'=' * 90}")


def as_text(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, (list, tuple, set)):
        return " | ".join(map(str, v))
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return " | ".join(map(str, v.tolist()))
    except Exception:
        pass
    return str(v)


def norm_title(t):
    t = str(t).lower().replace("&", " and ")
    t = re.sub(r"[^\w\s]", " ", t)
    words = [NUM.get(w, w) for w in t.split()]
    if words and words[0] in ("the", "a", "an"):
        words = words[1:]
    return " ".join(words)


def load_friends(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and "data" in d:
            out[f.stem.split("-recommendation-profile")[0].split("-")[-1]] = d
    return out


def picks_with_reaction(d, section):
    sec = d.get(section) or {}
    rows = list(sec.get("recommended") or []) + list(sec.get("earlier_picks_you_reacted_to") or [])
    for t in (sec.get("other_tabs") or {}).values():
        rows += list(t)
    seen, out = set(), []
    for r in rows:
        rx = str(r.get("your_reaction") or "")
        if rx not in ("saved", "not interested") or str(r.get("id")) in seen:
            continue
        seen.add(str(r.get("id")))
        out.append({"id": str(r.get("id")), "title": r.get("title"), "because_of": r.get("because_of"),
                    "verdict": "saved" if rx == "saved" else "rejected"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    m_art = resolve_artifacts(APP, PROCESSED, kind="movie", verbose=False)
    t_art = resolve_artifacts(APP, PROCESSED, kind="tv", verbose=False)
    mdf = pd.read_parquet(m_art["CORPUS"]).reset_index(drop=True)
    tdf = pd.read_parquet(t_art["CORPUS"]).reset_index(drop=True)
    print(f"films: {m_art['CORPUS'].name}  {len(mdf):,} rows")
    print(f"tv:    {t_art['CORPUS'].name}  {len(tdf):,} rows")

    head("COLUMNS")
    print("films:", ", ".join(f"{c}({mdf[c].dtype})" for c in mdf.columns))
    print("\ntv:   ", ", ".join(f"{c}({tdf[c].dtype})" for c in tdf.columns))

    mdf["_id"] = mdf["id"].astype(str)
    by_id = mdf.set_index("_id")
    C = float(mdf.loc[mdf["vote_count"] >= MIN_VOTES, "vote_average"].mean())

    def shrunk(row):
        va, vc = row.get("vote_average"), row.get("vote_count")
        if pd.isna(va) or pd.isna(vc):
            return None
        return (float(vc) * float(va) + SHRINK * C) / (float(vc) + SHRINK)

    kw_col = next((c for c in ("keywords_tmdb", "keywords", "keyword_names") if c in mdf.columns), None)
    coll_cols = [c for c in mdf.columns if "collection" in c.lower()]

    friends = load_friends(args.dir)
    print(f"\ntesters: {', '.join(friends)}")

    # anchor title -> film id, per tester (from their own ratings)
    picks = []
    for name, d in friends.items():
        a2id = {}
        for r in (d.get("data") or {}).get("movie_ratings") or []:
            a2id[str(r.get("matched_title", "")).strip().lower()] = str(r.get("movie_id"))
        for p in picks_with_reaction(d, "movies"):
            p["tester"] = name
            p["anchor_id"] = a2id.get(str(p.get("because_of") or "").strip().lower())
            picks.append(p)
    n_s = sum(p["verdict"] == "saved" for p in picks)
    n_r = len(picks) - n_s
    print(f"film picks with a reaction: {len(picks)} ({n_s} saved, {n_r} rejected); "
          f"anchor found for {sum(1 for p in picks if p['anchor_id'] in by_id.index)}")

    # ------------------------------------------------------------------ B6
    head("B6  FRANCHISE CAP -- TMDB collection")
    rec = mdf["vote_count"] >= MIN_VOTES
    print(f"films the ranker can recommend (>= {MIN_VOTES} votes): {int(rec.sum()):,} "
          f"-> a collection fetch for just these is {int(rec.sum()):,} TMDB calls")
    for t in ("Casino Royale", "Goldfinger", "The Dark Knight", "Batman v Superman: Dawn of Justice"):
        for _, r in mdf[mdf.title == t].iterrows():
            print(f"  {t} ({r.get('release_year')}): id {r['id']}, TMDB {r['vote_average']:.1f}, "
                  f"{int(r['vote_count'])} votes, keywords: {as_text(r.get('keywords'))[:90]}")
    if not coll_cols:
        print("No collection column in the film catalogue. B6 needs a TMDB fetch of\n"
              "belongs_to_collection (one /movie/{id} call per film, or only for\n"
              "candidate films). Keyword check for shared universes instead:")
        if kw_col:
            for k in ("marvel cinematic universe (mcu)", "marvel cinematic universe", "dc extended universe (dceu)",
                      "james bond", "dc extended universe", "batman"):
                n = mdf[kw_col].map(lambda v: k in as_text(v).lower()).sum()
                print(f"  keyword contains {k!r}: {n} films")
    else:
        for c in coll_cols:
            filled = mdf[c].map(lambda v: as_text(v).strip() not in ("", "0", "nan", "None")).sum()
            print(f"{c}: filled for {filled:,} of {len(mdf):,} films ({filled / len(mdf):.0%})")
            top = Counter(as_text(v) for v in mdf[c] if as_text(v).strip() not in ("", "0", "nan", "None"))
            print("  largest:", "; ".join(f"{k} ({n})" for k, n in top.most_common(8)))
        c = coll_cols[0]
        same = Counter()
        for p in picks:
            if p["anchor_id"] in by_id.index and p["id"] in by_id.index:
                a = as_text(by_id.loc[p["anchor_id"], c]).strip()
                b = as_text(by_id.loc[p["id"], c]).strip()
                if a and a == b and a not in ("0", "nan", "None"):
                    same[p["verdict"]] += 1
                    print(f"  same collection as anchor: [{p['verdict']}] {p['title']} <- {p['because_of']} ({a})")
        print(f"  picks sharing the anchor's collection: saved {same['saved']}/{n_s}, rejected {same['rejected']}/{n_r}")

    # ------------------------------------------------------------------ B7
    head("B7  QUALITY FLOOR -- pick's TMDB rating minus its anchor's")
    rows = []
    for p in picks:
        if p["anchor_id"] in by_id.index and p["id"] in by_id.index:
            a, b = by_id.loc[p["anchor_id"]], by_id.loc[p["id"]]
            if pd.notna(a["vote_average"]) and pd.notna(b["vote_average"]):
                rows.append({**p, "raw_gap": float(b["vote_average"]) - float(a["vote_average"]),
                             "shr_gap": (shrunk(b) or 0) - (shrunk(a) or 0),
                             "pick_va": float(b["vote_average"]), "anchor_va": float(a["vote_average"])})
    g = pd.DataFrame(rows)
    if g.empty:
        print("no pick/anchor pairs found")
    else:
        for col in ("raw_gap", "shr_gap"):
            print(f"\n{col}: pick minus anchor ({'raw TMDB' if col == 'raw_gap' else 'shrunk, as the ranker sees it'})")
            print("  median  saved {:+.2f}   rejected {:+.2f}".format(
                g.loc[g.verdict == "saved", col].median(), g.loc[g.verdict == "rejected", col].median()))
            for thr in (0.5, 1.0, 1.5):
                cut = g[g[col] < -thr]
                print(f"  floor 'no more than {thr} below the anchor' removes: "
                      f"saved {int((cut.verdict == 'saved').sum())}/{int((g.verdict == 'saved').sum())}, "
                      f"rejected {int((cut.verdict == 'rejected').sum())}/{int((g.verdict == 'rejected').sum())}")
        print("\nsaved picks a 1.0 floor (shrunk) would remove -- are these real losses?")
        for _, r in g[(g.shr_gap < -1.0) & (g.verdict == "saved")].iterrows():
            print(f"  {r.title} {r.pick_va:.1f} <- {r.because_of} {r.anchor_va:.1f} ({r.tester})")
        print("rejected picks it would remove:")
        for _, r in g[(g.shr_gap < -1.0) & (g.verdict == "rejected")].iterrows():
            print(f"  {r.title} {r.pick_va:.1f} <- {r.because_of} {r.anchor_va:.1f} ({r.tester})")
        print("\nthe named cases (issue 3):")
        for t in ("Quantum of Solace", "300: Rise of an Empire", "Batman v Superman: Dawn of Justice",
                  "Thor: The Dark World", "Goldfinger", "Thunderball", "For Your Eyes Only"):
            hit = g[g.title == t]
            for _, r in hit.iterrows():
                print(f"  [{r.verdict}] {t} {r.pick_va:.1f} <- {r.because_of} {r.anchor_va:.1f}  "
                      f"gap {r.raw_gap:+.2f} ({r.tester})")
            if hit.empty:
                m = mdf[mdf.title == t]
                if len(m):
                    print(f"  (not in reactions) {t}: TMDB {float(m.iloc[0]['vote_average']):.1f}")

    # ------------------------------------------------------------------ B8
    head("B8  STAND-UP SPECIALS")
    gen = mdf["genres"].map(lambda v: as_text(v).lower())
    rt = pd.to_numeric(mdf.get("runtime"), errors="coerce")
    sig = {}
    if kw_col:
        sig["keyword"] = mdf[kw_col].map(lambda v: bool(re.search(r"stand[- ]?up", as_text(v).lower())))
    sig["title 'Name: Title', Comedy, <100 min"] = (
        mdf["title"].astype(str).str.contains(r"^[A-Z][\w.'\- ]{2,40}: ", regex=True)
        & gen.str.contains("comedy") & (rt < 100))
    if "overview" in mdf.columns:
        sig["overview says stand-up / comedy special"] = mdf["overview"].astype(str).str.lower().str.contains(
            r"stand[- ]?up|comedy special|comedian .{0,40}(?:special|set)", regex=True)
    for k, s in sig.items():
        print(f"{k:<42} {int(s.sum()):>6} films")
    if len(sig) > 1:
        ks = list(sig)
        any_ = pd.concat(sig, axis=1).any(axis=1)
        print(f"{'any signal':<42} {int(any_.sum()):>6} films")
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                print(f"  both '{ks[i][:18]}' and '{ks[j][:18]}': {int((sig[ks[i]] & sig[ks[j]]).sum())}")
        best = sig.get("keyword", any_)
        vc = mdf.loc[best, "vote_count"]
        print(f"\nspecials by keyword: vote_count median {vc.median():.0f}; "
              f">= {MIN_VOTES} (ranker floor): {int((vc >= MIN_VOTES).sum())}; "
              f">= 100: {int((vc >= 100).sum())}; >= 50: {int((vc >= 50).sum())}")
        ttl = sig[ks[1]] & ~sig.get("keyword", pd.Series(False, index=mdf.index))
        print("\ntitle rule but NO stand-up keyword (false positives?):")
        for t in mdf.loc[ttl, "title"].head(15):
            print("   ", t)
        if "keyword" in sig:
            print("\nkeyword but NOT the title rule (specials the title rule misses):")
            for t in mdf.loc[sig["keyword"] & ~sig[ks[1]], "title"].head(15):
                print("   ", t)

    # Refined rule: a stand-up keyword is also on films ABOUT comedians (The Big
    # Sick, Man on the Moon); a "Name: Title" comedy is also every sequel. So:
    #   special = Comedy, runtime <= 100, and
    #             (stand-up keyword  OR  "Name: Title" with a stand-up-ish overview)
    ov = mdf["overview"].astype(str).str.lower() if "overview" in mdf.columns else pd.Series("", index=mdf.index)
    ov_hint = ov.str.contains(r"stand[- ]?up|comedy special|comedian|his special|her special|live (?:at|from|in)|"
                              r"on stage|the stage|tour|\bset\b|hour|unfiltered|material", regex=True)
    title_pat = mdf["title"].astype(str).str.contains(r"^[A-Z][\w.'\- ]{2,40}: ", regex=True)
    base = gen.str.contains("comedy") & (rt <= 100)
    refined = base & (sig.get("keyword", False) | (title_pat & ov_hint))
    sig["REFINED"] = refined
    print(f"\nREFINED rule: {int(refined.sum())} films; vote_count >= 30: {int((refined & (mdf.vote_count >= 30)).sum())}, "
          f">= 50: {int((refined & (mdf.vote_count >= 50)).sum())}, >= 100: {int((refined & (mdf.vote_count >= 100)).sum())}")
    print("20 random REFINED films with >= 30 votes (eyeball: all specials?):")
    for _, r in mdf[refined & (mdf.vote_count >= 30)].sample(min(20, int((refined & (mdf.vote_count >= 30)).sum())),
                                                               random_state=1).iterrows():
        print(f"   {r['title']} ({r.get('release_year')}, {int(r['runtime'])} min, {int(r['vote_count'])} votes)")
    print("REFINED but no stand-up keyword (title + overview only), 15 of them:")
    for t in mdf.loc[refined & ~sig.get("keyword", pd.Series(False, index=mdf.index)), "title"].head(15):
        print("   ", t)

    w = friends.get("wayne")
    if w:
        ids = [str(r.get("movie_id")) for r in w["data"].get("movie_ratings") or []]
        flagged = {k: sum(1 for i in ids if i in by_id.index and bool(s[mdf["_id"] == i].any())) for k, s in sig.items()}
        print(f"\nWayne's {len(ids)} rated films flagged: " + ", ".join(f"{k[:20]} {n}" for k, n in flagged.items()))
        sp = [i for i in ids if i in by_id.index and bool(sig.get("keyword", any_)[mdf["_id"] == i].any())]
        print("  their vote counts:", sorted(int(by_id.loc[i, "vote_count"]) for i in sp))
        print("  Wayne's rated films, REFINED yes / no:")
        for i in ids:
            if i in by_id.index:
                r = by_id.loc[i]
                print(f"   {'SPECIAL' if bool(refined[mdf['_id'] == i].any()) else '   -   '}  {r['title']} "
                      f"({int(r['runtime']) if pd.notna(r['runtime']) else '?'} min, {int(r['vote_count'])} votes)")

    # ------------------------------------------------------------------ B9
    head("B9  DUPLICATE TV ROWS")
    title_col = "name" if "name" in tdf.columns else "title"
    tid = "tv_id" if "tv_id" in tdf.columns else "tmdb_id"
    tdf["_n"] = tdf[title_col].map(norm_title)
    groups = tdf.groupby("_n")
    dups = [(k, grp) for k, grp in groups if len(grp) > 1 and k]
    year_col = "start_year" if "start_year" in tdf.columns else None
    same_year = [(k, grp) for k, grp in dups
                 if year_col and grp[year_col].nunique(dropna=True) < len(grp)]
    print(f"normalised titles shared by 2+ rows: {len(dups):,} (same start year too: {len(same_year):,})")
    print("same title AND same start year (likely true duplicates):")
    for k, grp in sorted(same_year, key=lambda kg: -kg[1]["vote_count"].max())[:25]:
        print("   " + " || ".join(f"{r[title_col]} ({r.get(year_col)}, id {r[tid]}, {int(r['vote_count'])} votes)"
                                   for _, r in grp.iterrows()))
    print("\n2 Broke Girls check:")
    for _, r in tdf[tdf["_n"] == norm_title("2 Broke Girls")].iterrows():
        print(f"   {r[title_col]} ({r.get(year_col)}, id {r[tid]}, {int(r['vote_count'])} votes)")
    print("\nDone. Nothing was written.")


if __name__ == "__main__":
    main()
