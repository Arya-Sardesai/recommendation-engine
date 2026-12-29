"""
replay_friends.py -- run every tester's exported profile through the OLD vectors
and each NEW candidate, and say which one served them better.

Three checks per tester, per tab (books and films; TV is not changing):

 1. LEAVE-ONE-OUT. Each title they rated 4+ is hidden in turn and the ranker
    must find it from the rest. hit@20 / hit@50 / MRR, pooled over everyone,
    paired per held-out title against the old vectors. This is the fair
    number: every variant is asked for exactly the same titles.

 2. SAVED vs REJECTED. Testers pressed "+ Watchlist" on some picks and "Not
    interested" on others. For each variant: where would it rank each of those
    titles now (first 300, as the Space would order them, their "Not
    interested" clicks NOT applied)? Then
        separation = share of (saved, rejected) pairs where the saved title
                     ranks higher. 0.50 = cannot tell them apart, 1.0 = perfect.
    Same titles for every variant, so it is comparable -- but read it knowing
    the titles were all chosen by the OLD vectors (those are the only picks
    anyone saw), and that only testers who used both buttons count.

 1b. The same, split by where the held-out title came from (Dec 2026):
    "found themselves" = never shown to them as a pick (not in the export's
    shown_log or any reaction list); "came from a pick" = the live app showed
    it first and they rated it. Live vectors re-find their own picks easily,
    so only the first group is a fair test of NEW vectors.

 3. THE LISTS. Each tester's top 20 on every variant goes into a text file
    (tests\\friends_replay.txt), with [SAVED] / [REJECTED] marks, to read.

USAGE (repo root; put the testers' .json files in one folder):
    $env:PYTHONUTF8 = "1"
    python -u tests\\replay_friends.py --dir friends
    python -u tests\\replay_friends.py --dir friends --kinds book
    python -u tests\\replay_friends.py --dir friends --kinds movie --movie-variants qwen34b_blend50 bge_qwen_cat50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Windows consoles and pipes default to cp1252, which cannot print every title
# (a "c with caron" crashed a run). Print UTF-8, and never die on one character.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranker_loader import load_ranker, resolve_artifacts  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_APP = REPO_ROOT.parent / "hf-space" / "app.py"
PROCESSED = REPO_ROOT / "data" / "processed"
ALT = PROCESSED / "alt"
REPORT = REPO_ROOT / "tests" / "friends_replay.txt"
LIKE = 4.0
LOO_K = 50
DEEP = 300

# The OLD vectors, by file name. app.py's B_EMB may already point at the Qwen
# blend (add_qwen_books.py), so the baseline cannot be read from app.py.
OLD = {
    "book":  ("book_embeddings_bgem3_v2_hc4_notitle.npy", "book_faiss_bgem3_v2_hc4_notitle.index"),
    "movie": ("movie_embeddings_bgem3_v3_kw2.npy", "movie_faiss_bgem3_v3_kw2.index"),
}
CFG = {
    "book":  {"rank": "recommend_books", "id": "book_id", "title": "title", "creator": "author",
              "section": "books", "ratings": "ratings", "skips": "skipped", "rid": "book_id",
              "tag_id": "book_id"},
    "movie": {"rank": "recommend_movies", "id": "id", "title": "title", "creator": "director",
              "section": "movies", "ratings": "movie_ratings", "skips": "movie_skipped", "rid": "movie_id",
              "tag_id": "movie_id"},
}
BOOK_PROTOCOL = dict(exclude_rated_authors=False, per_author_cap=0, author_adjacent_penalty=0.0,
                     genre_cap=10 ** 9, per_anchor_cap=10 ** 9)
MOVIE_PROTOCOL = dict(exclude_rated_directors=False, genre_cap=10 ** 9)


def load_friends(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  skipping {f.name}: {e}")
            continue
        if not isinstance(d, dict) or "data" not in d:
            print(f"  skipping {f.name}: not a Space backup")
            continue
        name = f.stem.split("-recommendation-profile")[0].split("-")[-1] or f.stem
        out[name] = d
    return out


def verdicts(d, cfg):
    """{id: 'saved' | 'rejected'} from every list the export carries."""
    sec = d.get(cfg["section"]) or {}
    rows = list(sec.get("recommended") or []) + list(sec.get("earlier_picks_you_reacted_to") or [])
    for t in (sec.get("other_tabs") or {}).values():
        rows += list(t)
    out, titles = {}, {}
    for r in rows:
        rx = str(r.get("your_reaction") or "")
        if rx == "saved":
            out[str(r["id"])] = "saved"
        elif rx == "not interested":
            out[str(r["id"])] = "rejected"
        titles[str(r["id"])] = str(r.get("title", ""))
    return out, titles


def shown_ids(d, cfg, kind):
    """Every id the app showed this tester as a pick, for this kind."""
    ids = {str(s.get("id")) for s in ((d.get("data") or {}).get("shown_log") or [])
           if isinstance(s, dict) and s.get("kind") == kind}
    sec = d.get(cfg["section"]) or {}
    rows = list(sec.get("recommended") or []) + list(sec.get("earlier_picks_you_reacted_to") or [])
    for t in (sec.get("other_tabs") or {}).values():
        rows += list(t)
    ids |= {str(r.get("id")) for r in rows if isinstance(r, dict)}
    ids.discard("None")
    return ids


def separation(rank, verd):
    s = [rank.get(i, DEEP + 1) for i, v in verd.items() if v == "saved"]
    n = [rank.get(i, DEEP + 1) for i, v in verd.items() if v == "rejected"]
    if not s or not n:
        return None
    wins = sum(1.0 if a < b else 0.5 if a == b else 0.0 for a in s for b in n)
    return wins / (len(s) * len(n))


def boot(base, other, n_boot=10000, seed=17):
    """Paired over held-out titles: mean reciprocal-rank gain of `other`."""
    d = np.array([(1.0 / b if b else 0.0) - (1.0 / a if a else 0.0) for a, b in zip(base, other)])
    if len(d) < 2:
        return 0.0, 0.0, 0.5
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi), float((m < 0).mean())


def run_kind(kind, friends, variants, ns, out):
    import faiss
    cfg = CFG[kind]
    art = resolve_artifacts(SPACE_APP, PROCESSED, kind=kind, verbose=False)
    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)
    rec = ns[cfg["rank"]]
    t = pd.read_parquet(art["TAGS"])
    t[cfg["tag_id"]] = t[cfg["tag_id"]].astype(str)
    tags_df = t.pivot_table(index=cfg["tag_id"], columns="tag", values="score", fill_value=0.0)
    kw = {}
    if kind == "book":
        if "FORMS" in art and Path(art["FORMS"]).exists():
            f = pd.read_parquet(art["FORMS"])
            kw["forms"] = dict(zip(f["book_id"].astype(str), f["form"].astype(str)))
        if "AWARDS" in art and Path(art["AWARDS"]).exists() and "book_award_summaries" in ns:
            kw["awards"] = ns["book_award_summaries"](pd.read_parquet(art["AWARDS"]))
    elif "AWARDS" in art and Path(art["AWARDS"]).exists() and "award_summaries" in ns:
        kw["awards"] = ns["award_summaries"](pd.read_parquet(art["AWARDS"]))
    proto = dict(BOOK_PROTOCOL if kind == "book" else MOVIE_PROTOCOL, **kw)

    # each tester's ratings, positions re-resolved from ids (positions go stale)
    pos = {str(v): i for i, v in enumerate(df[cfg["id"]])}
    people = {}
    for name, d in friends.items():
        raw = list((d.get("data") or {}).get(cfg["ratings"]) or [])
        if kind == "book" and "_migrate_book_ratings" in ns:
            raw, *_ = ns["_migrate_book_ratings"](raw, df)
        rs = []
        for r in raw:
            i = pos.get(str(r.get(cfg["rid"], "")))
            if i is not None:
                rs.append(dict(r, corpus_index=i))
        if len(rs) < 5:
            continue
        v, titles = verdicts(d, cfg)
        people[name] = {"ratings": rs, "skips": list((d.get("data") or {}).get(cfg["skips"]) or []),
                        "verd": v, "titles": titles, "shown": shown_ids(d, cfg, kind)}
    if not people:
        print(f"\n{kind}: no tester has 5+ ratings")
        return
    n_hold = sum(1 for p in people.values() for r in p["ratings"] if r["rating"] >= LIKE)
    who = ", ".join(f"{n} {len(p['ratings'])}" for n, p in people.items())
    print(f"\n{'=' * 100}\n  {kind.upper()}: {len(people)} testers ({who} ratings), "
          f"{n_hold} held-out titles\n{'=' * 100}")

    sets = [("old (bge-m3)", PROCESSED / OLD[kind][0], PROCESSED / OLD[kind][1])]
    for v in variants:
        e, x = ALT / f"{kind}_embeddings_{v}.npy", ALT / f"{kind}_faiss_{v}.index"
        if e.exists() and x.exists():
            sets.append((v, e, x))
        else:
            print(f"  (no files for {kind} variant {v}; skipped)")

    loo, sep, found, lists = {}, {}, {}, {}
    # True = the held-out title was shown to them as a pick before they rated it.
    # Same order for every variant (same people, same ratings).
    seen_flags = [str(r[cfg["rid"]]) in p["shown"]
                  for p in people.values() for r in p["ratings"] if r["rating"] >= LIKE]
    for vname, ef, xf in sets:
        emb = np.load(ef).astype("float32")
        index = faiss.read_index(str(xf))
        if not (len(df) == emb.shape[0] == index.ntotal):
            print(f"  SKIP {vname}: built on another catalogue")
            continue
        loo[vname], sep[vname], found[vname], lists[vname] = [], {}, {}, {}
        for name, p in people.items():
            rs = p["ratings"]
            for held in [r for r in rs if r["rating"] >= LIKE]:
                rest = [r for r in rs if r is not held]
                try:
                    recs, _ = rec(rest, df, emb, index, tags_df=tags_df, n=LOO_K, **proto)
                    ids = [str(x) for x in recs[cfg["id"]]] if len(recs) else []
                except Exception as e:
                    print(f"    {name}: holdout failed ({type(e).__name__}: {e})")
                    ids = []
                tid = str(held[cfg["rid"]])
                loo[vname].append(ids.index(tid) + 1 if tid in ids else None)
            # as the Space would show it
            recs, _ = rec(rs, df, emb, index, tags_df=tags_df, n=20, skip_ids=p["skips"], **kw)
            lists[vname][name] = recs.reset_index(drop=True)
            if p["verd"]:
                deep, _ = rec(rs, df, emb, index, tags_df=tags_df, n=DEEP, **kw)   # skips NOT applied
                rank = {str(x): i + 1 for i, x in enumerate(deep[cfg["id"]])} if len(deep) else {}
                sep[vname][name] = separation(rank, p["verd"])
                found[vname][name] = (
                    sum(1 for i, v in p["verd"].items() if v == "saved" and rank.get(i, 999) <= 50),
                    sum(1 for i, v in p["verd"].items() if v == "saved"),
                    sum(1 for i, v in p["verd"].items() if v == "rejected" and rank.get(i, 999) <= 50),
                    sum(1 for i, v in p["verd"].items() if v == "rejected"))
            print(f"  {vname}: {name} done")
        del emb, index

    base = "old (bge-m3)"
    print(f"\n  1. LEAVE-ONE-OUT  ({n_hold} held-out titles, pooled; paired vs old)")
    print(f"  {'variant':<28}{'hit@20':>8}{'hit@50':>8}{'MRR':>8}{'95% CI (MRR gain)':>24}{'P(worse)':>10}")
    for v, rk in loo.items():
        n = max(len(rk), 1)
        line = (f"  {v:<28}{sum(1 for r in rk if r and r <= 20) / n:>8.3f}"
                f"{sum(1 for r in rk if r) / n:>8.3f}{sum(1.0 / r for r in rk if r) / n:>8.3f}")
        if v != base and base in loo:
            lo, hi, pw = boot(loo[base], rk)
            line += f"{f'[{lo:+.4f}, {hi:+.4f}]':>24}{pw:>9.0%}{' <<' if (lo > 0 or hi < 0) else ''}"
        print(line)

    def table(label, keep):
        n_k = sum(keep)
        print(f"\n  1b. {label}  ({n_k} titles)")
        if n_k == 0:
            return
        print(f"  {'variant':<28}{'hit@20':>8}{'hit@50':>8}{'MRR':>8}{'95% CI (MRR gain)':>24}{'P(worse)':>10}")
        for v, rk in loo.items():
            sub = [r for r, k in zip(rk, keep) if k]
            line = (f"  {v:<28}{sum(1 for r in sub if r and r <= 20) / n_k:>8.3f}"
                    f"{sum(1 for r in sub if r) / n_k:>8.3f}{sum(1.0 / r for r in sub if r) / n_k:>8.3f}")
            if v != base and base in loo:
                bsub = [r for r, k in zip(loo[base], keep) if k]
                lo, hi, pw = boot(bsub, sub)
                line += f"{f'[{lo:+.4f}, {hi:+.4f}]':>24}{pw:>9.0%}{' <<' if (lo > 0 or hi < 0) else ''}"
            print(line)

    if any(len(rk) != len(seen_flags) for rk in loo.values()):
        print("\n  1b. skipped: held-out lists differ in length")
    else:
        table("FOUND THEMSELVES (never shown as a pick) -- the fair test for new vectors",
              [not f for f in seen_flags])
        table("CAME FROM A PICK (shown by the live app first)", seen_flags)

    judged = [n for n, p in people.items()
              if any(v == "saved" for v in p["verd"].values())
              and any(v == "rejected" for v in p["verd"].values())]
    if judged:
        print("\n  2. SAVED vs REJECTED  (separation: 0.50 = no better than chance; in top 50 = would still be shown)")
        print(f"  {'variant':<28}" + "".join(f"{n[:16]:>30}" for n in judged))
        for v in sep:
            cells = []
            for n in judged:
                a, b, c, d_ = found[v][n]
                s = sep[v][n]
                cells.append(f"{s:.2f}  saved {a}/{b}  rej {c}/{d_}")
            print(f"  {v:<28}" + "".join(f"{c:>30}" for c in cells))
    else:
        print("\n  2. SAVED vs REJECTED: no tester used both buttons on this tab.")

    out.append(f"\n{'#' * 100}\n# {kind.upper()}\n{'#' * 100}")
    for name, p in people.items():
        out.append(f"\n===== {name}  ({len(p['ratings'])} rated) =====")
        for v in lists:
            recs = lists[v][name]
            old_ids = set(map(str, lists[base][name][cfg["id"]])) if base in lists and len(lists[base][name]) else set()
            out.append(f"\n  [{v}]")
            for i, r in recs.iterrows():
                rid = str(r[cfg["id"]])
                mark = {"saved": " [SAVED]", "rejected": " [REJECTED]"}.get(p["verd"].get(rid), "")
                new = "+" if (v != base and rid not in old_ids) else " "
                out.append(f"   {new}{i + 1:>3}. {str(r[cfg['title']])[:42]:44s}"
                           f"{str(r.get(cfg['creator'], '') or '')[:20]:22s}<- {str(r.get('because_of', ''))[:28]}{mark}")
        rej = [p["titles"].get(i, i) for i, v in p["verd"].items() if v == "rejected"]
        sav = [p["titles"].get(i, i) for i, v in p["verd"].items() if v == "saved"]
        if sav:
            out.append("\n  they SAVED: " + "; ".join(s[:30] for s in sav))
        if rej:
            out.append("  they REJECTED: " + "; ".join(s[:30] for s in rej))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with the testers' exported .json files")
    ap.add_argument("--kinds", nargs="+", default=["book", "movie"], choices=list(CFG))
    ap.add_argument("--book-variants", nargs="*", default=["qwen34b_blend50"])
    ap.add_argument("--movie-variants", nargs="*",
                    default=["qwen34b_blend50", "bge_qwen_cat50", "bge_qwenblend_cat50"])
    args = ap.parse_args()

    friends = load_friends(args.dir)
    if not friends:
        sys.exit(f"no Space backups found in {args.dir}")
    print(f"testers: {', '.join(friends)}")
    ns = load_ranker(SPACE_APP, require=("recommend_books", "recommend_movies"), verbose=False)
    # Book rules: read the series file straight from data\processed (the app's
    # loader downloads from the dataset repo, which the replay cannot do).
    if "BOOK_SERIES" in ns and "_BR_SERIES_TRIED" in ns:
        sp = PROCESSED / "book_series.parquet"
        if sp.exists():
            sdf = pd.read_parquet(sp)
            ns["BOOK_SERIES"].update({str(b): (str(n or ""), float(p)) for b, n, p in
                                      zip(sdf["book_id"], sdf["series"], sdf["position"])})
            print(f"book series: {len(ns['BOOK_SERIES']):,} books")
        ns["_BR_SERIES_TRIED"].append(1)
    out = [f"friends replay -- testers: {', '.join(friends)}",
           "'+' = a pick the old vectors did not show this person."]
    for kind in args.kinds:
        run_kind(kind, friends, args.book_variants if kind == "book" else args.movie_variants, ns, out)
    REPORT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\n  3. THE LISTS: wrote {REPORT}  -- read each tester's lists side by side.")


if __name__ == "__main__":
    main()
