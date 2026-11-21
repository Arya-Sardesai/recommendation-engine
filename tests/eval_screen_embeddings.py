"""
eval_screen_embeddings.py -- films and TV: are the Qwen vectors better than the
live BGE-M3 ones? The film/TV twin of eval_embeddings.py.

Compares the live vectors (M_EMB / T_EMB from app.py) with every variant
embed_books_alt.py --kind movie|tv wrote into data/processed/alt/. Nothing is
reimplemented: the users, splits, relevance rules and bootstrap come from the
existing harnesses, imported.

  --kind movie   MovieLens (eval_movielens): 300 users x 3 folds, recall@20
  --kind tv      MyAnimeList (eval_mal): ANIME recall, season-collapsed
                 + with --profile, leave-one-out on YOUR TV ratings (eval_tv_loo)
                 because anime recall says little about drama or comedy

TWO NUMBERS PER VARIANT (as for books)
  raw     nearest neighbours only: each liked title pulls its closest titles,
          a candidate scores the sum of its similarities. Isolates the vectors.
  ranker  the shipped recommend_movies / recommend_tv on those vectors, under
          each harness's own scoring protocol, award bonus on as shipped.
          MOVIE_SIM_SCALE etc. were tuned on BGE-M3, so a new model starts
          behind here until the sweeps are re-run.

ALSO
  --neighbours "Title" ...   each variant's nearest neighbours (same-creator left out)
  --profile backup.json      your top 20 on each variant, as the Space would show it

USAGE (repo root; -u so progress prints live)
  $env:PYTHONUTF8 = "1"
  python -u tests\\eval_screen_embeddings.py --kind movie --ml-dir data\\raw\\movies\\ml-25m
  python -u tests\\eval_screen_embeddings.py --kind tv --mal-dir data\\raw\\tv\\mal --profile $env:USERPROFILE\\Downloads\\my-recommendation-profile.json
  python -u tests\\eval_screen_embeddings.py --kind movie --neighbours "Parasite" "The Grand Budapest Hotel"
  python -u tests\\eval_screen_embeddings.py --kind movie --profile <backup.json> --lists-only
  ... --only qwen34b_blend50 --raw-only --users 100 --folds 1     # quick look

SWEEP ONE RANKER SETTING ON ONE SET OF VECTORS (Nov 10)
The film/TV twin of eval_sweep.py. When a variant wins "raw" but not "ranker",
the ranker's settings (tuned on BGE-M3) are the suspect; this re-tunes one.
  python -u tests\\eval_screen_embeddings.py --kind movie --ml-dir ml-25m --emb qwen34b_blend50 --sweep sim_scale --grid 1,1.5,2,3 --users 150 --folds 2
  (--emb live sweeps on the live vectors; the first --grid value is the baseline)
"""
import argparse
import inspect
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
RAW_K = 300          # neighbours per liked title in the raw eval (films are vote-filtered after)

KIND = {
    "movie": {"rank": "recommend_movies", "id": "id", "title": "title", "creator": "director",
              "tag_id": "movie_id", "rating_id": "movie_id",
              "ratings_key": "movie_ratings", "skip_key": "movie_skipped"},
    "tv":    {"rank": "recommend_tv", "id": "tmdb_id", "title": "name", "creator": "creator",
              "tag_id": "tv_id", "rating_id": "tv_id",
              "ratings_key": "tv_ratings", "skip_key": "tv_skipped"},
}


def discover(kind, only):
    out = []
    for f in sorted(ALT.glob(f"{kind}_embeddings_*.npy")):
        name = f.stem[len(f"{kind}_embeddings_"):]
        idx = ALT / f"{kind}_faiss_{name}.index"
        if "_smoke" in name or not idx.exists():
            continue
        if only and name not in only:
            continue
        out.append((name, f, idx))
    return out


def make_raw(df, id_col, min_votes):
    """A stand-in for recommend_*: embeddings only. Same call shape, so the
    existing harnesses can score it without knowing the difference."""
    ids = df[id_col].tolist()
    vc = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).to_numpy()
    ok = vc >= min_votes

    def raw(ratings, df_, emb, index, tags_df=None, n=50, **_):
        liked = [int(r["corpus_index"]) for r in ratings if r["rating"] >= 3.5]
        if not liked:
            liked = [int(r["corpus_index"]) for r in ratings]
        rated = {int(r["corpus_index"]) for r in ratings}
        D, I = index.search(np.ascontiguousarray(emb[liked], dtype="float32"), RAW_K + 1)
        score = {}
        for sims, idxs in zip(D, I):
            for s, i in zip(sims, idxs):
                i = int(i)
                if i >= 0 and i not in rated and ok[i]:
                    score[i] = score.get(i, 0.0) + float(s)
        top = sorted(score, key=score.get, reverse=True)[:n]
        return pd.DataFrame({id_col: [ids[i] for i in top], "corpus_index": top}), None
    return raw


def neighbours(titles, df, variants, cfg):
    tl = df[cfg["title"]].astype(str).str.lower()
    vc = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).to_numpy()
    for q in titles:
        hit = np.flatnonzero((tl == q.lower()).to_numpy())
        if not len(hit):
            hit = np.flatnonzero(tl.str.contains(q.lower(), regex=False).to_numpy())
        if not len(hit):
            print(f"\n'{q}': not in the catalogue")
            continue
        a = int(hit[np.argmax(vc[hit])])               # the best-known match
        row = df.iloc[a]
        creator = str(row.get(cfg["creator"], "") or "")
        yr = row.get("release_year", row.get("first_air_year", ""))
        print("\n" + "=" * 96)
        print(f"NEIGHBOURS of {row[cfg['title']]} ({creator or '?'}, {yr})"
              f"  -- same-creator titles left out; votes shown")
        print("=" * 96)
        for name, emb, index in variants:
            D, I = index.search(np.ascontiguousarray(emb[[a]], dtype="float32"), 40)
            print(f"\n  [{name}]")
            shown = 0
            for s, i in zip(D[0], I[0]):
                r = df.iloc[int(i)]
                c = str(r.get(cfg["creator"], "") or "")
                if int(i) == a or (creator and c == creator):
                    continue
                g = r.get("genres")
                g = ", ".join(str(x) for x in list(g)[:2]) if g is not None and not isinstance(g, (float, str)) else str(g or "")[:26]
                print(f"    {s:.3f}  {str(r[cfg['title']])[:40]:42s}{c[:18]:20s}{int(vc[int(i)]):>7,}  {g[:26]}")
                shown += 1
                if shown == 8:
                    break


def load_profile(path, df, cfg):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    data = raw.get("data", {}) if isinstance(raw, dict) else {}
    ratings = list(data.get(cfg["ratings_key"]) or [])
    skips = list(data.get(cfg["skip_key"]) or [])
    # corpus_index is a row position and goes stale; the id never does.
    pos = {str(t): i for i, t in enumerate(df[cfg["id"]])}
    out, lost = [], 0
    for r in ratings:
        i = pos.get(str(r.get(cfg["rating_id"], "")))
        if i is None:
            lost += 1
            continue
        out.append(dict(r, corpus_index=i))
    print(f"profile: {len(out)} rated ({lost} not in the catalogue), {len(skips)} 'Not interested'")
    return out, skips


def profile_lists(ratings, skips, df, variants, rec, tags_df, awards, cfg, n=20):
    lists = {}
    for name, emb, index in variants:
        kw = {"awards": awards} if awards else {}
        recs, _ = rec(ratings, df, emb, index, tags_df=tags_df, n=n, skip_ids=skips, **kw)
        lists[name] = recs.reset_index(drop=True)
    base = variants[0][0]
    live_ids = set(map(str, lists[base][cfg["id"]])) if len(lists[base]) else set()
    for name, recs in lists.items():
        ids = set(map(str, recs[cfg["id"]])) if len(recs) else set()
        print("\n" + "=" * 104)
        print(f"  {name}" + ("" if name == base else
                             f"   --  {len(ids & live_ids)}/{len(recs)} also in the live list"))
        print("=" * 104)
        for i, r in recs.iterrows():
            mark = " " if name == base else ("=" if str(r[cfg["id"]]) in live_ids else "+")
            print(f" {mark}{i + 1:>3}. {str(r[cfg['title']])[:40]:42s}"
                  f"{str(r.get(cfg['creator'], '') or '')[:20]:22s}<- {str(r.get('because_of', ''))[:30]}")
        if name != base and len(lists[base]):
            dropped = lists[base][~lists[base][cfg["id"]].astype(str).isin(ids)]
            if len(dropped):
                print(f"\n   dropped from the live list ({len(dropped)}): "
                      + "; ".join(str(t)[:28] for t in dropped[cfg["title"]]))


def sweep(args, cfg, ns, art, df):
    """One ranker setting, several values, ONE set of vectors; paired vs the
    first value. Loads only that variant (film files are ~1 GB each)."""
    import faiss
    rec = ns[cfg["rank"]]
    sig = inspect.signature(rec).parameters
    if args.sweep not in sig:
        sys.exit(f"{cfg['rank']} has no setting called {args.sweep}")
    if not args.grid:
        sys.exit("--sweep needs --grid, e.g. --grid 1,1.5,2,3")
    default = sig[args.sweep].default
    as_int = isinstance(default, int) and not isinstance(default, bool)
    grid = [int(float(x)) if as_int else float(x) for x in args.grid.split(",")]
    if len(grid) < 2:
        sys.exit("--grid needs at least two values")

    if args.emb == "live":
        ef, xf = Path(art["EMB"]), Path(art["FAISS"])
    else:
        ef = ALT / f"{args.kind}_embeddings_{args.emb}.npy"
        xf = ALT / f"{args.kind}_faiss_{args.emb}.index"
    if not ef.exists() or not xf.exists():
        sys.exit(f"{ef} (or its index) not found")
    emb = np.load(ef).astype("float32")
    index = faiss.read_index(str(xf))
    assert len(df) == emb.shape[0] == index.ntotal, "ALIGNMENT broken"
    print(f"  vectors: {args.emb}   sweeping {args.sweep} over {grid} "
          f"(shipped default: {default}); baseline = {grid[0]}")

    tags_df = None
    if "TAGS" in art and Path(art["TAGS"]).exists():
        t = pd.read_parquet(art["TAGS"])
        t[cfg["tag_id"]] = t[cfg["tag_id"]].astype(str)
        tags_df = t.pivot_table(index=cfg["tag_id"], columns="tag", values="score", fill_value=0.0)
    aw = {}
    if "AWARDS" in art and Path(art["AWARDS"]).exists() and "award_summaries" in ns:
        aw = {"awards": ns["award_summaries"](pd.read_parquet(art["AWARDS"]))}

    rows = []                 # (value, r20 mean, r20 se, r50 mean, paired handle)
    if args.kind == "movie":
        if not args.ml_dir:
            sys.exit("--kind movie --sweep needs --ml-dir")
        import eval_movielens as em
        users, _ = em.load_movielens(args.ml_dir, df, args.users, em.SEED)
        for v in grid:
            s, _ = em.eval_users(users, df, emb, index, tags_df, rec,
                                 params=dict(aw, **{args.sweep: v}), methods=("new",),
                                 label=f"{args.sweep} {v:g}: ", folds=args.folds)
            r = s["new"]
            rows.append((v, r["r20"][0], r["r20"][1], r["r50"][0], r))

        def paired(base, other):
            d, _, _ = em.paired_delta(base, other, "r20")
            lo, hi, pw = em.paired_bootstrap(base, other, "r20")
            return d, lo, hi, pw
        what = "MovieLens"
    else:
        if not args.mal_dir:
            sys.exit("--kind tv --sweep needs --mal-dir")
        import eval_mal as mal
        meta, ratings_csv, _ = mal.find_files(args.mal_dir)
        links = mal.build_links(meta, df)
        pos = {int(t): i for i, t in enumerate(df["tmdb_id"])}
        users = mal.load_users(ratings_csv, links, args.users)
        for v in grid:
            s, v20 = mal.eval_users(users, df, emb, index, tags_df, rec, links, pos,
                                    params=dict(mal.SCORING_PROTOCOL, **aw, **{args.sweep: v}),
                                    label=f"{args.sweep} {v:g}: ", folds=args.folds)
            rows.append((v, s["r20"][0], s["r20"][1], s["r50"][0], v20))

        def paired(base, other):
            return mal.paired_bootstrap(base, other)
        what = "MyAnimeList (ANIME recall)"

    print("\n" + "=" * 96)
    print(f"  {args.kind.upper()} / {args.sweep} on {args.emb}  --  {what}, {args.users} users, "
          f"{args.folds}-fold, paired vs {grid[0]:g}")
    print(f"{'value':<16}{'recall@20':>14}{'recall@50':>11}{'d r@20':>10}{'95% CI':>22}{'P(worse)':>9}")
    print("-" * 96)
    better, tied = [], []
    for v, m, se, r50, h in rows:
        line = f"{v:<6g}{'(base)' if v == grid[0] else '':<10}{m:>9.4f}±{se:<4.3f}{r50:>11.4f}"
        if v != grid[0]:
            d, lo, hi, pw = paired(rows[0][4], h)
            line += (f"{d:>+10.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}{pw:>8.0%}"
                     f"{' <<' if (lo > 0 or hi < 0) else ''}")
            (better if lo > 0 else tied if hi >= 0 else []).append(v)
        print(line)
    print("=" * 96)
    print(f"significantly better than {grid[0]:g}: {', '.join(f'{v:g}' for v in better) or 'none'}")
    print(f"tied with it: {', '.join(f'{v:g}' for v in tied) or 'none'}")
    print("Compare the best row here with the RANKER table of the full eval (same users only")
    print("if --users and --folds match).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KIND), required=True)
    ap.add_argument("--ml-dir", help="movie: MovieLens folder (ratings.csv, links.csv)")
    ap.add_argument("--mal-dir", help="tv: MyAnimeList folder")
    ap.add_argument("--profile", help="your Space backup: top-20 lists, and (tv) leave-one-out")
    ap.add_argument("--lists-only", action="store_true", help="with --profile: print the lists and stop")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="variant names (default: all for this kind)")
    ap.add_argument("--neighbours", nargs="*", default=[])
    ap.add_argument("--raw-only", action="store_true", help="skip the (slow) ranker pass")
    ap.add_argument("--sweep", help="a ranker setting to sweep, e.g. sim_scale")
    ap.add_argument("--grid", help="with --sweep: comma-separated values; the first is the baseline")
    ap.add_argument("--emb", default="live", help="with --sweep: the variant to sweep on (default: live)")
    args = ap.parse_args()
    cfg = KIND[args.kind]

    import faiss
    ns = load_ranker(SPACE_APP, require=(cfg["rank"],))
    art = resolve_artifacts(SPACE_APP, PROCESSED, kind=args.kind)
    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)

    if args.sweep:
        return sweep(args, cfg, ns, art, df)

    found = discover(args.kind, args.only)
    if not found:
        sys.exit(f"no {args.kind} variants in {ALT} -- run embed_books_alt.py --kind {args.kind} first")
    variants = [("bge-m3 (live)", np.load(art["EMB"]).astype("float32"),
                 faiss.read_index(str(art["FAISS"])))]
    for name, f, idx in found:
        emb = np.load(f).astype("float32")
        index = faiss.read_index(str(idx))
        if not (emb.shape[0] == index.ntotal == len(df)):
            print(f"  SKIP {name}: {emb.shape[0]:,} vectors vs {len(df):,} rows (another catalogue)")
            continue
        variants.append((name, emb, index))
    print(f"  catalogue {Path(art['CORPUS']).name}: {len(df):,} rows; "
          f"{len(variants) - 1} variant(s) + the live vectors")

    if args.neighbours:
        return neighbours(args.neighbours, df, variants, cfg)

    tags_df = None
    if "TAGS" in art and Path(art["TAGS"]).exists():
        t = pd.read_parquet(art["TAGS"])
        t[cfg["tag_id"]] = t[cfg["tag_id"]].astype(str)
        tags_df = t.pivot_table(index=cfg["tag_id"], columns="tag", values="score", fill_value=0.0)
    awards = None
    if "AWARDS" in art and Path(art["AWARDS"]).exists() and "award_summaries" in ns:
        awards = ns["award_summaries"](pd.read_parquet(art["AWARDS"]))
    rec = ns[cfg["rank"]]
    base = variants[0][0]

    prof = None
    if args.profile:
        prof = load_profile(args.profile, df, cfg)
        profile_lists(prof[0], prof[1], df, variants, rec, tags_df, awards, cfg)
        if args.lists_only:
            return

    # ---------------------------------------------------------------- films
    if args.kind == "movie":
        if not args.ml_dir:
            sys.exit("--kind movie needs --ml-dir (or --neighbours / --profile --lists-only)")
        import eval_movielens as em
        users, _ = em.load_movielens(args.ml_dir, df, args.users, em.SEED)
        modes = [("raw", make_raw(df, "id", em.MIN_VOTES), None)]
        if not args.raw_only:
            modes.append(("ranker", rec, {"awards": awards} if awards else None))
        res = {}
        for name, emb, index in variants:
            for mode, fn, params in modes:
                s, _ = em.eval_users(users, df, emb, index, tags_df, fn, params=params,
                                     methods=("new",), label=f"{name} / {mode}: ", folds=args.folds)
                res[(name, mode)] = s["new"]
        for mode, _, _ in modes:
            print("\n" + "=" * 104)
            print(f"  FILMS / {mode.upper()}  --  MovieLens, {args.users} users, {args.folds}-fold, paired vs {base}")
            print(f"{'variant':<30}{'recall@20':>14}{'recall@50':>11}{'hit@20':>9}{'d r@20':>10}{'95% CI':>22}{'P(worse)':>9}")
            print("-" * 104)
            for name, _, _ in variants:
                r = res[(name, mode)]
                line = (f"{name:<30}{r['r20'][0]:>9.4f}±{r['r20'][1]:<4.3f}"
                        f"{r['r50'][0]:>11.4f}{r['hit20'][0]:>9.3f}")
                if name != base:
                    d, _, _ = em.paired_delta(res[(base, mode)], r, "r20")
                    lo, hi, pw = em.paired_bootstrap(res[(base, mode)], r, "r20")
                    line += (f"{d:>+10.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}{pw:>8.0%}"
                             f"{' <<' if (lo > 0 or hi < 0) else ''}")
                print(line)
            print("=" * 104)
        print("<< = the range excludes zero. Films switch only if a variant is not worse under")
        print("the RANKER (after a MOVIE_SIM_SCALE sweep if raw wins but ranker does not) AND")
        print("the --neighbours / --profile lists read better.")
        return

    # ------------------------------------------------------------------- TV
    if args.mal_dir:
        import eval_mal as mal
        meta, ratings_csv, _ = mal.find_files(args.mal_dir)
        if not meta or not ratings_csv:
            sys.exit("could not identify the MAL csvs -- run eval_mal.py --stage inspect")
        links = mal.build_links(meta, df)
        pos = {int(t): i for i, t in enumerate(df["tmdb_id"])}
        users = mal.load_users(ratings_csv, links, args.users)
        modes = [("raw", make_raw(df, "tmdb_id", 0), {})]
        if not args.raw_only:
            modes.append(("ranker", rec, dict(mal.SCORING_PROTOCOL, **({"awards": awards} if awards else {}))))
        res = {}
        for name, emb, index in variants:
            for mode, fn, params in modes:
                s, v20 = mal.eval_users(users, df, emb, index, tags_df, fn, links, pos,
                                        params=params, label=f"{name} / {mode}: ", folds=args.folds)
                res[(name, mode)] = (s, v20)
        for mode, _, _ in modes:
            print("\n" + "=" * 100)
            print(f"  TV / {mode.upper()}  --  MyAnimeList (ANIME recall), {args.users} users, "
                  f"{args.folds}-fold, paired vs {base}")
            print(f"{'variant':<30}{'recall@20':>14}{'recall@50':>11}{'d r@20':>10}{'95% CI':>22}{'P(worse)':>9}")
            print("-" * 100)
            for name, _, _ in variants:
                s, v = res[(name, mode)]
                line = f"{name:<30}{s['r20'][0]:>9.4f}±{s['r20'][1]:<4.3f}{s['r50'][0]:>11.4f}"
                if name != base:
                    d, lo, hi, pw = mal.paired_bootstrap(res[(base, mode)][1], v)
                    line += (f"{d:>+10.4f}{f'[{lo:+.4f}, {hi:+.4f}]':>22}{pw:>8.0%}"
                             f"{' <<' if (lo > 0 or hi < 0) else ''}")
                print(line)
            print("=" * 100)
        print("This is ANIME recall. Read the leave-one-out table (--profile) beside it.")

    if prof:
        import eval_tv_loo as tvl
        ratings = prof[0]
        holdouts = [r for r in ratings if r.get("rating", 0) >= tvl.LIKE_HOLDOUT]
        print(f"\n  leave-one-out on your profile: {len(holdouts)} holdouts (rated >= {tvl.LIKE_HOLDOUT})")
        modes = [("raw", make_raw(df, "tmdb_id", 0), {})]
        if not args.raw_only:
            modes.append(("ranker", rec, dict({"min_votes": 0}, **({"awards": awards} if awards else {}))))
        ranks = {}
        for name, emb, index in variants:
            for mode, fn, params in modes:
                ranks[(name, mode)] = tvl.evaluate(ratings, df, emb, index, tags_df, fn, params,
                                                   tvl.MAX_K, label=f"{name} / {mode}: ")
        for mode, _, _ in modes:
            print("\n" + "=" * 96)
            print(f"  TV / {mode.upper()}  --  leave-one-out, YOUR profile, {len(holdouts)} holdouts, paired vs {base}")
            print(f"{'variant':<30}{'hit@10':>9}{'hit@20':>9}{'hit@50':>9}{'MRR':>8}{'95% CI (dMRR)':>22}{'P(worse)':>9}")
            print("-" * 96)
            for name, _, _ in variants:
                rk = ranks[(name, mode)]
                m = tvl.metrics(rk)
                h50 = sum(1 for r in rk if r and r <= 50) / max(len(rk), 1)
                line = f"{name:<30}{m['hit@10']:>9.3f}{m['hit@20']:>9.3f}{h50:>9.3f}{m['mrr']:>8.3f}"
                if name != base:
                    lo, hi, pw = tvl.bootstrap_rr(ranks[(base, mode)], rk)
                    line += (f"{f'[{lo:+.4f}, {hi:+.4f}]':>22}{pw:>8.0%}"
                             f"{' <<' if (lo > 0 or hi < 0) else ''}")
                print(line)
            print("=" * 96)
        print("One profile: wide error bars. It is here because it covers live-action TV,")
        print("which the anime table cannot.")
    elif not args.mal_dir:
        sys.exit("--kind tv needs --mal-dir and/or --profile (or --neighbours)")


if __name__ == "__main__":
    main()
