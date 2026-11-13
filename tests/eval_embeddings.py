"""
eval_embeddings.py -- is another embedding model better than the live BGE-M3
vectors, on MY catalogue?

Compares the live books vectors (from app.py's B_EMB / B_FAISS) with every
variant embed_books_alt.py wrote into data/processed/alt/. Same catalogue, same
embed text, same 300 goodbooks users and 3 folds for every variant, so the
per-user scores are paired.

TWO NUMBERS PER VARIANT, because they answer different questions
  raw     nearest neighbours only, no ranker: each liked book pulls its 100
          closest books and a candidate scores the sum of its similarities.
          This isolates the EMBEDDINGS. It is the fairer comparison.
  ranker  the shipped recommend_books on top of the variant's vectors (scoring
          protocol, forms + awards as on the Space). This is what a user would
          get -- but sim_scale, the dislike floor and the tag weight were all
          tuned on BGE-M3, so a new model starts at a disadvantage here. A
          variant that wins "raw" but not "ranker" needs the sweeps re-run
          (tests\\eval_sweep.py) before it is judged.

THE PICK (same rule as the award sweep)
  The smallest model whose raw score is statistically tied with the best one
  (paired bootstrap CI against the best includes 0). Then read --neighbours on
  the two known problem books before believing it: recall cannot see "cookbooks
  under Kitchen Confidential".

USAGE (repo root):
    python tests\\eval_embeddings.py --gb-dir data\\raw\\books\\goodbooks-10k
    python tests\\eval_embeddings.py --gb-dir ... --neighbours "Kitchen Confidential" "The Eyes Are the Best Part"
    python tests\\eval_embeddings.py --gb-dir ... --only qwen306b_d1024_none --users 100 --folds 1   # quick look
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_goodbooks as eg  # noqa: E402
from ranker_loader import load_ranker, resolve_artifacts  # noqa: E402

ALT = eg.PROCESSED / "alt"
RAW_K = 100          # neighbours pulled per liked book in the raw eval


def raw_knn(ratings, df, emb, index, tags_df=None, n=20, **_):
    """Embeddings only: no ranker, no tags, no priors."""
    liked = [r["corpus_index"] for r in ratings if r["rating"] >= eg.LIKE]
    if not liked:
        liked = [r["corpus_index"] for r in ratings]
    rated = {r["corpus_index"] for r in ratings}
    D, I = index.search(np.ascontiguousarray(emb[liked], dtype="float32"), RAW_K + 1)
    score = {}
    for sims, ids in zip(D, I):
        for s, i in zip(sims, ids):
            if i >= 0 and int(i) not in rated:
                score[int(i)] = score.get(int(i), 0.0) + float(s)
    top = sorted(score, key=score.get, reverse=True)[:n]
    return pd.DataFrame({"corpus_index": top}), None


def discover(only):
    out = []
    for f in sorted(ALT.glob("book_embeddings_*.npy")):
        name = f.stem[len("book_embeddings_"):]
        idx = ALT / f"book_faiss_{name}.index"
        if "_smoke" in name or not idx.exists():
            continue
        if only and name not in only:
            continue
        out.append((name, f, idx))
    return out


def neighbours(titles, df, variants):
    tl = df["title"].astype(str).str.lower()
    for q in titles:
        hit = np.flatnonzero(tl.str.contains(q.lower(), regex=False).to_numpy())
        if not len(hit):
            print(f"\n'{q}': not in the catalogue")
            continue
        rc = pd.to_numeric(df.get("ratings_count", pd.Series(0, index=df.index)),
                           errors="coerce").fillna(0).to_numpy()
        a = int(hit[np.argmax(rc[hit])])               # the most-rated edition
        author = str(df.iloc[a].get("primary_author", ""))
        print("\n" + "=" * 96)
        print(f"NEIGHBOURS of {df.iloc[a]['title']} ({author})  -- same-author books left out")
        print("=" * 96)
        for name, emb, index in variants:
            D, I = index.search(np.ascontiguousarray(emb[[a]], dtype="float32"), 40)
            print(f"\n  [{name}]")
            shown = 0
            for s, i in zip(D[0], I[0]):
                r = df.iloc[int(i)]
                if int(i) == a or str(r.get("primary_author", "")) == author:
                    continue
                g = r.get("genres")
                g = ", ".join(list(g)[:2]) if g is not None and not isinstance(g, float) else ""
                print(f"    {s:.3f}  {str(r['title'])[:44]:46s}{str(r.get('primary_author', ''))[:20]:22s}{g[:26]}")
                shown += 1
                if shown == 8:
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb-dir", required=True)
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="variant names to include (default: all)")
    ap.add_argument("--neighbours", nargs="*", default=[],
                    help="book titles: print each variant's nearest neighbours and stop")
    ap.add_argument("--raw-only", action="store_true", help="skip the (slow) ranker eval")
    args = ap.parse_args()

    import faiss
    ns = load_ranker(eg.SPACE_APP, require=("recommend_books",))
    art = resolve_artifacts(eg.SPACE_APP, eg.PROCESSED, kind="book")
    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)

    found = discover(args.only)
    if not found:
        sys.exit(f"no variants in {ALT} -- run notebooks\\pipeline\\embed_books_alt.py first")
    variants = [("bge-m3 (live)", np.load(art["EMB"]).astype("float32"),
                 faiss.read_index(str(art["FAISS"])))]
    for name, f, idx in found:
        emb = np.load(f).astype("float32")
        index = faiss.read_index(str(idx))
        if not (emb.shape[0] == index.ntotal == len(df)):
            print(f"  SKIP {name}: {emb.shape[0]:,} vectors / {index.ntotal:,} index entries "
                  f"vs {len(df):,} books (built on another catalogue)")
            continue
        variants.append((name, emb, index))
    print(f"  catalogue {Path(art['CORPUS']).name}: {len(df):,} books; "
          f"{len(variants) - 1} variant(s) + the live vectors")

    if args.neighbours:
        return neighbours(args.neighbours, df, variants)

    tags_df = eg.load_tag_matrix(art["TAGS"]) if "TAGS" in art and art["TAGS"].exists() else None
    kw = {}
    if "AWARDS" in art and art["AWARDS"].exists() and "book_award_summaries" in ns:
        kw["awards"] = ns["book_award_summaries"](pd.read_parquet(art["AWARDS"]))
    if "FORMS" in art and art["FORMS"].exists():
        f = pd.read_parquet(art["FORMS"])
        kw["forms"] = dict(zip(f["book_id"].astype(str), f["form"].astype(str)))
    eg.LINKS = eg.build_links(Path(args.gb_dir) / "books.csv", df)
    users = eg.load_users(Path(args.gb_dir) / "ratings.csv", eg.LINKS, args.users)

    modes = [("raw", raw_knn, {})]
    if not args.raw_only:
        modes.append(("ranker", ns["recommend_books"], dict(eg.SCORING_PROTOCOL, **kw)))
    res = {}
    for name, emb, index in variants:
        for mode, rec, params in modes:
            s, _ = eg.eval_users(users, df, emb, index, tags_df, rec, params=params,
                                 label=f"{name} / {mode}: ", folds=args.folds)
            res[(name, mode)] = (s["r20"], s["hit20"][0], s.pop("_per_user"))

    base = variants[0][0]
    for mode, _, _ in modes:
        print("\n" + "=" * 100)
        print(f"  {mode.upper()}  --  {args.users} users, {args.folds}-fold, paired vs {base}")
        print(f"{'variant':<30}{'recall@20':>14}{'hit@20':>9}{'d vs live':>11}{'95% CI':>24}{'P(worse)':>10}")
        print("-" * 100)
        for name, _, _ in variants:
            (m, se), hit, per = res[(name, mode)]
            line = f"{name:<30}{m:>9.4f}±{se:<4.3f}{hit:>9.3f}"
            if name != base:
                d, lo, hi, pw = eg.paired_bootstrap(res[(base, mode)][2], per)
                ci = f"[{lo:+.4f}, {hi:+.4f}]"
                line += f"{d:>+11.4f}{ci:>24}{pw:>9.0%}{' <<' if (lo > 0 or hi < 0) else ''}"
            print(line)
        print("=" * 100)

    best = max(variants, key=lambda v: res[(v[0], "raw")][0][0])[0]
    tied = []
    for name, _, _ in variants:
        if name == best:
            tied.append(name)
            continue
        _, lo, hi, _ = eg.paired_bootstrap(res[(best, "raw")][2], res[(name, "raw")][2])
        if hi >= 0:
            tied.append(name)
    print(f"\nbest raw score: {best}")
    print(f"statistically tied with it: {', '.join(t for t in tied if t != best) or 'none'}")
    if base in tied:
        print("-> the live BGE-M3 vectors are as good as anything tested. Nothing to switch to.")
    else:
        print("-> a variant beats the live vectors on raw retrieval. Before switching: read "
              "--neighbours on the\n   problem books, then re-run the ranker sweeps "
              "(sim_scale, tag_weight) on the smallest tied variant.")


if __name__ == "__main__":
    main()
