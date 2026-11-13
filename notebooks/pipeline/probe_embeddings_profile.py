"""
probe_embeddings_profile.py -- what would MY "For you" books list look like on
the new embedding vectors?

Runs your real profile through the books ranker exactly as the Space does
(same defaults, shelf gate, award bonus, your "Not interested" clicks) once on
the live BGE-M3 vectors and once on each variant in data/processed/alt/, then
prints each top 20 side by side with:

    =   also in the live top 20
    +   new: not in the live top 20
    <-  the book of yours it came from (the anchor)

and, at the end, the live books each variant DROPPED.

CAVEAT: the ranker's knobs (sim_scale, the dislike floor, tag weight) were
tuned on BGE-M3. Qwen's similarities sit lower (~0.6-0.7 vs ~0.7), so the
tag/quality terms count for relatively more on Qwen until the sweeps are
re-run. Read the lists for "is this my taste?", not for exact order.

READ-ONLY. Nothing is written.

USAGE (repo root):
    python notebooks\\pipeline\\probe_embeddings_profile.py --ratings %USERPROFILE%\\Downloads\\my-recommendation-profile.json
    ... --only qwen34b_d1024_none_8bit          # just one variant
    ... --pin "The Palace of Illusions" "Just Kids"   # try "Focus on" (needs add_book_pins.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranker_loader import load_ranker, resolve_artifacts  # noqa: E402
from probe_why_books import load_book_ratings  # noqa: E402

SPACE_APP = REPO_ROOT.parent / "hf-space" / "app.py"
PROCESSED = REPO_ROOT / "data" / "processed"
ALT = PROCESSED / "alt"


def load_skips(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        return list(raw["data"].get("skipped") or [])
    return []


def variants(only):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True, help="the Space's backup file")
    ap.add_argument("--app", default=str(SPACE_APP))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--only", nargs="*", help="variant names (default: all in alt/)")
    ap.add_argument("--pin", nargs="*", default=[],
                    help="titles of YOUR rated books to pin (Focus on), in order")
    args = ap.parse_args()

    import faiss
    app = Path(args.app)
    ns = load_ranker(app, require=("recommend_books", "_migrate_book_ratings"), verbose=False)
    art = resolve_artifacts(app, PROCESSED, kind="book", verbose=False)

    df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)
    t = pd.read_parquet(art["TAGS"])
    t["book_id"] = t["book_id"].astype(str)
    tags_df = t.pivot_table(index="book_id", columns="tag", values="score", fill_value=0.0)
    kw = {}
    if "FORMS" in art and art["FORMS"].exists():
        f = pd.read_parquet(art["FORMS"])
        kw["forms"] = dict(zip(f["book_id"].astype(str), f["form"].astype(str)))
    if "AWARDS" in art and art["AWARDS"].exists() and "book_award_summaries" in ns:
        kw["awards"] = ns["book_award_summaries"](pd.read_parquet(art["AWARDS"]))

    ratings = load_book_ratings(args.ratings)
    ratings, *_ = ns["_migrate_book_ratings"](ratings, df)
    skips = load_skips(args.ratings)
    print(f"profile: {len(ratings)} books rated, {len(skips)} 'Not interested'")
    if args.pin:
        pins = []
        for q in args.pin:
            hit = [r for r in ratings if q.lower() in str(r.get("matched_title", "")).lower()]
            if not hit:
                sys.exit(f"--pin '{q}': not among your rated books")
            if hit[0]["rating"] < 3.5:
                print(f"  NOTE '{hit[0]['matched_title']}' is rated {hit[0]['rating']} -- below 3.5, "
                      "so it is not an anchor and the pin is ignored")
            pins.append(str(hit[0]["book_id"]))
            print(f"  pinned: {hit[0]['matched_title']}")
        kw["pin"] = pins

    sets = [("bge-m3 (live)", Path(art["EMB"]), Path(art["FAISS"]))] + variants(args.only)
    lists = {}
    for name, ef, xf in sets:
        emb = np.load(ef).astype("float32")
        index = faiss.read_index(str(xf))
        if not (len(df) == emb.shape[0] == index.ntotal):
            print(f"  SKIP {name}: built on another catalogue")
            continue
        recs, _ = ns["recommend_books"](ratings, df, emb, index, tags_df=tags_df,
                                        n=args.n, skip_ids=skips, **kw)
        lists[name] = recs.reset_index(drop=True)
        del emb, index

    live = lists["bge-m3 (live)"]
    live_ids = set(map(str, live["book_id"]))
    for name, recs in lists.items():
        ids = set(map(str, recs["book_id"]))
        same = len(ids & live_ids)
        print("\n" + "=" * 104)
        head = f"  {name}" + ("" if name.startswith("bge") else
                             f"   --  {same}/{len(recs)} also in the live list, "
                             f"{len(recs) - same} new")
        print(head)
        print("=" * 104)
        for i, r in recs.iterrows():
            mark = " " if name.startswith("bge") else ("=" if str(r["book_id"]) in live_ids else "+")
            because = str(r.get("because_of", ""))[:30]
            print(f" {mark}{i + 1:>3}. {str(r['title'])[:40]:42s}{str(r.get('author', ''))[:20]:22s}"
                  f"<- {because}")
        if not name.startswith("bge"):
            dropped = live[~live["book_id"].astype(str).isin(ids)]
            if len(dropped):
                print(f"\n   dropped from the live list ({len(dropped)}):")
                for _, r in dropped.iterrows():
                    print(f"        {str(r['title'])[:44]:46s}{str(r.get('author', ''))[:22]}")

    print("\nRead each list as: would I actually pick these up? Count the '+' books you'd")
    print("read vs the dropped books you'd miss. That count is the verdict for your profile.")


if __name__ == "__main__":
    main()
