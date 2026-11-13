"""
combine_embeddings.py -- use TWO different models at once, without re-encoding.

blend_embeddings.py averages two variants of the SAME model. Vectors from
different models (BGE-M3 and Qwen3) live in different spaces and cannot be
averaged -- but they can be laid side by side:

    combined = [ sqrt(1-w) * live_vector , sqrt(w) * qwen_vector ]

Both halves are unit length, so the combined vector is too, and its cosine is
exactly   (1-w) * cos_live + w * cos_qwen   -- two models voting on every pair.

WHY TRY IT ON TV
On the anime eval the plain Qwen vectors TIED the live ones, yet the two
models' top-20 lists for the same profile shared only 7 titles. Tied but
different is the case where a vote of both usually beats either alone.

Writes data/processed/alt/<kind>_embeddings_<out>.npy + the index (2,048
numbers per title). eval_screen_embeddings.py picks it up like any variant.
No GPU; about a minute.

USAGE (repo root):
    python notebooks\\pipeline\\combine_embeddings.py --kind tv
    python notebooks\\pipeline\\combine_embeddings.py --kind tv --w 0.3
"""
import argparse
import sys
from pathlib import Path

import numpy as np

PROCESSED = Path("data/processed")
ALT = PROCESSED / "alt"
LIVE = {
    "tv": "tv_embeddings_bgem3_v3_kw_notitle.npy",
    "movie": "movie_embeddings_bgem3_v3_kw2.npy",
    "book": "book_embeddings_bgem3_v2_hc4_notitle.npy",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(LIVE), required=True)
    ap.add_argument("--live", help="the live .npy (default: the file app.py serves for --kind)")
    ap.add_argument("--b", default="qwen34b_d1024_none_8bit", help="the alt/ variant to pair it with")
    ap.add_argument("--w", type=float, default=0.5, help="weight on --b (0 = live only, 1 = --b only)")
    ap.add_argument("--out", help="variant name (default: bge_qwen_cat<w*100>)")
    args = ap.parse_args()
    if not 0 < args.w < 1:
        sys.exit("--w must be between 0 and 1")
    out = args.out or f"bge_qwen_cat{int(round(args.w * 100)):02d}"
    k = args.kind

    live_path = Path(args.live) if args.live else PROCESSED / LIVE[k]
    b_path = ALT / f"{k}_embeddings_{args.b}.npy"
    for p in (live_path, b_path):
        if not p.exists():
            sys.exit(f"{p} not found -- run from the repo root")
    a = np.load(live_path).astype("float32")
    b = np.load(b_path).astype("float32")
    if a.shape[0] != b.shape[0]:
        sys.exit(f"row counts differ: {a.shape[0]:,} live vs {b.shape[0]:,} in {args.b}")
    # each half to unit length first, so neither model outvotes the other by scale
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    v = np.hstack([np.sqrt(1 - args.w) * a, np.sqrt(args.w) * b]).astype("float32")
    del a, b
    norms = np.linalg.norm(v, axis=1)
    assert np.isfinite(v).all() and abs(norms.min() - 1) < 1e-3 and abs(norms.max() - 1) < 1e-3

    import faiss
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    np.save(ALT / f"{k}_embeddings_{out}.npy", v)
    faiss.write_index(index, str(ALT / f"{k}_faiss_{out}.index"))
    D, I = index.search(v[:1], 2)
    assert I[0][0] == 0 or D[0][0] - D[0][1] < 1e-4, "row 0 did not retrieve itself"
    print(f"wrote {k} variant {out}: {v.shape[0]:,} x {v.shape[1]}  "
          f"({1 - args.w:.0%} {live_path.name} + {args.w:.0%} {args.b})")
    print(f"ALIGNMENT: {v.shape[0]:,} vectors == {index.ntotal:,} index entries")


if __name__ == "__main__":
    main()
