"""
blend_embeddings.py -- one vector that carries both WHAT a book is about and
HOW it reads, from two variants already on disk. No GPU, no re-encoding.

    blend = normalise( (1 - w) * plain + w * tone )

The plain 4B vectors match on subject (Kitchen Confidential -> chef memoirs);
the tone 4B vectors match on voice (Kitchen Confidential -> Bossypants, Norm
Macdonald, The Rum Diary). The blend's cosine is a weighted mix of the two
similarities, so a neighbour has to be close on both to rank high.

Writes data/processed/alt/book_embeddings_<out>.npy + book_faiss_<out>.index,
which eval_embeddings.py and probe_embeddings_profile.py pick up like any other
variant.

USAGE (repo root, ~1 minute):
    python notebooks\\pipeline\\blend_embeddings.py                    # w = 0.5
    python notebooks\\pipeline\\blend_embeddings.py --w 0.3
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ALT = Path("data/processed/alt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["book", "movie", "tv"], default="book")
    ap.add_argument("--a", default="qwen34b_d1024_none_8bit", help="the subject variant")
    ap.add_argument("--b", default="qwen34b_d1024_tone_8bit", help="the voice variant")
    ap.add_argument("--w", type=float, default=0.5, help="weight on --b (0 = all a, 1 = all b)")
    ap.add_argument("--out", help="variant name (default: qwen34b_blend<w*100>)")
    args = ap.parse_args()
    out = args.out or f"qwen34b_blend{int(round(args.w * 100)):02d}"

    k = args.kind
    a = np.load(ALT / f"{k}_embeddings_{args.a}.npy").astype("float32")
    b = np.load(ALT / f"{k}_embeddings_{args.b}.npy").astype("float32")
    if a.shape != b.shape:
        sys.exit(f"shapes differ: {a.shape} vs {b.shape}")
    v = (1 - args.w) * a + args.w * b
    del a, b
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    assert np.isfinite(v).all()

    import faiss
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    np.save(ALT / f"{k}_embeddings_{out}.npy", v)
    faiss.write_index(index, str(ALT / f"{k}_faiss_{out}.index"))
    D, I = index.search(v[:1], 2)
    assert I[0][0] == 0 or D[0][0] - D[0][1] < 1e-4, "row 0 did not retrieve itself"
    print(f"wrote {k} variant {out}: {v.shape[0]:,} x {v.shape[1]}  (w = {args.w} on {args.b})")
    print(f"ALIGNMENT: {v.shape[0]:,} vectors == {index.ntotal:,} index entries")


if __name__ == "__main__":
    main()
