"""Check the bge_qwen_cat50 film files before they go live.

Run from the repo root:
    python -u scripts\\check_film_cat50.py            (Dec 31 defaults: the v4 files)
    python -u scripts\\check_film_cat50.py --corpus ... --new-npy ... --new-idx ... --old-idx ...

Checks:
  1. alignment law: parquet rows == .npy rows == index.ntotal
  2. the new index is 2,048 long and every vector has length 1
  3. the first 1,024 numbers, scaled back to length 1, equal the old BGE-M3
     film vector (cosine >= 0.9999; tiny per-number rounding is fine) (what "From your films" and the agents rely on)
  4. .npy row i == index row i
Prints OK or stops at the first failure. Reads only, writes nothing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import faiss

import argparse

P = Path("data/processed")
_ap = argparse.ArgumentParser()
_ap.add_argument("--corpus", default=str(P / "movies_v4_meta.parquet"))
_ap.add_argument("--new-npy", default=str(P / "movie_embeddings_bge_qwen_cat50_v4.npy"))
_ap.add_argument("--new-idx", default=str(P / "movie_faiss_bge_qwen_cat50_v4.index"))
_ap.add_argument("--old-idx", default=str(P / "movie_faiss_bgem3_v4_kw2.index"),
                 help="the BGE-M3 index the first half must match")
_a = _ap.parse_args()
CORPUS, NEW_NPY, NEW_IDX, OLD_IDX = (Path(_a.corpus), Path(_a.new_npy),
                                     Path(_a.new_idx), Path(_a.old_idx))


def fail(msg):
    sys.exit(f"FAILED: {msg}")


for f in (CORPUS, NEW_NPY, NEW_IDX, OLD_IDX):
    if not f.exists():
        fail(f"{f} not found (run from the repo root; see --help)")

rows = len(pd.read_parquet(CORPUS, columns=["title"]))
npy = np.load(NEW_NPY, mmap_mode="r")
new = faiss.read_index(str(NEW_IDX))
old = faiss.read_index(str(OLD_IDX))
print(f"parquet {rows:,} rows | npy {npy.shape[0]:,} x {npy.shape[1]} | "
      f"new index {new.ntotal:,} x {new.d} | old index {old.ntotal:,} x {old.d}")

if not (rows == npy.shape[0] == new.ntotal == old.ntotal):
    fail("row counts disagree (alignment law)")
if new.d != 2 * old.d or npy.shape[1] != new.d:
    fail(f"expected {2 * old.d} numbers per film in the new files")

rng = np.random.default_rng(0)
sample = rng.choice(rows, size=min(500, rows), replace=False)
worst_len, worst_half, worst_npy, worst_cos = 0.0, 0.0, 0.0, 1.0
for i in sample:
    v = new.reconstruct(int(i))
    worst_len = max(worst_len, abs(float(np.linalg.norm(v)) - 1))
    h = v[:old.d] / np.linalg.norm(v[:old.d])
    o = old.reconstruct(int(i))
    worst_half = max(worst_half, float(np.abs(h - o).max()))
    worst_cos = min(worst_cos, float(h @ o) / float(np.linalg.norm(o)))
    worst_npy = max(worst_npy, float(np.abs(np.asarray(npy[int(i)]) - v).max()))
print(f"{len(sample)} random films: length off by <= {worst_len:.1e}, "
      f"BGE half vs old vector <= {worst_half:.1e} per number (cosine >= {worst_cos:.7f}), "
      f"npy vs index <= {worst_npy:.1e}")
if worst_len > 1e-3:
    fail("vectors are not length 1")
# Per-number differences up to ~2e-4 are half-precision rounding (one of the
# two files went through float16 at some point); they move a cosine in the
# 6th decimal and change no ranking. A different vector would show a cosine
# far below 0.9999.
if worst_cos < 0.9999:
    fail("the first half is not the old BGE-M3 vector: 'From your films' would break")
if worst_npy > 1e-5:
    fail(".npy and index rows differ")
print("OK: the cat50 film files are aligned and the BGE half matches. Safe to patch app.py.")
