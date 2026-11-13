"""
add_qwen_books.py -- switch the BOOKS tab to the Qwen3-Embedding-4B blend vectors.

WHY (Nov 9-10, goodbooks 300 users x 3 folds, paired vs BGE-M3)
    raw retrieval   0.0319 -> 0.0568  (+78%)
    full ranker     0.0164 -> 0.0204  (+24%, CI excludes zero)
    sim_scale sweep on the blend: 2/3/4/5 all tied, so BOOK sim_scale stays 3.
The blend is the average of two Qwen3-4B (8-bit) passes over the same embed
text: one plain (what the book is about), one with a tone instruction (how it
reads). Problem books: The Alchemist stops matching Fullmetal Alchemist.

WHAT CHANGES (hf-space/app.py)
  1. B_EMB / B_FAISS point at the blend files.
  2. B_XM_FAISS: the OLD BGE-M3 book index stays, used ONLY by the "From your
     films" strip. That strip searches books with FILM vectors, and films are
     still BGE-M3: two models' vectors are both 1,024 numbers, so searching one
     with the other would not error -- it would quietly return nonsense. The
     strip therefore keeps both sides on BGE-M3 and behaves exactly as today.
     It is loaded lazily (only for someone with film ratings); ~350 MB.
  3. APP_VERSION bump.

Nothing else: ratings store ids, not vectors, so every saved profile works.

BEFORE RUNNING (repo root) -- give the blend files their live names:
    Copy-Item data\\processed\\alt\\book_embeddings_qwen34b_blend50.npy data\\processed\\book_embeddings_qwen4b_blend50_v2_hc4.npy
    Copy-Item data\\processed\\alt\\book_faiss_qwen34b_blend50.index    data\\processed\\book_faiss_qwen4b_blend50_v2_hc4.index
    python scripts\\upload_data.py book_faiss_qwen4b_blend50_v2_hc4.index
The upload is inert: the live Space keeps reading the old file name until the
patched app.py is pushed. (The app downloads its files from the data repo even
when run locally, so the upload has to come before a local test.)

USAGE (repo root):
    python add_qwen_books.py            # dry run
    python add_qwen_books.py --write    # edits ..\\hf-space\\app.py, keeps app.py.bak_qwen
ROLLBACK: restore the two old lines (kept as comments above the new ones).
"""
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SPACE = REPO.parent / "hf-space"
APP = Path(sys.argv[sys.argv.index("--app") + 1]) if "--app" in sys.argv else SPACE / "app.py"
NEW_EMB = "book_embeddings_qwen4b_blend50_v2_hc4.npy"
NEW_IDX = "book_faiss_qwen4b_blend50_v2_hc4.index"

EDITS = [
    ("constants",
     'B_EMB    = "book_embeddings_bgem3_v2_hc4_notitle.npy"\n'
     'B_FAISS  = "book_faiss_bgem3_v2_hc4_notitle.index"\n',
     '# B_EMB    = "book_embeddings_bgem3_v2_hc4_notitle.npy"   # BGE-M3 -- rollback\n'
     '# B_FAISS  = "book_faiss_bgem3_v2_hc4_notitle.index"      # BGE-M3 -- rollback\n'
     '# Nov 11: Qwen3-Embedding-4B, plain + tone passes averaged ("blend50").\n'
     '# goodbooks 300x3 paired vs BGE-M3: raw recall@20 +78%, full ranker +24%.\n'
     f'B_EMB    = "{NEW_EMB}"\n'
     f'B_FAISS  = "{NEW_IDX}"\n'
     '# The BGE-M3 book index, kept ONLY for "From your films": that strip searches\n'
     '# books with film vectors, and films are still BGE-M3. Same model both sides.\n'
     'B_XM_FAISS = "book_faiss_bgem3_v2_hc4_notitle.index"\n'),
    ("loader",
     '@st.cache_resource\ndef load_books_index():\n    return faiss.read_index(_dl(B_FAISS))\n',
     '@st.cache_resource\ndef load_books_index():\n    return faiss.read_index(_dl(B_FAISS))\n'
     '\n\n@st.cache_resource\ndef load_books_xm_index():\n'
     '    """Book index in the FILM vectors\' space, for the cross-modal strip only.\n'
     '    When the two constants name the same file there is nothing extra to load."""\n'
     '    if B_XM_FAISS == B_FAISS:\n        return load_books_index()\n'
     '    return faiss.read_index(_dl(B_XM_FAISS))\n'),
    ("films strip uses it",
     '''                _xm = _rec_cached("b_xm", recommend_books_from_watching,
                    _xm_ratings, m_df, m_emb, b_df, b_emb, b_index,''',
     '''                _bx_index = load_books_xm_index()      # lazy: only with film ratings
                _xm = _rec_cached("b_xm", recommend_books_from_watching,
                    _xm_ratings, m_df, m_emb, b_df, IndexVectors(_bx_index), _bx_index,'''),
]


def main():
    write = "--write" in sys.argv
    src = APP.read_text(encoding="utf-8")
    if "B_XM_FAISS" in src:
        sys.exit("app.py already has this change -- nothing to do")
    bad = []
    for name, old, _ in EDITS:
        n = src.count(old)
        print(f"  {'ok ' if n == 1 else 'BAD'}  {name:<22} matches {n}")
        if n != 1:
            bad.append(name)
    import re
    ver = re.findall(r'APP_VERSION = "(\d{4}-\d{2}-\d{2})"', src)
    print(f"  {'ok ' if len(ver) == 1 else 'BAD'}  {'version':<22} currently {ver[0] if ver else '?'}")
    if len(ver) != 1:
        bad.append("version")
    for f in (NEW_EMB, NEW_IDX):
        ok = (REPO / "data" / "processed" / f).exists()
        print(f"  {'ok ' if ok else 'MISSING'}  data/processed/{f}")
        if not ok:
            bad.append(f)
    if bad:
        sys.exit("\nnot written. If a file is MISSING, run the two Copy-Item lines in the "
                 "docstring first; otherwise send me the current app.py.")
    new = src
    for _, old, rep in EDITS:
        new = new.replace(old, rep, 1)
    new = new.replace(f'APP_VERSION = "{ver[0]}"', 'APP_VERSION = "2026-11-11"', 1)
    compile(new, str(APP), "exec")
    if not write:
        print("\ndry run OK. Upload the index (see docstring), then re-run with --write.")
        return
    shutil.copy2(APP, APP.with_name("app.py.bak_qwen"))
    APP.write_text(new, encoding="utf-8")
    print(f"\nwrote {APP} (backup app.py.bak_qwen)")
    print("Test locally: streamlit run ../hf-space/app.py   -- do NOT push yet.")


if __name__ == "__main__":
    main()
