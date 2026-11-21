"""
compare_book_queries.py -- which query encoder should free-text BOOK search use?

The ranker's book vectors are Qwen3-Embedding-4B, built by blend_embeddings.py:

    book = normalise( 0.5 * plain + 0.5 * tone )
      plain : the embed text, no instruction        (qwen34b_d1024_none_8bit)
      tone  : the embed text with TONE_TASK         (qwen34b_d1024_tone_8bit)
      both cut to 1,024 numbers and re-normalised   (embed_books_alt.py)

The agent's free-text search currently encodes the request with BGE-M3 and
searches the BGE-M3 book index (B_XM_FAISS). This compares three ways, on the
same requests, with the same filters the agent applies (agent.semantic_hits:
servable, not rated, not by a rated author, one edition per work, at most
2 books per author):

  bge        BGE-M3 query  ->  BGE-M3 book index            (what ships now)
  qwen       Qwen 4B query with a retrieval instruction  ->  the Qwen book index
             (Qwen3's documented query format: "Instruct: <task>\\nQuery:<text>")
  qwen_mix   normalise(0.5 * that query + 0.5 * the request encoded with the
             books' own TONE_TASK)  ->  the Qwen book index. Mirrors how the
             book vectors were built, so mood words meet the tone half.

There is no score here: read the lists. A row is marked
    *  in all three lists    +  only in this list
Writes tests\\book_query_compare.txt as well as printing it.

COST OF A WIN: a Qwen query needs the 4B model loaded (8-bit, ~5 GB of GPU)
in whatever runs the agent. On the laptop that means bitsandbytes on Windows
or Docker; on a CPU-only Space it is probably too slow per request. Decide
with that in mind.

USAGE: Docker with the GPU, from the repo root -- tests\\compare_book_queries.ps1
"""
import argparse
import gc
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "notebooks" / "pipeline"))

import space_ranker as sr  # noqa: E402
from agent import semantic_hits  # noqa: E402
from agent_common import RETRIEVAL_TASK, _quiet  # noqa: E402  (one copy of the query instruction)

QUERIES = [
    # the five from smoke_agents
    "a heist with dark humour",
    "non-fiction about crime in Mumbai",
    "cozy fantasy with found family",
    "a slow literary novel about grief",
    "hard science fiction about first contact",
    # more mood and voice, where BGE-M3 was weakest
    "a funny, warm small-town mystery",
    "a bleak thriller about money and ambition",
    "a satirical novel about office life",
    "a sprawling Indian family saga across generations",
    "short punchy noir with a cynical narrator",
    "a memoir by a comedian",
    "historical fiction set in Mumbai",
]

def cut(v, dim):
    v = np.asarray(v, dtype="float32")[:, :dim]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(sr.DEFAULT_PROFILE))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--quant", choices=["8bit", "4bit", "none"], default="8bit",
                    help="must fit the GPU; the book vectors were built at 8bit")
    ap.add_argument("--w", type=float, default=0.5, help="tone weight in qwen_mix (blend used 0.5)")
    ap.add_argument("--queries", nargs="*", help="replace the built-in list")
    args = ap.parse_args()
    queries = args.queries or QUERIES

    b = sr.load("book")
    raw = Path(args.profile).read_text(encoding="utf-8")
    ratings, skipped = sr.read_profile(raw, "book")
    ratings, _ = sr.normalize_ratings(b, ratings)
    bge_index, qwen_index = sr.text_index(b), b["index"]
    dim = int(qwen_index.d)
    print(f"profile {len(ratings)} books | BGE index {b['text_index_file']} ({int(bge_index.d)}d) | "
          f"Qwen index {b['files']['FAISS']} ({dim}d)")
    if b["files"]["FAISS"] == b.get("text_index_file"):
        sys.exit("The ranker index IS the BGE-M3 index: there is no Qwen index to compare.")

    # 1. BGE-M3, then free it: the 4B model needs the GPU memory.
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"encoding {len(queries)} queries with BGE-M3 on {dev} ...", flush=True)
    m = SentenceTransformer("BAAI/bge-m3", device=dev)
    q_bge = m.encode(queries, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    del m
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 2. Qwen3-Embedding-4B, loaded exactly as the book vectors were made.
    from embed_books_alt import TONE_TASK, load_model
    print(f"loading Qwen/Qwen3-Embedding-4B ({args.quant}) ...", flush=True)
    with _quiet():                      # silences the per-batch MatMul8bitLt warning
        qm = load_model("Qwen/Qwen3-Embedding-4B", args.quant, 512)
        enc = dict(convert_to_numpy=True, normalize_embeddings=False, batch_size=4)
        q_ret = cut(qm.encode(queries, prompt=f"Instruct: {RETRIEVAL_TASK}\nQuery:", **enc), dim)
        q_tone = cut(qm.encode(queries, prompt=f"Instruct: {TONE_TASK}\nQuery:", **enc), dim)
    q_mix = (1 - args.w) * q_ret + args.w * q_tone
    q_mix /= np.linalg.norm(q_mix, axis=1, keepdims=True)

    df = b["df"]
    forms = b["forms"] or {}

    def label(p):
        r = df.iloc[p]
        f = forms.get(str(r["book_id"]), "")
        return f"{str(r['title'])[:44]} ({str(r['primary_author'])[:22]})" + (f" [{f}]" if f else "")

    lines = []
    for qi, q in enumerate(queries):
        runs = {
            "bge": semantic_hits(b, ratings, skipped, bge_index, q_bge[qi:qi + 1], args.n),
            "qwen": semantic_hits(b, ratings, skipped, qwen_index, q_ret[qi:qi + 1], args.n),
            "qwen_mix": semantic_hits(b, ratings, skipped, qwen_index, q_mix[qi:qi + 1], args.n),
        }
        sets = {k: {p for p, _ in v} for k, v in runs.items()}
        lines.append("")
        lines.append("=" * 100)
        lines.append(f"  {q}")
        lines.append("=" * 100)
        for name, hits in runs.items():
            lines.append(f"  [{name}]")
            for p, s in hits:
                others = [k for k in sets if k != name]
                mark = "*" if all(p in sets[k] for k in others) else (
                       "+" if not any(p in sets[k] for k in others) else " ")
                lines.append(f"    {mark} {s:.3f}  {label(p)}")
    lines.append("")
    lines.append("*  in all three lists    +  only in this list    [form] = fiction/non-fiction label")
    lines.append("Per query, which list would you actually read from? Note the queries where")
    lines.append("qwen or qwen_mix is clearly better, and whether that is worth a 4B model per request.")

    text = "\n".join(lines)
    print(text)
    out = REPO / "tests" / "book_query_compare.txt"
    out.write_text(text, encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
