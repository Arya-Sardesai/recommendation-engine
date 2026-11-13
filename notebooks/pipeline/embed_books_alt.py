"""
embed_books_alt.py -- re-embed the WHOLE books catalogue with a different model,
for a side-by-side test against the live BGE-M3 vectors.

Nothing live is touched: output goes to data/processed/alt/ under its own name
and app.py never reads that folder.

WHAT STAYS THE SAME
The embed text. It is built by embed_books.build_embed_text (imported, not
copied): blurb + capped genres + capped moods, no title. Same text, same
512-token cut as BGE-M3, so the only thing that differs is the model.

WHAT CAN VARY (each combination is one "variant" = one pair of files)
  --model        Qwen/Qwen3-Embedding-0.6B (default) or Qwen/Qwen3-Embedding-4B
  --dim          keep the first N numbers of each vector, then re-normalise.
                 Qwen3 is trained so a prefix is still a good vector.
                 0.6B gives up to 1,024; 4B up to 2,560.
  --instruction  none : embed the text as a plain document
                 tone : prefix every book with an instruction asking the model
                        to represent tone, mood and style rather than subject.
                        This is the test of "match the feel, not the topic".
  --quant        none (fp16) | 8bit | 4bit. The 4B model is ~8 GB in fp16 and
                 does not fit an 8 GB card: use 8bit (needs bitsandbytes).

BUILT FOR AN OVERNIGHT RUN
  * encodes in shards of 5,000 books, each saved as it finishes
  * re-running the same command RESUMES: finished shards are skipped
  * an out-of-memory error says which flag to lower and keeps finished shards
  * at the end: no NaNs, norms ~1, rows == catalogue rows, self-match probes

USAGE (repo root; Docker because torch is blocked on the Windows host)
  $D = 'docker run --rm --gpus all -v "${PWD}:/work" -v "$env:USERPROFILE\\.cache\\huggingface:/root/.cache/huggingface" rec-engine-pipeline'

  # 1. two-minute smoke test: 200 books, proves the model loads and fits
  ... bash -c "pip install -q bitsandbytes accelerate && python notebooks/pipeline/embed_books_alt.py --limit 200"

  # 2. the real runs (each resumes if interrupted)
  ... python notebooks/pipeline/embed_books_alt.py
  ... python notebooks/pipeline/embed_books_alt.py --instruction tone
  ... bash -c "pip install -q bitsandbytes accelerate && python notebooks/pipeline/embed_books_alt.py --model Qwen/Qwen3-Embedding-4B --quant 8bit --batch 4"
  ... (same, plus --instruction tone)

Then: python tests\\eval_embeddings.py --gb-dir data\\raw\\books\\goodbooks-10k
"""
import argparse
import logging
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROCESSED = Path("data/processed")
ALT = PROCESSED / "alt"
DEFAULT_CORPUS = PROCESSED / "books_v2_hc4.parquet"
SHARD = 5_000

# --kind (Nov 10): the same script now re-embeds films and TV. Each kind imports
# ITS OWN live recipe for the embed text, so only the model differs from the
# BGE-M3 vectors it is compared against. Book file names are unchanged.
KINDS = {
    "book":  {"module": "embed_books",  "corpus": DEFAULT_CORPUS, "title": "title",
              "noun": "book", "verb": "read"},
    "movie": {"module": "embed_movies", "corpus": PROCESSED / "movies_v3_meta.parquet",
              "title": "title", "noun": "film", "verb": "watch"},
    "tv":    {"module": "embed_tv",     "corpus": PROCESSED / "tv_v3_meta.parquet",
              "title": "name", "noun": "TV series", "verb": "watch"},
}

# Applied to EVERY book (both sides of every comparison), so similarity stays
# symmetric. Qwen3's documented format is "Instruct: <task>\nQuery:<text>".
TONE_TASK = ("Represent this book by its tone, mood, narrative voice and prose style, "
             "not its subject matter, to find books that feel similar to read")
# Films and TV have no prose; the equivalent of "voice" is how the story is told.
SCREEN_TONE_TASK = ("Represent this {noun} by its tone, mood, storytelling style and atmosphere, "
                    "not its subject matter, to find {noun}s that feel similar to watch")


def tone_task(kind):
    if kind == "book":
        return TONE_TASK              # unchanged: the book vectors on disk used this
    noun = KINDS[kind]["noun"]
    return SCREEN_TONE_TASK.replace("{noun}s", "films" if kind == "movie" else "series") \
                           .replace("{noun}", noun)


def variant_name(model, dim, instruction, quant):
    tag = re.sub(r"[^a-z0-9]+", "", model.split("/")[-1].lower().replace("embedding", ""))
    q = "" if quant == "none" else f"_{quant}"
    return f"{tag}_d{dim}_{instruction}{q}"


def load_model(name, quant, max_seq):
    import torch
    from sentence_transformers import SentenceTransformer
    if not torch.cuda.is_available():
        print("WARNING: no GPU visible -- this will be very slow. Is --gpus all set?")
    mk = {}
    if quant == "none":
        if torch.cuda.is_available():
            mk["torch_dtype"] = torch.float16
        model = SentenceTransformer(name, model_kwargs=mk,
                                    tokenizer_kwargs={"padding_side": "left"},
                                    device="cuda" if torch.cuda.is_available() else "cpu")
    else:
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except ImportError:
            sys.exit("--quant needs bitsandbytes: run inside the container with\n"
                     '  bash -c "pip install -q bitsandbytes accelerate && python ..."')
        cfg = (BitsAndBytesConfig(load_in_8bit=True) if quant == "8bit" else
               BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.float16))
        mk.update(quantization_config=cfg, device_map={"": 0})
        model = SentenceTransformer(name, model_kwargs=mk,
                                    tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = max_seq
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KINDS), default="book")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--instruction", choices=["none", "tone"], default="none")
    ap.add_argument("--quant", choices=["none", "8bit", "4bit"], default="none")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=512,
                    help="token cut per book; 512 matches the BGE-M3 run")
    ap.add_argument("--corpus", help="override the corpus parquet (default: the live one for --kind)")
    ap.add_argument("--limit", type=int, help="smoke test: only the first N books")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = KINDS[args.kind]
    args.corpus = args.corpus or str(cfg["corpus"])
    if not Path(args.corpus).exists():
        sys.exit(f"{args.corpus} not found -- run from the repo root (or pass --corpus)")
    EB = __import__(cfg["module"])    # the LIVE recipe for this kind's embed text
    df = pd.read_parquet(args.corpus)
    if args.limit:
        df = df.iloc[:args.limit]
    texts = EB.build_embed_text(df.reset_index(drop=True))
    assert len(texts) == len(df)
    # A row with no embed text still needs a vector: rows == vectors is the
    # alignment law, so it cannot be skipped. Use its title (the only text it
    # has) and say so. One film in 121,527 had no overview, keywords or genres.
    texts = list(texts)
    blank = [i for i, t in enumerate(texts) if not t or not str(t).strip()]
    if blank:
        tcol = df[cfg["title"]].tolist()
        if len(blank) > max(50, len(texts) // 200):
            sys.exit(f"{len(blank):,} rows have no embed text -- too many to paper over; "
                     "check the corpus")
        print(f"NOTE: {len(blank)} row(s) have no embed text; embedding the title instead:")
        for i in blank:
            texts[i] = str(tcol[i]).strip() or "untitled"
            print(f"    row {i:,}: {texts[i][:60]!r}")

    name = variant_name(args.model, args.dim, args.instruction, args.quant)
    if args.limit:
        name += f"_smoke{args.limit}"
    prompt = f"Instruct: {tone_task(args.kind)}\nQuery:" if args.instruction == "tone" else None
    # book shard folders keep their old (unprefixed) name so a half-done book run resumes
    tmp = ALT / "_shards" / (name if args.kind == "book" else f"{args.kind}_{name}")
    out_emb = ALT / f"{args.kind}_embeddings_{name}.npy"
    out_idx = ALT / f"{args.kind}_faiss_{name}.index"
    n_shards = (len(texts) + SHARD - 1) // SHARD
    done = [i for i in range(n_shards) if (tmp / f"{i:04d}.npy").exists()]
    print(f"variant  : {args.kind} / {name}")
    print(f"corpus   : {Path(args.corpus).name}  ({len(df):,} rows)")
    print(f"text     : mean {np.mean([len(t) for t in texts]):.0f} chars, cut at "
          f"{args.max_seq} tokens" + (", with the tone instruction" if prompt else ""))
    if prompt:
        print(f"           \"{tone_task(args.kind)}\"")
    print(f"chunks   : {n_shards} chunks of up to {SHARD:,} rows; {len(done)} already done")
    if out_emb.exists() and not args.limit:
        sys.exit(f"{out_emb} already exists -- delete it to redo this variant")
    if args.dry_run:
        print("\nDRY RUN -- model not loaded, nothing written.")
        return

    tmp.mkdir(parents=True, exist_ok=True)
    if len(done) < n_shards:
        import torch
        print(f"\nloading {args.model} ({'fp16' if args.quant == 'none' else args.quant}) ...")
        model = load_model(args.model, args.quant, args.max_seq)
        full = model.get_sentence_embedding_dimension()
        if args.dim > full:
            sys.exit(f"--dim {args.dim} is more than this model's {full}")
        t_start, done_now = time.time(), 0
        todo = n_shards - len(done)
        print(f"\n{todo} shard(s) to encode. A line with time left prints after each one.\n",
              flush=True)
        for i in range(n_shards):
            f = tmp / f"{i:04d}.npy"
            if f.exists():
                continue
            chunk = texts[i * SHARD:(i + 1) * SHARD]
            try:
                # bitsandbytes prints "MatMul8bitLt: inputs will be cast..." on
                # EVERY batch, which buried the progress bar. Silenced here, at
                # the call, because the libraries reset the filters on import.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    logging.disable(logging.WARNING)
                    try:
                        v = model.encode(chunk, batch_size=args.batch, prompt=prompt,
                                         show_progress_bar=True, convert_to_numpy=True,
                                         normalize_embeddings=False)
                    finally:
                        logging.disable(logging.NOTSET)
            except torch.cuda.OutOfMemoryError:
                sys.exit(f"\nOUT OF GPU MEMORY at --batch {args.batch}. Finished shards are "
                         f"kept. Re-run with --batch {max(1, args.batch // 2)}"
                         + ("" if args.quant != "none" else " (or --quant 8bit)") + ".")
            v = np.asarray(v, dtype="float32")[:, :args.dim]
            if not np.isfinite(v).all():
                sys.exit(f"shard {i} has NaN/inf values (fp16 overflow). Finished shards are "
                         "kept; re-run with --quant 8bit.")
            v /= np.linalg.norm(v, axis=1, keepdims=True)      # re-normalise AFTER the cut
            np.save(f, v)
            done_now += 1
            per = (time.time() - t_start) / done_now
            left = per * (todo - done_now)
            finished = len(done) + done_now
            print(f"  shard {i + 1}/{n_shards} saved  |  {finished}/{n_shards} done  |  "
                  f"{per / 60:.1f} min per shard  |  about {int(left // 3600)}h {int(left % 3600 // 60):02d}m left",
                  flush=True)

    vecs = np.vstack([np.load(tmp / f"{i:04d}.npy") for i in range(n_shards)])
    assert vecs.shape == (len(df), args.dim), f"shape {vecs.shape} vs {len(df)} rows"
    norms = np.linalg.norm(vecs, axis=1)
    print(f"\nnorms: min {norms.min():.4f} max {norms.max():.4f} (should be ~1.0)")
    assert np.isfinite(vecs).all() and abs(norms.min() - 1) < 1e-3 and abs(norms.max() - 1) < 1e-3

    import faiss
    index = faiss.IndexFlatIP(args.dim)
    index.add(vecs)
    ALT.mkdir(parents=True, exist_ok=True)
    np.save(out_emb, vecs)
    faiss.write_index(index, str(out_idx))
    print(f"wrote {out_emb}  {vecs.shape}")
    print(f"wrote {out_idx}  ntotal={index.ntotal:,}")

    probes = [0, len(df) // 2, len(df) - 1]
    D, I = index.search(vecs[probes], 6)
    titles = df[cfg["title"]].tolist()
    for p, hits, sims in zip(probes, I, D):
        # two editions with the same blurb are identical vectors; either one first is fine
        ok = hits[0] == p or sims[0] - float(vecs[p] @ vecs[p]) > -1e-4
        print(f"  {'OK ' if ok else 'BAD'} row {p:>6,} self-match  {str(titles[p])[:36]}")
        for h, s in list(zip(hits, sims))[1:4]:
            print(f"        {s:.3f}  {str(titles[h])[:50]}")
        assert ok, "a probed row did not retrieve itself -- index is misaligned"
    print(f"\nALIGNMENT: {len(df):,} rows == {vecs.shape[0]:,} vectors == {index.ntotal:,} index entries")
    if args.kind == "book":
        print("NEXT: python tests\\eval_embeddings.py --gb-dir data\\raw\\books\\goodbooks-10k")


if __name__ == "__main__":
    main()
