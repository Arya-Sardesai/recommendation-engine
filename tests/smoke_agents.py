"""
smoke_agents.py -- check the local agents against the Space. No API calls, no
credit spent.

    python tests/smoke_agents.py                    # all three, Downloads profile
    python tests/smoke_agents.py --kinds book
    python tests/smoke_agents.py --profile C:\\path\\profile.json --no-embed

Per kind:
  1. files    the B_/M_/T_ files app.py serves, present and row-aligned
  2. call     the arguments the Space's tab passes (read through _rec_cached),
              as the agent will pass them
  3. parity   the agent's get_recommendations (no anchors) == recommend_*
              called exactly as the Space tab calls it, on your real profile
              books: with your saved pins, plus a pinned run on two liked books
              TV:    on season averages where you rated seasons
  4. films    (books) "From your films" == recommend_books_from_watching on
              the BGE-M3 book index, as the Books tab calls it
  5. tools    every tool runs once without raising
  6. read     (skip with --no-embed) free-text book queries, titles printed
              so you can judge them -- this one has no pass/fail. Prints which
              encoder ran: Qwen3-4B 8-bit when it loads, else BGE-M3 and why.
Plus a canned-reply test of the grounding check.

Exit code 1 if anything failed.
"""
import argparse
import importlib
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# One import path for everyone: the agents import `space_ranker`, so the test
# does too (it used to import src.space_ranker, a second copy of the module).
import space_ranker as sr  # noqa: E402
from agent_common import check_faithfulness, titles_from_result  # noqa: E402

MODULES = {"book": "agent", "movie": "agent_movies", "tv": "agent_tv"}

# (tool, args, needs_embedding). "@liked" is replaced by a title you rated 5.
CALLS = {
    "book": [
        ("search_user_ratings", {}, False),
        ("get_recommendations", {"n": 5}, False),
        ("get_recommendations", {"anchor_titles": "@liked", "n": 5}, False),
        ("get_recommendations", {"n": 5, "min_year": 2015}, False),
        ("get_recommendations", {"n": 10, "avoid_tags": ["romance"]}, False),
        ("get_books_from_films", {"n": 5}, False),
        ("search_catalog", {"query": "hobbit"}, False),
        ("search_by_tags", {"positive_tags": ["mystery", "dark"], "limit": 5}, False),
        ("search_by_tags", {"positive_tags": ["no-such-tag"]}, False),
        ("search_user_ratings", {"query": "dark crime"}, True),
        ("search_catalog_semantic", {"query": "a heist with dark humour", "limit": 5}, True),
        ("search_catalog_semantic", {"query": "crime in Mumbai", "form": "nonfiction",
                                     "limit": 6}, True),
    ],
    "movie": [
        ("search_user_ratings", {}, False),
        ("get_recommendations", {"n": 5}, False),
        ("get_recommendations", {"anchor_titles": "@liked", "n": 5}, False),
        ("get_recommendations", {"n": 5, "language": "Korean"}, False),
        ("get_recommendations", {"n": 10, "avoid_tags": ["horror"]}, False),
        ("search_catalog", {"query": "kiki"}, False),
        ("search_by_tags", {"positive_tags": ["heist", "dark"], "limit": 5}, False),
        ("search_by_people", {"person": "Christopher Nolan", "role": "director"}, False),
        ("search_by_studio", {"studio": "A24", "limit": 5}, False),
        ("search_catalog_semantic", {"query": "slow-burn revenge", "language": "Korean", "limit": 5}, True),
    ],
    "tv": [
        ("search_user_ratings", {}, False),
        ("get_recommendations", {"n": 5}, False),
        ("get_recommendations", {"anchor_names": "@liked", "n": 5}, False),
        ("get_recommendations", {"n": 10, "avoid_tags": ["animation"]}, False),
        ("search_catalog", {"query": "breaking"}, False),
        ("search_by_tags", {"positive_tags": ["miniseries", "heist"], "limit": 5}, False),
        ("search_catalog_semantic", {"query": "cozy comfort sitcom", "limit": 5}, True),
    ],
}

# Free-text book queries to read by eye: the BGE-M3 book index should return
# books that fit, not noise. Mixed on purpose: genre, mood, non-fiction, place.
READ_QUERIES = [
    "a heist with dark humour",
    "non-fiction about crime in Mumbai",
    "cozy fantasy with found family",
    "a slow literary novel about grief",
    "hard science fiction about first contact",
]


def space_call(kind, b, ratings, skipped, pins=None):
    """recommend_* exactly as the Space's tab writes it -- typed out here on
    purpose, so the test does not share the agent's call-site reader.
    Keep in step with app.py's _rec_cached("b_foryou" / "m_foryou" /
    "t_foryou", ...) calls; the 'call' line above shows what the reader saw."""
    ns = b["ns"]
    if kind == "book":
        return ns["recommend_books"](ratings, b["df"], b["emb"], b["index"], tags_df=b["tags"],
                                     n=20, skip_ids=skipped, forms=b["forms"],
                                     awards=b["awards"], pin=pins or [])
    if kind == "movie":
        return ns["recommend_movies"](ratings, b["df"], b["emb"], b["index"], tags_df=b["tags"],
                                      n=20, skip_ids=skipped, awards=b["awards"])
    return ns["recommend_tv"](ratings, b["df"], b["emb"], b["index"], tags_df=b["tags"],
                              n=20, skip_ids=skipped, awards=b["awards"])


def count(res):
    for k in ("recommendations", "results", "ratings"):
        if isinstance(res.get(k), list):
            return len(res[k])
    return 0


def compare(label, got, want, show=10):
    """Print PASS/FAIL for two title lists; return 1 on failure."""
    if got == want and want:
        print(f"  PASS {label}: agent list == Space list ({len(want)} titles)")
        bad = 0
    else:
        print(f"  FAIL {label}" + ("  (both empty)" if not got and not want else ""))
        for i in range(max(len(got), len(want))):
            a = got[i] if i < len(got) else "-"
            s = want[i] if i < len(want) else "-"
            print(f"     {i + 1:2d}. {'  ' if a == s else '!='} agent: {str(a):45.45s} space: {s}")
        bad = 1
    for i, t_ in enumerate(want[:show], 1):
        print(f"     {i:2d}. {t_}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(sr.DEFAULT_PROFILE))
    ap.add_argument("--kinds", nargs="+", default=["book", "movie", "tv"])
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()

    print(f"app.py:   {sr.APP_PY}")
    print(f"data:     {sr.PROCESSED_DIR}")
    prof = Path(args.profile)
    raw = prof.read_text(encoding="utf-8") if prof.exists() else None
    print(f"profile:  {prof}" + ("" if raw else "   <- NOT FOUND, parity and tools skipped"))
    extras = sr.read_profile_extras(raw) if raw else {}
    fails = 0
    shared_state = {}          # one BGE-M3 load for all three kinds (the Qwen book encoder stays per kind)

    for kind in args.kinds:
        print(f"\n=== {kind} " + "=" * 50)
        t = time.time()
        try:
            b = sr.load(kind)
        except Exception as e:
            print(f"  FAIL load: {type(e).__name__}: {e}")
            fails += 1
            continue
        print(f"  files    {b['files']}")
        print(f"  rows     {b['rows']}  aligned  ({time.time() - t:.1f}s)")
        print(f"  servable {int(b['servable'].sum()):,} of {len(b['df']):,}")
        tagged = len(b["tags"]) if b["tags"] is not None else 0
        print(f"  tags     {tagged:,} tagged")
        aw = b.get("awards") or {}
        print(f"  awards   {len(aw):,} titles with an award "
              f"({sum(1 for a in aw.values() if a.get('major')):,} major)")
        print(f"  call     line {b['call_line']}: ratings={b['call_ratings_expr']}  "
              f"literal={b['call_literal']}  keywords={sorted(b['call_keywords'])}")
        if b["call_problems"]:
            print(f"  FAIL call: {b['call_problems']}")
            fails += 1
        if not b["call_keywords"] >= {"tags_df", "skip_ids", "awards"}:
            print("  FAIL call: the tab passes no tags/skips/awards? the reader probably "
                  "missed the call site")
            fails += 1
        if kind == "book":
            print(f"  forms    {len(b['forms']):,} form labels")
            if b["files"].get("XM_FAISS"):
                try:
                    xi = sr.text_index(b)
                    print(f"  text idx {b['text_index_file']}  {int(xi.ntotal):,} x {int(xi.d)}d  "
                          f"aligned (ranker index {b['files'].get('FAISS')} is "
                          f"{int(b['index'].d)}d)")
                except Exception as e:
                    print(f"  FAIL text index: {type(e).__name__}: {e}")
                    fails += 1

        if raw is None:
            continue
        ratings, skipped = sr.read_profile(raw, kind)
        n_in = len(ratings)
        ratings, note = sr.normalize_ratings(b, ratings)
        if kind == "tv":
            ratings = sr.effective_tv_ratings(ratings, extras.get("tv_progress"))
            n_avg = sum(1 for r in ratings if "overall_rating" in r)
            note = (note + "; " if note else "") + f"{n_avg} on season averages"
        print(f"  profile  {n_in} in -> {len(ratings)} usable, {len(skipped)} skipped"
              + (f"  ({note})" if note else ""))
        liked = [r for r in ratings if r["rating"] >= 5] or [r for r in ratings if r["rating"] >= 4]
        if not liked:
            print("  no ratings of 4+ in this profile; skipping parity and tools")
            continue

        mod = importlib.import_module(MODULES[kind])
        pins = extras.get("book_pins", []) if kind == "book" else []
        state = dict(shared_state, bundle=b, ratings=ratings, skipped=skipped,
                     pins=pins, film_ratings=extras.get("movie_ratings", []))

        # --- parity ---------------------------------------------------------
        key = b["spec"]["title_col"]
        saved = sr.valid_pins(b, ratings, pins)
        if kind == "book":
            print(f"  pins     {len(pins)} saved, {len(saved)} valid: "
                  f"{[r['matched_title'] for p in saved for r in ratings if str(r['book_id']) == p]}")
        space, _ = space_call(kind, b, ratings, skipped, pins=saved)
        want = [str(x) for x in space[key]] if len(space) else []
        got = [r.get("title") or r.get("name")
               for r in mod.TOOL_IMPLS["get_recommendations"](state, n=20)["recommendations"]]
        fails += compare("parity" + (" (saved pins)" if saved else ""), got, want)

        if kind == "book":
            # A pinned run on two liked books other than the saved pins.
            pick = [r for r in sorted(ratings, key=lambda r: -r["rating"])
                    if r["rating"] >= 4 and str(r["book_id"]) not in saved][:2]
            ids = [str(r["book_id"]) for r in pick]
            titles = [r["matched_title"] for r in pick]
            space, _ = space_call(kind, b, ratings, skipped, pins=ids)
            want = [str(x) for x in space[key]] if len(space) else []
            res = mod.TOOL_IMPLS["get_recommendations"](state, anchor_titles=titles, n=20)
            got = [r["title"] for r in res["recommendations"]]
            fails += compare(f"pinned run on {titles}", got, want, show=6)
            nf = sum(1 for r in res["recommendations"] if r.get("focused"))
            print(f"           {nf} of {len(got)} marked focused")

            # --- From your films --------------------------------------------
            films = extras.get("movie_ratings") or []
            if not films:
                print("  skip     From your films (no film ratings in the profile)")
            else:
                try:
                    mb = sr.load("movie")
                    fr, _ = sr.normalize_ratings(mb, films)
                    xi = sr.text_index(b)
                    ns = b["ns"]
                    direct = ns["recommend_books_from_watching"](
                        fr, mb["df"], mb["emb"], b["df"], ns["IndexVectors"](xi), xi,
                        kind="movie", skip_ids=skipped)
                    want = [str(x) for x in direct["title"]] if len(direct) else []
                    res = mod.TOOL_IMPLS["get_books_from_films"](state, n=20)
                    got = [r["title"] for r in res["recommendations"]]
                    fails += compare("From your films", got, want, show=0)
                    for r in res["recommendations"][:12]:
                        print(f"     {r['title'][:45]:45s}  <- {r.get('because_of')}")
                except Exception:
                    fails += 1
                    print("  FAIL     From your films")
                    traceback.print_exc()

        # --- every tool -----------------------------------------------------
        for name, targs, needs_embed in CALLS[kind]:
            if needs_embed and args.no_embed:
                print(f"  skip     {name} (--no-embed)")
                continue
            targs = {k: ([liked[0]["matched_title"]] if v == "@liked" else v) for k, v in targs.items()}
            t = time.time()
            try:
                res = sr.clean(mod.TOOL_IMPLS[name](state, **targs))
            except Exception:
                fails += 1
                print(f"  FAIL     {name}({targs})")
                traceback.print_exc()
                continue
            if res.get("error"):
                fails += 1
                print(f"  FAIL     {name}({targs}) -> {res['error']}")
                continue
            extra = ""
            if targs.get("avoid_tags"):
                bad = [r.get("title") or r.get("name") for r in res.get("recommendations", [])
                       if any(sr._tagkey(g) in {sr._tagkey(a) for a in targs["avoid_tags"]}
                              for g in r.get("genres", []))]
                if bad:
                    fails += 1
                    print(f"  FAIL     avoid_tags let through: {bad}")
                extra = f"  removed={res.get('removed_by_avoid_tags', 0)}"
            if targs.get("form") == "nonfiction":
                bk = state["bundle"]
                bad =[r["title"] for r in res.get("results", [])
                       if r.get("form") in mod._form_groups(bk)["fiction"]]
                if bad:
                    fails += 1
                    print(f"  FAIL     form='nonfiction' let fiction through: {bad}")
                extra = f"  forms={[r.get('form') or '(genres)' for r in res.get('results', [])]}"
            if res.get("invalid_tags"):
                extra = f"  invalid={res['invalid_tags']} suggestions={res.get('suggestions')}"
            sample = list(titles_from_result({k: v for k, v in res.items() if k != "ratings"}))[:3]
            print(f"  ok       {name}({targs}) -> {count(res)}  {sample}{extra}  ({time.time() - t:.1f}s)")

        # --- free-text book queries, to read --------------------------------
        if kind == "book" and not args.no_embed:
            enc = mod.TOOL_IMPLS["search_catalog_semantic"](state, query="x", limit=1)["encoder"]
            note = state.get("_book_encoder", {}).get("note")
            print(f"  read     free-text queries, encoder: {enc}" + (f"  ({note})" if note else ""))
            for q in READ_QUERIES:
                try:
                    res = mod.TOOL_IMPLS["search_catalog_semantic"](state, query=q, limit=6)
                    picks = "; ".join(f"{r['title']} ({r['author']})" for r in res["results"])
                    print(f"     {q!r}\n        {picks}")
                except Exception:
                    fails += 1
                    print(f"  FAIL     search_catalog_semantic({q!r})")
                    traceback.print_exc()
        for k in ("query_embedder",):
            if k in state:
                shared_state[k] = state[k]

    # --- grounding check, canned replies -----------------------------------
    print("\n=== grounding check " + "=" * 41)
    corpus = frozenset({"piranesi", "thehobbit", "dune"})
    cases = [
        ("1. **Piranesi** (Susanna Clarke, 2020) - because you liked X", {"Piranesi"}, 0),
        ("1. **Dune** (Frank Herbert, 1965)", {"Piranesi"}, 1),
        ("- **Made Up Book** by Nobody", set(), 1),
        ("- **Pacing:** fast, and **Mood:** dark", set(), 0),
        ("You asked about Dune (1965), so here goes.", set(), 0),
        ("Try **The Silent Patient** (2019).", {"The English Patient"}, 1),
    ]
    for reply, seen, want_n in cases:
        user = "something like dune" if "asked about Dune" in reply else ""
        got = check_faithfulness(reply, seen, corpus, user)
        ok = len(got) == want_n
        fails += 0 if ok else 1
        print(f"  {'ok  ' if ok else 'FAIL'} {reply[:55]:55s} -> {[g['title'] for g in got]}")

    print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILURE(S)'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
