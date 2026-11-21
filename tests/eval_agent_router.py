"""
eval_agent_router.py -- how well does a router sort requests into types, and
does the code pull out the right details?

    python tests\\eval_agent_router.py                      # rules router, text only (instant)
    python tests\\eval_agent_router.py --catalogue          # + titles/authors against the book catalogue
    python tests\\eval_agent_router.py --catalogue --films  # + film titles for cross_tab (loads films too)
    python tests\\eval_agent_router.py --router hybrid --catalogue   # rules + catalogue (what the agent uses)
    python tests\\eval_agent_router.py --router laya                 # Laya, English checkpoint (local, free)
    python tests\\eval_agent_router.py --router laya-multi           # Laya, multilingual checkpoint
    python tests\\eval_agent_router.py --router haiku                # Claude Haiku (about 1 cent for 57)

Reads tests\\agent_requests.jsonl (one request per line: text, expected type,
optional titles / authors / film_titles / constraints). No ranker calls and no
API calls, so it costs nothing.

Reports
  1. accuracy overall and per type, how often the router said "unsure", and
     time per request
  2. the confusion table (rows = expected, columns = routed)
  3. every miss, with the router's reason
  4. constraints: parse_constraints vs expected, exact match
  5. (--catalogue) titles and authors found in the request vs expected

ROUTERS: "rules" (text only: the baseline for Part 3) and "hybrid" (rules,
then the book and film catalogues for compare / cross_tab; loads both).
Part 3: "laya", "laya-multi" and "haiku" (src\\routers_ml.py), text only like
"rules". They give a confidence, so section 1b sweeps the "unsure" threshold.
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import agent_router as ar  # noqa: E402

ROUTERS = {"rules": ar.route_rules, "hybrid": None,   # hybrid needs the catalogues: built in main()
           "laya": None, "laya-multi": None, "haiku": None}   # model routers: built in main()
REQUESTS = REPO / "tests" / "agent_requests.jsonl"


def load_requests(path):
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"{path} line {i}: {e}")
    return rows


def found(expected, got_names):
    """An expected title counts as found when a matched catalogue name has the
    same normalised form, or one starts with the other (subtitles, series).
    "A|B" in the test file accepts either."""
    from title_match import norm, short_forms
    for alt in str(expected).split("|"):        # "A|B": either title counts (UK/US editions)
        e = norm(alt)
        for g in got_names:
            forms = short_forms(g) | {norm(g)}
            if e in forms or any(f.startswith(e) or e.startswith(f) for f in forms if len(f) >= 4):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default="rules", choices=sorted(ROUTERS))
    ap.add_argument("--requests", default=str(REQUESTS))
    ap.add_argument("--catalogue", action="store_true", help="check titles/authors against the book catalogue")
    ap.add_argument("--films", action="store_true", help="also check film titles in cross_tab requests")
    ap.add_argument("--profile", help="profile JSON (rated books win ties); default: Downloads profile")
    args = ap.parse_args()

    reqs = load_requests(args.requests)
    types = list(ar.TYPES) + ["unsure"]
    b = mb = None
    ratings = []
    if args.catalogue or args.router == "hybrid":
        import space_ranker as sr
        t = time.time()
        b = sr.load("book")
        prof = Path(args.profile) if args.profile else sr.DEFAULT_PROFILE
        if prof.exists():
            ratings, _ = sr.read_profile(prof.read_text(encoding="utf-8"), "book")
            ratings, _ = sr.normalize_ratings(b, ratings)
        ar.matchers(b)
        if args.films or args.router == "hybrid":
            mb = sr.load("movie")
            ar.matchers(mb)
        print(f"catalogues loaded in {time.time() - t:.0f}s")
    if args.router == "hybrid":
        def route(text):
            return ar.route_hybrid(text, b, mb, ratings)
    elif args.router.startswith("laya"):
        import routers_ml
        t = time.time()
        route = routers_ml.laya_router(model="multilingual" if args.router == "laya-multi" else "english")
        route(reqs[0]["text"])                              # load the checkpoint outside the timing
        print(f"laya loaded in {time.time() - t:.0f}s")
    elif args.router == "haiku":
        import routers_ml
        usage = {}
        route = routers_ml.haiku_router(usage=usage)
    else:
        route = ROUTERS[args.router]

    # --- 1-3. routing ------------------------------------------------------
    results, t0 = [], time.time()
    for r in reqs:
        results.append((r, route(r["text"])))
    per_req_ms = (time.time() - t0) / max(len(reqs), 1) * 1000

    right = sum(1 for r, g in results if g["type"] == r["type"])
    unsure = sum(1 for _, g in results if g["type"] == "unsure")
    print(f"router: {args.router}   requests: {len(reqs)}   {per_req_ms:.2f} ms per request")
    print(f"\n1. ACCURACY  {right}/{len(reqs)} = {right / len(reqs):.0%}   "
          f"unsure: {unsure} ({unsure / len(reqs):.0%})")
    by = defaultdict(lambda: [0, 0])
    for r, g in results:
        by[r["type"]][1] += 1
        by[r["type"]][0] += g["type"] == r["type"]
    for t in ar.TYPES:
        if t in by:
            ok, n = by[t]
            print(f"   {t:12s} {ok:>2}/{n:<2}  {'#' * ok}{'.' * (n - ok)}")
    if args.router == "haiku":
        import routers_ml
        cost = routers_ml.haiku_cost(usage)
        print(f"   cost: {usage.get('in', 0)} in + {usage.get('out', 0)} out tokens = ${cost:.4f} "
              f"(${cost / len(reqs) * 1000:.2f} per 1000 requests at "
              f"${routers_ml.HAIKU_PRICE_IN}/${routers_ml.HAIKU_PRICE_OUT} per M tokens)")

    # --- 1b. threshold sweep: below the threshold the router says "unsure" --
    # a router's own "unsure" is never an answer, whatever its confidence
    confs = [(-1.0 if g["type"] == "unsure" else g.get("confidence"), g["type"] == r["type"])
             for r, g in results]
    if all(c is not None for c, _ in confs):
        print("\n1b. UNSURE THRESHOLD (answer only when confidence >= t; else the agent asks)")
        print("    t      answered   right of answered   wrong (sent down the wrong path)")
        for th in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            ans = [ok for c, ok in confs if c >= th]
            n_ok = sum(ans)
            print(f"    {th:.1f}   {len(ans):>3}/{len(confs):<3}   "
                  f"{n_ok:>3}/{len(ans):<3} = {n_ok / max(len(ans), 1):4.0%}      {len(ans) - n_ok}")
        right_c = [c for c, ok in confs if ok and c >= 0]
        wrong_c = [c for c, ok in confs if not ok and c >= 0]
        if right_c and wrong_c:
            print(f"    mean confidence: right {sum(right_c) / len(right_c):.2f}, "
                  f"wrong {sum(wrong_c) / len(wrong_c):.2f}")

    conf = Counter((r["type"], g["type"]) for r, g in results)
    cols = [t for t in types if any(conf[(e, t)] for e in types)]
    short = {"more_like": "more", "unsupported": "unsup", "cross_tab": "cross", "filtered": "filt",
             "explain": "expl", "compare": "comp", "unsure": "?"}
    print("\n2. CONFUSION (rows = expected, columns = routed)")
    print("   " + " " * 12 + "".join(f"{short.get(c, c):>7s}" for c in cols))
    for e in ar.TYPES:
        if e in by:
            print(f"   {e:12s}" + "".join(f"{(conf[(e, c)] or '.'):>7}" for c in cols))

    print("\n3. MISSES")
    misses = [(r, g) for r, g in results if g["type"] != r["type"]]
    for r, g in misses:
        why = ", ".join(map(str, g.get("why") or []))[:60]
        c = g.get("confidence")
        cs = "" if c is None else f" {c:.2f}"
        print(f"   #{r['id']:<3} {r['text'][:52]:52s} want {r['type']:11s} got {g['type']:11s}{cs} [{why}]")
    if not misses:
        print("   none")

    # --- 4. constraints ----------------------------------------------------
    print("\n4. CONSTRAINTS (parse_constraints, exact match; requests with none expected must parse none)")
    c_ok, c_bad = 0, []
    for r in reqs:
        want, got = r.get("constraints") or {}, ar.parse_constraints(r["text"])
        if want == got:
            c_ok += 1
        else:
            c_bad.append((r, want, got))
    print(f"   {c_ok}/{len(reqs)} exact")
    for r, want, got in c_bad:
        print(f"   #{r['id']:<3} {r['text'][:46]:46s} want {want}  got {got}")

    # --- 5. titles / authors -----------------------------------------------
    if not args.catalogue:
        print("\n5. TITLES: skipped (add --catalogue)")
        return
    print(f"\n5. TITLES AND AUTHORS, for the types that use them ({', '.join(ar.TITLE_TYPES)}; "
          f"film titles for cross_tab)\n   (book catalogue, {len(ratings)} rated books win ties; "
          f"matcher: {__import__('title_match').ENGINE})")
    n_want = n_hit = n_extra = 0
    slow = 0.0
    for r in reqs:
        uses_titles = r["type"] in ar.TITLE_TYPES
        if not uses_titles and not r.get("film_titles"):
            continue                    # the fixed path for this type never extracts titles
        t = time.time()
        ex = ar.extract(b, r["text"], ratings) if uses_titles else {"titles": [], "people": []}
        slow = max(slow, time.time() - t)
        got_t = [m["name"] for m in ex["titles"]]
        got_p = [m["name"] for m in ex["people"]]
        want_t, want_p = r.get("titles") or [], r.get("authors") or []
        film_line = ""
        if r.get("film_titles") and mb is not None:
            fx = ar.extract(mb, r["text"])
            got_f = [m["name"] for m in fx["titles"]]
            hit_f = [w for w in r["film_titles"] if found(w, got_f)]
            n_want += len(r["film_titles"])
            n_hit += len(hit_f)
            film_line = f"   films {got_f}" + ("" if len(hit_f) == len(r["film_titles"]) else "  <- MISSED")
        hit_t = [w for w in want_t if found(w, got_t)]
        hit_p = [w for w in want_p if found(w, got_p)]
        extra = [g for g in got_t if not any(found(w, [g]) for w in want_t)]
        n_want += len(want_t) + len(want_p)
        n_hit += len(hit_t) + len(hit_p)
        n_extra += len(extra)
        if not (want_t or want_p or got_t or got_p or film_line):
            continue
        film_ok = "MISSED" not in film_line
        mark = ("ok " if len(hit_t) + len(hit_p) == len(want_t) + len(want_p) and not extra and film_ok
                else "!! ")
        print(f"   {mark}#{r['id']:<3} {r['text'][:44]:44s} -> titles {got_t}"
              + (f"  people {got_p}" if got_p else "") + (f"  EXTRA {extra}" if extra else "") + film_line)
    print(f"\n   found {n_hit}/{n_want} expected names; {n_extra} unexpected title(s); "
          f"slowest request {slow * 1000:.0f} ms")


if __name__ == "__main__":
    main()
