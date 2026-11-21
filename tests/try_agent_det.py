"""
try_agent_det.py -- run requests through the deterministic books agent and
print what it decided: type, the details it read, the picks, the reply.

    python tests\\try_agent_det.py                      # all of agent_requests.jsonl, templates (free)
    python tests\\try_agent_det.py --ids 9 20 40 47     # just these
    python tests\\try_agent_det.py --text "something like The Ax but funnier"
    python tests\\try_agent_det.py --ids 9 20 --llm     # real replies: 1-2 Haiku calls each (costs credit)

Writes tests\\agent_det_run.txt too. Read the picks: are they what you asked for?
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import agent_det  # noqa: E402
import space_ranker as sr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--text", nargs="*", help="your own requests instead of the file")
    ap.add_argument("--llm", action="store_true", help="write replies with Haiku (costs credit)")
    ap.add_argument("--profile", default=str(sr.DEFAULT_PROFILE))
    args = ap.parse_args()
    if not args.llm:
        os.environ["REC_AGENT_NO_LLM"] = "1"

    if args.text:
        reqs = [{"id": i + 1, "text": t} for i, t in enumerate(args.text)]
    else:
        reqs = [json.loads(l) for l in (REPO / "tests" / "agent_requests.jsonl").read_text(
            encoding="utf-8").splitlines() if l.strip()]
        if args.ids:
            reqs = [r for r in reqs if r["id"] in set(args.ids)]

    b = sr.load("book")
    raw = Path(args.profile).read_text(encoding="utf-8")
    ratings, skipped = sr.read_profile(raw, "book")
    ratings, _ = sr.normalize_ratings(b, ratings)
    extras = sr.read_profile_extras(raw)
    state = {"bundle": b, "ratings": ratings, "skipped": skipped,
             "pins": extras["book_pins"], "film_ratings": extras["movie_ratings"]}

    out, calls, wrong = [], 0, 0
    for r in reqs:
        t = time.time()
        reply, _ = agent_det.run_agent(r["text"], state, verbose=False)
        p = state["_last_plan"]
        calls += p["model_calls"]
        want = r.get("type")
        flag = "" if not want or want == p["type"] else f"   <- expected {want}"
        wrong += bool(flag)
        out += ["", "=" * 96, f"#{r['id']}  {r['text']}", "=" * 96,
                f"type {p['type']}{flag}   why {p['why']}",
                f"read: titles {p['titles']}  people {p['people']}  limits {p['constraints']}",
                f"picks: {[x.get('title') for x in p.get('picks') or []]}"]
        out += [f"note: {n}" for n in p.get("notes") or []]
        out += [f"model calls {p['model_calls']}   {time.time() - t:.1f}s", "-" * 40, reply]
        if state["_last_check"]["issues"]:
            out.append(f"!! grounding: {state['_last_check']['issues']}")
    out += ["", f"{len(reqs)} requests, {wrong} routed differently from the file, {calls} model calls"]
    text = "\n".join(out)
    print(text)
    (REPO / "tests" / "agent_det_run.txt").write_text(text, encoding="utf-8")
    print(f"\nwrote {REPO / 'tests' / 'agent_det_run.txt'}")


if __name__ == "__main__":
    main()
