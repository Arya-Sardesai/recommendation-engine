"""
routers_ml.py -- model routers for Part 3, same output as agent_router.route_rules:
    route(text) -> {"type": one of agent_router.TYPES or "unsure",
                    "confidence": 0..1, "why": [...], "scores": {type: p}}

  laya   open-source classifier (Laya 0.5, Apache 2.0). Runs locally,
         costs nothing per request. A "choice" question with one description
         per type; Laya returns the pick, a confidence and per-type probabilities.
  haiku  Claude Haiku forced to pick from the same list through a tool call
         (so the answer is always a valid type). Costs credit; needs
         $env:ANTHROPIC_API_KEY.

Both get the SAME type descriptions (TYPE_TEXT), written from the
agent_router docstring, so the comparison is about the model, not the prompt.
Neither sees the catalogues: compare them with route_rules (text only), and
use route_hybrid (rules + catalogues) as the reference for what the agent runs.

Below `threshold` confidence a router answers "unsure" (the agent then asks a
question). eval_agent_router.py sweeps the threshold, so leave it at 0 there.
"""
import time

from agent_router import TYPES

# One line per type: what it is, then short examples. Kept short: Laya's
# English checkpoint reads 512 tokens for the request and the question together.
TYPE_TEXT = {
    "open": "wants a recommendation with no particular steer, e.g. 'what should I read next', 'surprise me'",
    "more_like": "names a book, series or author and wants similar books, e.g. 'more like The Ax', "
                 "'anything else by Agatha Christie'",
    "mood": "describes a feel, genre or subject, e.g. 'cozy fantasy', 'a memoir by a comedian', "
            "'something tense'",
    "filtered": "only limits on their usual list: years, length, fiction or non-fiction, 'no romance', "
                "e.g. 'only books from the 90s'",
    "explain": "asks why a book was recommended or how it connects to their books",
    "compare": "asks which of two or more named books to read, e.g. 'X or Y?'",
    "cross_tab": "wants books based on films or TV shows they watched or name, e.g. "
                 "'books for someone who loved Zindagi Na Milegi Dobara'",
    "unsupported": "not a book recommendation: facts, actions, other media, chit-chat, "
                   "e.g. 'buy this book', 'what's the weather'",
}
assert set(TYPE_TEXT) == set(TYPES), "TYPE_TEXT must cover agent_router.TYPES exactly"

INSTRUCTIONS = ("A user typed this into a book recommendation app. "
                "Which kind of request is it?")


def _result(typ, conf, why, scores, threshold):
    if conf is not None and conf < threshold:
        why = list(why) + [f"confidence {conf:.2f} < {threshold}"]
        typ = "unsure"
    return {"type": typ, "confidence": conf, "why": why, "scores": scores or {}}


# --- Laya ------------------------------------------------------------------
_LAYA = {}


def laya_router(model="english", device=None, threshold=0.0):
    """route(text) using Laya. model: "english" (ModernBERT-large, 421M) or
    "multilingual" (mmBERT-base, 322M; Hindi titles, Hinglish). The checkpoint
    downloads on first use (about 0.8 GB each)."""
    if "router" not in _LAYA:
        from laya import Router
        # vega=False: Laya 0.5 can hand long inputs to a separate 4B reader
        # ("vega" lane, on by default when vegaml is installed). Requests here
        # are one line, so keep it off and never load it.
        kw = {"default": "english", "max_loaded": 1, "vega": False}
        if device:
            kw["device"] = device
        _LAYA["router"] = Router(**kw)
    router = _LAYA["router"]
    question = {"type": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": TYPE_TEXT}}

    def route(text):
        res = router.predict({"request": text}, question, model=model)
        a = res["answers"]["type"]
        typ = a.get("choice")
        conf = a.get("confidence")
        probs = a.get("probabilities") or {}
        if typ not in TYPE_TEXT:               # defensive: unexpected label
            return _result("unsure", 0.0, [f"laya returned {typ!r}"], probs, threshold)
        return _result(typ, None if conf is None else float(conf),
                       [f"laya ({res.get('routing', {}).get('model', model)})"], probs, threshold)
    return route


# --- Claude Haiku ----------------------------------------------------------
# Haiku 4.5 list price as far as known (Nov 2026): $1 per million input
# tokens, $5 per million output. Check the current price page before quoting.
HAIKU_PRICE_IN, HAIKU_PRICE_OUT = 1.0, 5.0


def haiku_router(threshold=0.0, usage=None):
    """route(text) using Claude Haiku with a forced tool call. `usage` (a dict)
    collects input/output tokens for the cost line."""
    import anthropic
    from agent_common import MODEL
    client = anthropic.Anthropic()
    usage = usage if usage is not None else {}
    lines = "\n".join(f"- {t}: {d}" for t, d in TYPE_TEXT.items())
    system = (f"{INSTRUCTIONS}\nTypes:\n{lines}\n"
              "Pick exactly one type with the tool. confidence = your probability (0-1) "
              "that the type is right.")
    tool = {"name": "route", "description": "Record the request type.",
            "input_schema": {"type": "object", "required": ["type", "confidence"],
                             "properties": {"type": {"type": "string", "enum": list(TYPE_TEXT)},
                                            "confidence": {"type": "number"}}}}

    def route(text):
        for attempt in range(3):
            try:
                r = client.messages.create(model=MODEL, max_tokens=60, system=system,
                                           tools=[tool], tool_choice={"type": "tool", "name": "route"},
                                           messages=[{"role": "user", "content": text}])
                break
            except anthropic.RateLimitError:
                time.sleep(5 * (attempt + 1))
        else:
            return _result("unsure", 0.0, ["haiku: rate limited"], {}, threshold)
        usage["in"] = usage.get("in", 0) + r.usage.input_tokens
        usage["out"] = usage.get("out", 0) + r.usage.output_tokens
        call = next((b for b in r.content if b.type == "tool_use"), None)
        if call is None or call.input.get("type") not in TYPE_TEXT:
            return _result("unsure", 0.0, ["haiku: no valid type"], {}, threshold)
        conf = call.input.get("confidence")
        conf = None if conf is None else max(0.0, min(1.0, float(conf)))
        return _result(call.input["type"], conf, ["haiku"], {}, threshold)
    return route


def haiku_cost(usage):
    return (usage.get("in", 0) * HAIKU_PRICE_IN + usage.get("out", 0) * HAIKU_PRICE_OUT) / 1e6
