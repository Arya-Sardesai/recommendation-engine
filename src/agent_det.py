"""
agent_det.py -- the deterministic books agent (Part 2).

    request -> route (code) -> details (code) -> fixed path (code) -> reply (one model call)

Plain code makes every decision: which kind of request it is (route_hybrid),
which titles, authors, years and exclusions it names (agent_router), and what
to fetch (the same space_ranker / agent.py functions the tool agent uses).
The model never picks a tool and never loops. It is called once, to write the
reply from the picks it is handed, and its reply is checked in code: a title
that is not among the picks, the user's books or the request sends it back
once; if it still invents, the reply is replaced by the plain template.

    explain, compare, unsupported, unsure   template only: 0 model calls
    open, filtered, more_like, mood, cross_tab   1 call (2 if the check fails)

Set REC_AGENT_NO_LLM=1 (or state["_no_llm"]) to use the templates for every
reply: free, and what tests/try_agent_det.py does by default.

The app supplies the same state as the tool agent: bundle, ratings, skipped,
pins, film_ratings. run_agent() has the tool agent's signature, so agent_ui
runs either one (src/app_agent_det.py).
"""
import json
import os
import re

import numpy as np

import agent as A
import agent_router as ar
import space_ranker as sr
from agent_common import MODEL, check_faithfulness, embed_book_query

N_PICKS = 6
MAX_MODEL_CALLS = 2


def _film_bundle():
    return sr.load("movie")


def _cons_kwargs(cons):
    return {"min_year": cons.get("min_year"), "max_year": cons.get("max_year"),
            "avoid_tags": cons.get("avoid"), "form": cons.get("form"),
            "audience": cons.get("audience")}


def _unit(v):
    v = np.asarray(v, dtype="float32").ravel()
    return v / (np.linalg.norm(v) or 1.0)


# ---------------------------------------------------------------------------
# Fixed paths: state, plan, extracted -> {"picks", "source", "template"/"ask", "notes"}
# ---------------------------------------------------------------------------
def _path_list(state, p, ex):
    """open and filtered: the website's own list, with the stated limits."""
    cons = p["constraints"]
    res = A.TOOL_IMPLS["get_recommendations"](state, n=N_PICKS, **_cons_kwargs(cons))
    src = "your usual list" + (" with your limits" if cons else "")
    tell = []
    if cons.get("avoid") and not res.get("removed_by_avoid_tags"):
        tell.append(f"None of your top picks were {' or '.join(cons['avoid'])} anyway, so the list is unchanged.")
    return {"picks": res["recommendations"], "source": src, "notes": _notes(res), "tell": tell}


def _path_more_like(state, p, ex):
    b, ratings = state["bundle"], state["ratings"]
    twist = ar.qualifier(p["request"])
    if ex["titles"] and twist:
        return _path_twist(state, p, ex, twist)
    if ex["titles"]:
        names = [m["name"] for m in ex["titles"]]
        # Each named book may give N_PICKS / len(names) picks per round (the
        # website's Focus gives 3), and only picks from the named books are
        # kept: "more like Piranesi" should not pad with the usual list.
        per = max(3, -(-N_PICKS // len(names)))
        res = A.TOOL_IMPLS["get_recommendations"](state, anchor_titles=names, n=20,
                                                  per_anchor=per, **_cons_kwargs(p["constraints"]))
        recs = res["recommendations"]
        focused = [r for r in recs if r.get("focused")]
        if not focused:
            # Every pick the ranker gave from these books was filtered out
            # ("Philosopher's Stone but for adults": all six were children's
            # books). Search right next to the books instead of falling back
            # to the usual list.
            return _path_near(state, p, ex, note="the ranker's picks from these books were all "
                                                 "filtered out; searched next to them directly")
        return {"picks": focused[:N_PICKS], "source": "books close to " + ", ".join(names),
                "notes": _notes(res)}
    if ex["people"]:
        return _path_author(state, p, ex["people"][0]["name"])
    return {"ask": "Which book should I start from? Name one you liked and I'll find more like it."}


def _path_near(state, p, ex, twist="", note=""):
    """Books nearest the named books' own vectors, with the request's limits
    (audience, form, years). With a twist, the vectors are averaged with the
    twist encoded as a query, so the search leans that way."""
    b, ratings, cons = state["bundle"], state["ratings"], p["constraints"]
    q, index, vecs, enc = embed_book_query(state, b, twist or p["request"])
    rows = [m["row"] for m in ex["titles"]]
    anchor = _unit(np.mean([np.asarray(vecs[r], dtype="float32") for r in rows], axis=0))
    v = (_unit(0.5 * anchor + 0.5 * _unit(q)) if twist else anchor)[None, :]
    hits = A.semantic_hits(b, ratings, state.get("skipped"), index, v, limit=N_PICKS + len(rows),
                           min_year=cons.get("min_year"), max_year=cons.get("max_year"),
                           form=cons.get("form"), audience=cons.get("audience"))
    names = [m["name"] for m in ex["titles"]]
    picks = [dict(A._row(b, pos), because_of=" & ".join(names), **({"twist": twist} if twist else {}))
             for pos, _ in hits if pos not in rows][:N_PICKS]
    src = f"books close to {' & '.join(names)}" + (f", leaning '{twist}'" if twist else "")
    notes = ([f"blended the named books with '{twist}' ({enc})"] if twist else []) + ([note] if note else [])
    return {"picks": picks, "source": src, "notes": notes}


def _path_twist(state, p, ex, twist):
    """'The Ax but funnier': the named books' vectors averaged with the twist
    encoded as a query, searched by meaning (see _path_near)."""
    return _path_near(state, p, ex, twist=twist)


def _path_author(state, p, author):
    """'more agatha christie': that author's own books, most-read first,
    leaving out what the user rated or dismissed."""
    b, ratings = state["bundle"], state["ratings"]
    df = b["df"]
    m = (df["primary_author"].astype(str).str.lower() == author.lower()).to_numpy() & b["servable"]
    skip = sr.excluded_positions(b, ratings, state.get("skipped"))
    order = np.argsort(-sr._num(df, "ratings_count").fillna(0).to_numpy(), kind="stable")
    cons, picks, works = p["constraints"], [], set()
    for pos in order:
        pos = int(pos)
        if not m[pos] or pos in skip:
            continue
        row = df.iloc[pos]
        w = row.get("work_id")
        if sr.has_value(w):
            if w in works:
                continue
            works.add(w)
        if not sr.year_ok(row.get("publication_year"), cons.get("min_year"), cons.get("max_year")):
            continue
        picks.append(dict(A._row(b, pos), because_of=f"by {author}"))
        if len(picks) >= N_PICKS:
            break
    if not picks:
        return {"template": f"I couldn't find any more books by {author} that you haven't rated "
                            f"and that clear the site's quality bar."}
    return {"picks": picks, "source": f"more books by {author}, most-read first", "notes": []}


def _path_mood(state, p, ex):
    """Free-text search on the request itself (Qwen when it loads), with the
    stated limits; tags only label why a book fits."""
    b, ratings, cons = state["bundle"], state["ratings"], p["constraints"]
    q, index, _, encoder = embed_book_query(state, b, p["request"])
    hits = A.semantic_hits(b, ratings, state.get("skipped"), index, q, limit=N_PICKS * 4,
                           min_year=cons.get("min_year"), max_year=cons.get("max_year"),
                           form=cons.get("form"), audience=cons.get("audience"))
    avoid = cons.get("avoid") or []
    avoid_cols = sr.resolve_tags(b, avoid)[0] if avoid and b["tags"] is not None else []
    tags = ar.mood_tags(b, p["request"])
    picks = []
    for pos, s in hits:
        if avoid and sr.avoid_reason(b, pos, avoid, avoid_cols):
            continue
        picks.append(dict(A._row(b, pos), relevance=round(s, 3), matched="your description"))
        if len(picks) >= N_PICKS:
            break
    notes = [f"searched by meaning ({encoder})"] + ([f"request tags: {', '.join(tags)}"] if tags else [])
    return {"picks": picks, "source": "books that match the description", "notes": notes}


_COMMON_IN_FILM_TITLES = 10        # a word in more film titles than this is an everyday word


def _named_films(mb, text):
    """Films the request names. An exact multi-word title counts, so does
    one written with capitals. An approximate match counts only when a word
    it shares exactly with the film's title is rare in film titles
    ("dil dhadakne fo" yes via 'dhadakne'; "someone who loves" was matching
    the film Someone to Love, and 'someone' is in many titles)."""
    from title_match import RARE_DF, _capitalised, norm
    matcher = ar.matchers(mb)[0]
    out = []
    for m in ar.extract(mb, text)["titles"]:
        words = norm(m["text"]).split()
        shared = [matcher.df.get(w, 0) for w in set(words) & set(norm(m["name"]).split())]
        if m["score"] >= 1.0 and len(words) >= 2:
            out.append(m)
        elif _capitalised(text, m["name"]):
            out.append(m)
        elif shared and (min(shared) <= RARE_DF
                         or (m["score"] >= 0.9 and min(shared) <= _COMMON_IN_FILM_TITLES)):
            out.append(m)
    return out


def _film_text(mb, row):
    """A film described in words for the book search: genres, keywords and
    the plot overview (not the title: title words pull in books that share them)."""
    r = mb["df"].iloc[int(row)]
    parts = []
    g = sr.split_genres(r.get("genres"))
    if g:
        parts.append("Genres: " + ", ".join(g[:4]))
    for col in ("keywords_tmdb", "keywords"):
        kw = sr.as_list(r.get(col)) if col in mb["df"].columns else []
        if kw:
            parts.append("Themes: " + ", ".join(str(k) for k in kw[:10]))
            break
    ov = sr.text(r.get("overview"))
    if ov:
        parts.append(ov)
    return ". ".join(parts)


def _path_cross_tab(state, p, ex):
    """Books from films.
      * a film the request names: the film's genres, keywords and overview
        sent through the same book search as a mood request (Qwen when it
        loads). The Books tab's strip compares film and book VECTORS
        (BGE-M3), which gave Gangs of Wasseypur -> The Sleepwalker's Guide
        to Dancing; its picks are kept in the notes for comparison.
      * no film named but a feel ("books for someone who loves heist
        films"): a mood search on the request
      * neither: the strip on all the user's film ratings (the website's
        "From your films")"""
    b, ratings, cons = state["bundle"], state["ratings"], p["constraints"]
    t = " " + p["request"].lower() + " "
    tell = []
    if re.search(r"\b(show|shows|series|tv|telly)\b", t) and not re.search(r"\b(film|films|movie|movies)\b", t):
        tell.append("I used your film ratings: TV ratings aren't connected to book picks yet.")
    mb = _film_bundle()
    named = _named_films(mb, p["request"])
    if not named:
        feel = [w for w in ar._mood_hits(t) if w != "(about ...)"]
        if feel:
            out = _path_mood(state, p, ex)
            out["source"] = "books with that feel"
            out["tell"] = tell
            return out
        res = A.TOOL_IMPLS["get_books_from_films"](state, n=N_PICKS)
        return {"picks": res.get("recommendations", []), "source": "books matched to your film ratings",
                "notes": _notes(res), "tell": tell}
    film_text = " ".join(_film_text(mb, m["row"]) for m in named)
    q, index, _, enc = embed_book_query(state, b, film_text)
    hits = A.semantic_hits(b, ratings, state.get("skipped"), index, q, limit=N_PICKS,
                           min_year=cons.get("min_year"), max_year=cons.get("max_year"),
                           form=cons.get("form"), audience=cons.get("audience"))
    names = ", ".join(m["name"] for m in named)
    picks = [dict(A._row(b, pos), because_of=named[0]["name"]) for pos, _ in hits]
    strip = A.TOOL_IMPLS["get_books_from_films"](
        dict(state, film_ratings=[sr.catalogue_rating(mb, m["row"], 5.0) for m in named]), n=N_PICKS)
    notes = [f"searched the books with the film's description ({enc})",
             "the website's film-vector strip would give: "
             + (", ".join(r["title"] for r in strip.get("recommendations", [])) or "nothing")]
    return {"picks": picks, "source": f"books matched to the film {names}", "notes": notes, "tell": tell}


def _path_explain(state, p, ex):
    """Why a book is on the list, straight from the ranker's own reasons."""
    last = state.get("_last_picks") or []
    if not ex["titles"]:
        if not last:
            return {"template": "I haven't recommended anything yet in this chat. Ask for a list "
                                "first, then ask me about any book on it."}
        lines = [_why_line(r) for r in last[:3]]
        return {"template": "Here's why the top picks are there:\n\n" + "\n".join(lines),
                "picks": last[:3]}
    b, ratings = state["bundle"], state["ratings"]
    out, picks = [], []
    for m in ex["titles"]:
        name = m["name"]
        hit = _find(last, name)
        if hit is None:
            fresh = A.TOOL_IMPLS["get_recommendations"](state, n=20)["recommendations"]
            hit = _find(fresh, name)
        if hit is not None:
            out.append(_why_line(hit))
            picks.append(hit)
        elif m["row"] in sr.excluded_positions(b, ratings):
            out.append(f"**{name}** is one you rated, so it's a starting point for your list "
                       f"rather than a pick on it.")
        else:
            out.append(f"**{name}** isn't on your current list. Ask for books like it and "
                       f"I'll use it as the starting point.")
    return {"template": "\n\n".join(out), "picks": picks}


def _path_compare(state, p, ex):
    """X or Y: which sits closer to the books the user liked, and to which one."""
    b, ratings = state["bundle"], state["ratings"]
    titles = ex["titles"][:2]
    if len(titles) < 2:
        return {"ask": "Which two books should I compare?"}
    liked = [r for r in ratings if float(r["rating"]) >= 4]
    if not liked:
        return {"template": "Rate a few books 4 or 5 first, and I can tell you which one is closer to your taste."}
    emb = b["emb"]
    L = np.stack([np.asarray(emb[int(r["corpus_index"])], dtype="float32") for r in liked])
    rated = {int(r["corpus_index"]): r for r in ratings}
    rows, lines = [], []
    for m in titles:
        pos = m["row"]
        if pos in rated:
            lines.append((9.0, f"**{m['name']}**: you already rated it {rated[pos]['rating']:g}/5."))
            continue
        sims = L @ np.asarray(emb[pos], dtype="float32")
        k = int(np.argmax(sims))
        score = float(sims[k])
        row = A._row(b, pos)
        rows.append(row)
        aw = f" Awards: {row['awards']}." if row.get("awards") else ""
        lines.append((score, f"**{row['title']}** ({row['author']}, {row['year']}) sits closest to "
                             f"*{liked[k]['matched_title']}*, which you rated {liked[k]['rating']:g}/5 "
                             f"(similarity {score:.2f}).{aw}"))
    lines.sort(key=lambda x: -x[0])
    head = ""
    if len(rows) == 2:
        head = (f"For your taste, start with **{lines[0][1].split('**')[1]}**.\n\n"
                if lines[0][0] - lines[1][0] >= 0.02 else
                "They're about equally close to your taste, so go by mood:\n\n")
    return {"template": head + "\n\n".join(x[1] for x in lines), "picks": rows}


def _path_unsupported(state, p, ex):
    return {"template": "I can only help with book recommendations: books for your mood, books "
                        "like ones you loved, books from your films, or why a book is on your list. "
                        "What kind of book are you after?"}


def _path_unsure(state, p, ex):
    return {"ask": "What are you after: something like a book you loved, a mood or genre, "
                   "or books based on your films?"}


PATHS = {"open": _path_list, "filtered": _path_list, "more_like": _path_more_like,
         "mood": _path_mood, "cross_tab": _path_cross_tab, "explain": _path_explain,
         "compare": _path_compare, "unsupported": _path_unsupported, "unsure": _path_unsure}


def _notes(res):
    out = []
    for k in ("unresolved_anchors", "not_pinned"):
        if res.get(k):
            out.append(f"{k.replace('_', ' ')}: {res[k]}")
    if res.get("removed_by_avoid_tags"):
        out.append(f"{res['removed_by_avoid_tags']} left out by what you wanted to avoid")
    if res.get("removed_by_form"):
        out.append(f"{res['removed_by_form']} left out by the fiction/non-fiction or audience limit")
    if res.get("note"):
        out.append(res["note"])
    return out


def _find(rows, name):
    n = sr.norm_title(name)
    return next((r for r in rows if sr.norm_title(r.get("title")) == n), None)


def _why_line(r):
    bits = []
    if r.get("because_of"):
        bits.append(f"it's close to *{r['because_of']}*" if not str(r["because_of"]).startswith("by ")
                    else str(r["because_of"]))
    if r.get("also_because"):
        bits.append(f"and to *{r['also_because']}*")
    if r.get("matched_tags"):
        bits.append("readers tag it " + ", ".join(r["matched_tags"][:3]))
    if r.get("matched") and not bits:
        g = list(r.get("genres") or [])
        f = r.get("form")
        if f and not any(f.lower() in x.lower() for x in g):
            g.append(f)
        bits.append("it matches what you described" + (f" ({', '.join(g)})" if g else ""))
    if r.get("awards"):
        bits.append(r["awards"])
    if r.get("twist"):
        bits.append(f"leaning '{r['twist']}'")
    why = "; ".join(bits) if bits else "it ranked high for your profile overall"
    who = ", ".join(str(x) for x in (r.get("author"), r.get("year")) if x)
    return f"**{r['title']}**" + (f" ({who})" if who else "") + f": {why}."


# ---------------------------------------------------------------------------
# Plan, then reply
# ---------------------------------------------------------------------------
def plan(text, state):
    """Everything but the reply. No model calls (Qwen may encode a mood query)."""
    b, ratings = state["bundle"], state["ratings"]
    route = ar.route_hybrid(text, b, _film_bundle, ratings)
    cons = ar.parse_constraints(text)
    if cons.get("audience") == "adult":
        A.prepare_audience(state, state["bundle"])
    typ = route["type"]
    ex = ar.extract(b, text, ratings) if typ in ar.TITLE_TYPES else {"titles": [], "people": []}
    p = {"request": text, "type": typ, "why": route["why"], "constraints": cons,
         "titles": [m["name"] for m in ex["titles"]], "people": [m["name"] for m in ex["people"]]}
    tell = []
    if cons.get("length"):
        tell.append("I can't filter by length yet (the catalogue has no page counts), "
                    "so this list isn't shortened.")
    out = PATHS[typ](state, p, ex)
    p["tell"] = tell + out.pop("tell", [])
    p["notes"] = out.pop("notes", []) + p["tell"]
    p.update(out)
    return p


def template_reply(p):
    if p.get("ask"):
        return p["ask"]
    if p.get("template"):
        return p["template"]
    picks = p.get("picks") or []
    if not picks:
        return ("Nothing matched that. Try loosening the limits, or ask in different words.")
    lines = [(f"Here are {len(picks)} from {p['source']}:\n" if len(picks) > 1
              else f"One from {p['source']}:\n")]
    for i, r in enumerate(picks, 1):
        lines.append(f"{i}. " + _why_line(r))
    if p.get("tell"):
        lines += [""] + p["tell"]
    return "\n".join(lines)


_WRITER = """You write the reply of a book recommendation app. The app has already chosen the books; you only present them.

Rules:
- Mention ONLY the books in PICKS, in the given order, each written as **Title** (Author, Year) exactly as given. You may also name the user's own books that appear in because_of / also_because.
- For each pick, one or two sentences on why it fits THIS request, using only its because_of, also_because, matched_tags, form, awards and blurb. Never add plot, prizes or facts from your own knowledge.
- because_of names a book the user rated (for books from films: a film they rated; "by X" means it is by that author). A twist field means the user asked for those books "but <twist>": say how the pick leans that way, from its blurb and tags.
- If NOTES say something was removed or could not be found, say so in one short line.
- Warm and concise. No preamble, no closing questions, no headings."""


def write_reply(p, state):
    """(reply, model_calls, issues). One call; a second only if the code check
    finds an invented title; the template if it still does."""
    if p.get("ask") or p.get("template") or not p.get("picks"):
        return template_reply(p), 0, []
    if state.get("_no_llm") or os.environ.get("REC_AGENT_NO_LLM") == "1":
        return template_reply(p), 0, []
    from anthropic import Anthropic
    keep = ("title", "author", "year", "because_of", "also_because", "matched_tags", "form",
            "awards", "blurb", "source_novel_of", "twist")
    picks = [{k: r[k] for k in keep if r.get(k)} for r in p["picks"]]
    msg = (f"REQUEST: {p['request']}\nSOURCE: {p['source']}\n"
           f"NOTES: {json.dumps(p.get('notes') or [])}\nPICKS: {json.dumps(picks, ensure_ascii=False)}")
    seen = {r["title"] for r in picks} | {r.get("because_of") for r in picks} \
        | {r.get("also_because") for r in picks} \
        | {str(r.get("matched_title")) for r in state["ratings"]}
    seen.discard(None)
    corpus = state["bundle"]["title_norms"]
    client = Anthropic()
    messages = [{"role": "user", "content": msg}]
    for call in range(1, MAX_MODEL_CALLS + 1):
        resp = client.messages.create(model=MODEL, max_tokens=700, system=_WRITER, messages=messages)
        reply = "".join(b.text for b in resp.content if b.type == "text").strip()
        issues = check_faithfulness(reply, seen, corpus, p["request"])
        if not issues:
            return reply, call, []
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "You named " + ", ".join(i["title"] for i in issues)
                      + ", which are not in PICKS. Rewrite using only PICKS."}]
    return template_reply(p), MAX_MODEL_CALLS, issues


def run_agent(user_message, state, conversation_history=None, max_turns=None, verbose=True):
    """Same signature as the tool agent's run_agent, so agent_ui can run it.
    Leaves state["_last_check"] (for the app) and state["_last_plan"]."""
    p = plan(user_message, state)
    reply, calls, issues = write_reply(p, state)
    if p.get("picks") and p["type"] in ("open", "filtered", "more_like", "mood", "cross_tab"):
        state["_last_picks"] = p["picks"]
    p["model_calls"] = calls
    state["_last_plan"] = p
    state["_last_check"] = {"issues": issues, "corrected": calls > 1 and not issues,
                            "seen": len(p.get("picks") or [])}
    if verbose:
        print(f"  [{p['type']}] {p['why']}  titles={p['titles']} people={p['people']} "
              f"limits={p['constraints']}  picks={len(p.get('picks') or [])}  model calls={calls}")
        for n in p.get("notes") or []:
            print(f"        note: {n}")
    history = list(conversation_history or []) + [
        {"role": "user", "content": user_message}, {"role": "assistant", "content": reply}]
    return reply, history
