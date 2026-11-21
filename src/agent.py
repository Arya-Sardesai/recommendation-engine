"""
Book recommendation agent -- Claude (Haiku) with tools over the book catalogue.

Ranking is NOT implemented here. get_recommendations calls the Space's own
recommend_books through space_ranker, with the arguments the Books tab passes
(tags, skips, forms, awards, pins), so with no anchors the agent's list IS
the website's list. The other tools are searches (catalogue, semantic, tags)
that apply the same floors the ranker does, so they never surface a book the
website would refuse to recommend.

Nov 19 catch-up:
  * Anchors are now the website's pins ("Focus on"): pinned books take the
    first turns, the rest of the profile still counts. The user's own saved
    pins (from the exported profile) apply when there are no anchors.
  * get_books_from_films: the Books tab's "From your films" strip.
  * Free-text search and "which of my books fit this vibe" use the BGE-M3 book
    index (space_ranker.text_index), not the Qwen vectors the ranker uses.
  * Picks carry the book's award summary, as the website's trophy does.

The app supplies state["bundle"] (space_ranker.load("book")), state["ratings"],
state["skipped"], state["pins"] and state["film_ratings"]. The agent adds
caches to the same dict.

Set key:  $env:ANTHROPIC_API_KEY = "sk-ant-..."
"""
import re

import numpy as np

import space_ranker as sr
from agent_common import embed_book_query, run_agent_loop

KIND = "book"


def _b(state):
    return state["bundle"]


def _form(b, book_id):
    return b["forms"].get(str(book_id)) if b["forms"] else None


def _row(b, pos):
    """A catalogue row as the model sees it."""
    r = b["df"].iloc[int(pos)]
    out = {"title": str(r["title"]), "author": sr.text(r.get("primary_author")),
           "year": sr.year_of(r.get("publication_year")),
           "genres": sr.book_genres(b, r.get("genres"))}
    f = _form(b, r["book_id"])
    if f:
        out["form"] = f
    aw = sr.award_note(b, r["book_id"])
    if aw:
        out["awards"] = aw
    blurb = sr.short(r.get("description"), 160)
    if blurb:
        out["blurb"] = blurb
    return out


def _rec_row(b, rec):
    """A recommend_books result row: the pick plus the ranker's own reasons."""
    out = {"title": str(rec["title"]), "author": sr.text(rec.get("author")),
           "year": sr.year_of(rec.get("year")),
           "genres": sr.book_genres(b, rec.get("genres")),
           "because_of": rec.get("because_of")}
    also = rec.get("also_because")
    if isinstance(also, str) and also:
        out["also_because"] = also
    tags = [t for t in sr.as_list(rec.get("match_tags")) if t]
    if tags:
        out["matched_tags"] = tags
    f = _form(b, rec.get("book_id"))
    if f:
        out["form"] = f
    aw = sr.award_note(b, rec.get("book_id"))
    if aw:
        out["awards"] = aw
    blurb = sr.short(rec.get("overview"))
    if blurb:
        out["blurb"] = blurb
    return out


def _pinned_titles(b, ratings, ids):
    """Titles for pinned book ids, as the user's ratings name them (that is
    the name recommend_books puts in because_of)."""
    by_id = {str(r.get("book_id")): str(r.get("matched_title", "")) for r in ratings}
    out = []
    for i in ids:
        t = by_id.get(str(i))
        if not t:
            p = b["pos_by_id"].get(str(i))
            t = str(b["df"].iloc[p]["title"]) if p is not None else str(i)
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def _tool_search_user_ratings(state, query=None, top_k=8):
    ratings = state["ratings"]
    if not ratings:
        return {"ratings": [], "note": "The user has not rated any books yet."}
    if not query:
        return {"ratings": [{"title": r["matched_title"], "author": r.get("matched_author", ""),
                             "rating": r["rating"]}
                            for r in sorted(ratings, key=lambda r: -r["rating"])],
                "count": len(ratings)}
    b = _b(state)
    q, _, vecs, _ = embed_book_query(state, b, query)   # vectors in the query's own space
    q = q[0]
    scored = sorted(((float(np.dot(q, vecs[r["corpus_index"]])), r) for r in ratings),
                    key=lambda x: -x[0])
    return {"query": query,
            "ratings": [{"title": r["matched_title"], "author": r.get("matched_author", ""),
                         "rating": r["rating"], "relevance": round(s, 3)}
                        for s, r in scored[:int(top_k or 8)]],
            "note": "The user's rated books, ranked by similarity in meaning to the query."}


def _tool_get_recommendations(state, anchor_titles=None, n=10, min_year=None, max_year=None,
                              avoid_tags=None, form=None, per_anchor=None, audience=None):
    b, ratings = _b(state), state["ratings"]
    avoid_cols = sr.resolve_tags(b, avoid_tags)[0] if b["tags"] is not None else []
    if audience == "adult":
        prepare_audience(state, b)
    n = max(1, min(int(n or 10), 20))
    anchors, unresolved = [], []
    for t in anchor_titles or []:
        p = sr.resolve_title(b, t, ratings)
        if p is None:
            unresolved.append(t)
        elif p not in anchors:
            anchors.append(p)
    if anchor_titles and not anchors:
        return {"recommendations": [],
                "note": f"None of {anchor_titles} are in the catalogue, so there is nothing to anchor on."}

    cap = sr.max_pins(b)
    if anchors:
        pin_ids = [str(b["df"].iloc[p]["book_id"]) for p in anchors[:cap]]
    else:
        pin_ids = sr.valid_pins(b, ratings, state.get("pins"))
    focus_list = list(dict.fromkeys(_pinned_titles(b, ratings, pin_ids)))
    focus = set(focus_list)

    form = form if form in FORM_CHOICES else None
    years = min_year is not None or max_year is not None
    filtered = years or bool(avoid_tags) or bool(form) or audience == "adult"
    # A decade keeps ~1 in 15 of the list, so years need a much deeper pool
    # ("something from the 90s" found one book in the top 80).
    pool = 400 if years else 80 if filtered else None
    # per_anchor (not offered to the model): picks each starting book may give
    # per round. The deterministic agent raises it for "more like X" so one
    # book can fill the list; the default is the website's (3).
    recs, top = sr.rank(b, ratings, state.get("skipped"),
                        n=pool, anchor_positions=anchors,
                        pins=state.get("pins"),
                        overrides={"per_anchor_cap": int(per_anchor)} if per_anchor else None)
    rows, avoided, wrong_form = [], [], 0
    for _, rec in recs.iterrows():
        if not sr.year_ok(rec.get("year"), min_year, max_year):
            continue
        if form and book_side(b, rec["corpus_index"]) != form:
            wrong_form += 1
            continue
        if audience == "adult" and is_kids(b, rec["corpus_index"]):
            wrong_form += 1
            continue
        why = sr.avoid_reason(b, rec["corpus_index"], avoid_tags, avoid_cols) if avoid_tags else None
        if why:
            avoided.append(f"{rec['title']} ({why})")
            continue
        row = _rec_row(b, rec)
        if focus and rec.get("because_of") in focus:
            row["focused"] = True
        rows.append(row)
        if len(rows) >= n:
            break

    names = ", ".join(focus_list)
    if anchors:
        mode = (f"focused on (pinned): {names}. Picks from these come first, up to 3 each; "
                f"the rest follow the user's whole profile.")
    elif pin_ids:
        mode = (f"whole profile, with the user's saved pins first ({names}): the same list "
                f"the website's Books tab shows")
    else:
        mode = "whole profile (the same list the website's Books tab shows)"
    out = {"mode": mode, "recommendations": rows}
    if top is not None and len(top):
        out["taste_signature"] = [str(t) for t in top.index[:5]]
    if unresolved:
        out["unresolved_anchors"] = unresolved
    if len(anchors) > cap:
        out["not_pinned"] = [str(b["df"].iloc[p]["title"]) for p in anchors[cap:]]
        out["note_pins"] = (f"Only {cap} books can be focused at once; the rest count as "
                            f"ordinary likes.")
    if avoided:
        out["removed_by_avoid_tags"] = len(avoided)
    if wrong_form:
        out["removed_by_form"] = wrong_form
    if not rows:
        out["note"] = ("Nothing came back. The ranker needs at least one rating of 4+, "
                       "or the filters are too narrow.")
    return out


def _tool_get_books_from_films(state, n=10):
    b = _b(state)
    films = state.get("film_ratings") or []
    if not films:
        return {"recommendations": [],
                "note": "The loaded profile has no film ratings, so there is nothing to "
                        "draw on. The user can rate films on the website and export again."}
    n = max(1, min(int(n or 10), 20))
    recs, used, note = sr.books_from_films(b, films, state.get("skipped"))
    rows, films_named = [], []
    for _, rec in recs.head(n).iterrows():
        row = _rec_row(b, rec)
        if bool(rec.get("is_source_novel")):
            row["source_novel_of"] = rec.get("because_of")
        rows.append(row)
        for f in (rec.get("because_of"), rec.get("also_because")):
            if isinstance(f, str) and f and f not in films_named:
                films_named.append(f)
    out = {"mode": "books matched to the user's FILM ratings (the website's 'From your "
                   "films' strip); because_of / also_because name films, not books",
           "recommendations": rows,
           # listed so the grounding check knows these film titles came from a tool
           "films_drawn_on": [{"title": f} for f in films_named]}
    if note:
        out["film_profile_note"] = note
    if not rows:
        out["note"] = ("Nothing came back: the strip needs film ratings of 4+, and drops "
                       "films with no close book.")
    return out


def _tool_search_catalog(state, query, limit=5):
    b = _b(state)
    hits = b["ns"]["search_books"](query, b["df"], b["search_idx"], limit=int(limit or 5))
    rated = sr.excluded_positions(b, state["ratings"])
    return {"results": [dict(_row(b, p), recommendable=bool(b["servable"][p]),
                             already_rated=int(p) in rated)
                        for p in hits.index]}


FORM_CHOICES = ("fiction", "nonfiction")


def _form_groups(b):
    """app.py's own fiction / non-fiction form sets (the shelf gate's)."""
    ns = b["ns"]
    return {"fiction": set(ns.get("_FICTION_FORMS") or ()),
            "nonfiction": set(ns.get("_NONFIC_FORMS") or ())}


def _genre_sides(b):
    """Genre words that mark a book as fiction or non-fiction, from app.py's
    _BOOK_SHELVES: the "nonfiction" shelf on one side, every other shelf plus
    the bare word "fiction" on the other."""
    if "_genre_sides" not in b:
        nonfic, fic = set(), {"fiction"}
        for name, members in b["ns"].get("_BOOK_SHELVES") or ():
            (nonfic if name == "nonfiction" else fic).update(members)
        b["_genre_sides"] = {"fiction": fic, "nonfiction": nonfic}
    return b["_genre_sides"]


# "For adults" (tests\probe_audience.py, Nov 20: 12 known children's/YA books
# and 12 adult ones, Qwen vectors).
#  * A children's label (children's, juvenile, middle grade, kids, teen,
#    picture book) is reliable: no adult book in the probe had one.
#  * "Young Adult" alone is not: The Magicians, Legends & Lattes, The Ten
#    Thousand Doors of January and The Ocean at the End of the Lane all carry
#    it. A YA-only book counts as YA only if its kid score is >= 0.20.
#  * No label at all: kid score >= 0.30 (Frostheart +0.37 and The Serpent's
#    Secret +0.38 had plain "Fantasy" / "Adventure stories" labels; the
#    highest adult book scored +0.26).
# Kid score = book vector . (children's-book query - adult-book query).
# Probe result with these rules: 10/12 kids' books caught (missed: The
# Neverending Story +0.23, The Hunger Games +0.10), 0/12 adult books dropped.
# The cut-offs were set on the same 24 books, so expect a few misses elsewhere.
_KIDS_RE = re.compile(r"\b(child|childrens?|children|juvenile|middle grade|kids?|teens?|"
                      r"picture books?)\b")
_YA_RE = re.compile(r"\b(young adult|ya)\b")
KID_SCORE_YA = 0.20
KID_SCORE_UNLABELLED = 0.30
_KID_Q = ("A children's book for young readers aged 8 to 12: a middle-grade adventure "
          "with a child hero, simple language, written for kids.")
_ADULT_Q = ("A novel written for adult readers: mature themes, complex characters and "
            "sophisticated prose, aimed at grown-ups.")


def prepare_audience(state, b):
    """Loads the children's-vs-adult direction once per session (two query
    encodings). The cut-offs were measured on the Qwen vectors only, so on
    the BGE-M3 fallback the labels decide alone."""
    if "_kid" in b:
        return
    q_kid, _, vecs, enc = embed_book_query(state, b, _KID_Q)
    q_adult = embed_book_query(state, b, _ADULT_Q)[0]
    b["_kid"] = {"dir": (q_kid - q_adult)[0].astype("float32"), "vecs": vecs,
                 "on": enc.startswith("Qwen")}


def kid_score(b, pos):
    k = b.get("_kid")
    if not k or not k["on"]:
        return None
    return float(np.asarray(k["vecs"][int(pos)], dtype="float32") @ k["dir"])


def is_kids(b, pos):
    """True when the book reads as a children's or YA book (rules above).
    Call prepare_audience first; without it only the labels are used."""
    gs = [str(x).strip().lower().replace("'", "").replace("-", " ")
          for x in sr.as_list(b["df"].iloc[int(pos)].get("genres"))]
    if any(_KIDS_RE.search(g) for g in gs):
        return True
    score = kid_score(b, pos)
    if any(_YA_RE.search(g) for g in gs):
        return True if score is None else score >= KID_SCORE_YA
    return score is not None and score >= KID_SCORE_UNLABELLED


def book_side(b, pos):
    """'fiction', 'nonfiction' or None for corpus row `pos`. The form label
    decides when there is one (86% of books); otherwise the genres do, and a
    book whose genres point both ways, or nowhere, is None."""
    row = b["df"].iloc[int(pos)]
    f = (b["forms"] or {}).get(str(row["book_id"]))
    if f:
        g = _form_groups(b)
        return "fiction" if f in g["fiction"] else "nonfiction" if f in g["nonfiction"] else None
    gs = {str(x).strip().lower() for x in sr.as_list(row.get("genres"))}
    sides = _genre_sides(b)
    nf, fi = bool(gs & sides["nonfiction"]), bool(gs & sides["fiction"])
    return "nonfiction" if nf and not fi else "fiction" if fi and not nf else None


def semantic_hits(b, ratings, skipped, index, q, limit=15, min_year=None, max_year=None,
                  form=None, per_author=2, audience=None):
    """[(position, similarity)] for a query vector `q` (shape (1, d)) searched
    in `index`, with the filters the semantic tool applies: servable only, not
    rated or skipped, not by a rated author, one edition per work, year range,
    at most `per_author` books by one author (Qwen returned four Evanovich
    heists in a row), and optionally fiction / non-fiction only (book_side:
    the form label, else the genres; a book neither settles is dropped, since
    an unlabelled book near the top of a non-fiction search was usually a
    novel -- S.J. Rozan's No Colder Place for "crime in Mumbai").
    Shared with tests/compare_book_queries.py so a query-encoder comparison
    measures exactly what the agent would return."""
    df = b["df"]
    sims, idxs = index.search(q, 600 if form else 400)
    skip = sr.excluded_positions(b, ratings, skipped)
    people = sr.rated_people(b, ratings)
    if form not in FORM_CHOICES:
        form = None
    out, works, by_author = [], set(), {}
    for s, p in zip(sims[0], idxs[0]):
        p = int(p)
        if p < 0 or p in skip or not b["servable"][p] or sr.shares_people(b, p, people):
            continue
        row = df.iloc[p]
        w = row["work_id"] if "work_id" in df.columns else None
        if sr.has_value(w):
            if w in works:
                continue
            works.add(w)
        if not sr.year_ok(row.get("publication_year"), min_year, max_year):
            continue
        if form and book_side(b, p) != form:
            continue
        if audience == "adult" and is_kids(b, p):
            continue
        a = str(row.get("primary_author") or "").strip().lower()
        if a and per_author:
            if by_author.get(a, 0) >= per_author:
                continue
            by_author[a] = by_author.get(a, 0) + 1
        out.append((p, float(s)))
        if len(out) >= int(limit or 15):
            break
    return out


def _tool_search_catalog_semantic(state, query, limit=15, min_year=None, max_year=None,
                                  form=None):
    b, ratings = _b(state), state["ratings"]
    q, index, _, encoder = embed_book_query(state, b, query)
    hits = semantic_hits(b, ratings, state.get("skipped"), index, q, limit, min_year, max_year,
                         form=form)
    results = [dict(_row(b, p), relevance=round(s, 3)) for p, s in hits]
    return {"query": query, "results": results, "encoder": encoder,
            "note": "Catalogue-wide results by meaning. Excludes rated books and their authors."}


def _tool_search_by_tags(state, positive_tags=None, negative_tags=None, limit=15,
                         min_year=None, max_year=None):
    b = _b(state)
    if b["tags"] is None:
        return {"results": [], "note": "No tag file is loaded."}
    pos, bad1, s1 = sr.resolve_tags(b, positive_tags)
    neg, bad2, s2 = sr.resolve_tags(b, negative_tags)
    if not pos and not neg:
        return {"results": [], "invalid_tags": bad1 + bad2, "suggestions": {**s1, **s2},
                "common_tags": sr.common_tags(b),
                "note": "None of those tags exist. Retry with tags from suggestions or common_tags."}
    df, people = b["df"], sr.rated_people(b, state["ratings"])

    def keep(p):
        return (not sr.shares_people(b, p, people)
                and sr.year_ok(df.iloc[p].get("publication_year"), min_year, max_year))

    hits = sr.tag_search(b, pos, neg, sr.excluded_positions(b, state["ratings"], state.get("skipped")),
                         keep=keep, limit=int(limit or 15))
    return {"positive_tags_used": pos, "negative_tags_used": neg,
            "invalid_tags": bad1 + bad2, "suggestions": {**s1, **s2},
            "results": [dict(_row(b, p), tag_score=round(s, 2), top_tags=t) for p, s, t in hits],
            "note": f"Searched {len(b['tags']):,} tagged books (Hardcover reader tags)."}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "name": "get_recommendations",
        "description": (
            "The website's own book recommender. With NO anchor_titles it returns exactly the "
            "list the website's Books tab shows for this user's whole profile (including any "
            "books the user pinned on the website): use it for open requests like 'what should "
            "I read next'. anchor_titles FOCUSES the list, like the website's Pin button: those "
            "books (up to 5) take the first turns, so their picks lead (up to 3 each, marked "
            "focused=true), and the rest of the list still follows the whole profile. Each pick "
            "carries because_of / also_because (the rated books it is closest to), matched_tags "
            "(reader tags that lifted it), form (novel, memoir, reportage...), awards and a "
            "blurb. Optional publication-year filters, and avoid_tags to drop anything strongly "
            "tagged or shelved as e.g. 'romance' or 'horror'. Start here for any 'for me' "
            "request, putting the user's exclusions in avoid_tags."),
        "input_schema": {"type": "object", "properties": {
            "anchor_titles": {"type": "array", "items": {"type": "string"},
                              "description": "Optional. Books to focus on (pinned), up to 5: "
                                             "rated books or any catalogue title."},
            "n": {"type": "integer", "description": "How many to return, up to 20 (default 10)."},
            "min_year": {"type": "integer"},
            "max_year": {"type": "integer"},
            "avoid_tags": {"type": "array", "items": {"type": "string"},
                           "description": "Things the user doesn't want, e.g. ['romance']."},
            "form": {"type": "string", "enum": ["fiction", "nonfiction"],
                     "description": "Optional: only fiction, or only non-fiction."}}},
    },
    {
        "name": "get_books_from_films",
        "description": (
            "Books picked from the user's FILM ratings: the website's 'From your films' strip. "
            "Use it when the user asks for books like films they love, or has few book ratings. "
            "because_of / also_because name the FILMS each book answers to; "
            "source_novel_of marks a book the film was adapted from."),
        "input_schema": {"type": "object", "properties": {
            "n": {"type": "integer", "description": "How many to return, up to 20 (default 10)."}}},
    },
    {
        "name": "search_user_ratings",
        "description": (
            "The books the user has rated. With a query describing a vibe or genre ('noir crime', "
            "'funny', 'literary fiction'), returns their rated books ranked by similarity in "
            "meaning. Omit the query for all ratings, highest first."),
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Optional vibe/genre/mood text."}}},
    },
    {
        "name": "search_catalog",
        "description": (
            "Look a book up by title or author. Says whether it is recommendable (clears the "
            "website's quality floor) and whether the user already rated it. Use it to verify a "
            "title before naming or anchoring on it."),
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"]},
    },
    {
        "name": "search_catalog_semantic",
        "description": (
            "Search the whole catalogue by meaning with a free-text query. Use for requests "
            "outside the user's rated taste: combine the requested genre with qualities they "
            "reliably enjoy, e.g. 'cyberpunk with literary depth and character focus'. Excludes "
            "rated books and their authors, and returns at most 2 books per author. Set form "
            "to 'nonfiction' or 'fiction' when the user asks for one."),
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string"}, "limit": {"type": "integer"},
            "min_year": {"type": "integer"}, "max_year": {"type": "integer"},
            "form": {"type": "string", "enum": list(FORM_CHOICES),
                     "description": "Optional: only fiction, or only non-fiction."}},
            "required": ["query"]},
    },
    {
        "name": "search_by_tags",
        "description": (
            "Search books by Hardcover reader tags: genres and moods applied by readers, on "
            "about 86% of the catalogue. Good for genre-plus-mood requests ('dark mystery', "
            "'funny fantasy, not romance'). Moods like funny, emotional and adventurous sit on "
            "most books and say little alone; pair them with something specific. If a tag "
            "doesn't exist, the result lists real tags to retry with."),
        "input_schema": {"type": "object", "properties": {
            "positive_tags": {"type": "array", "items": {"type": "string"}},
            "negative_tags": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer"},
            "min_year": {"type": "integer"}, "max_year": {"type": "integer"}}},
    },
]

TOOL_IMPLS = {
    "get_recommendations": _tool_get_recommendations,
    "get_books_from_films": _tool_get_books_from_films,
    "search_user_ratings": _tool_search_user_ratings,
    "search_catalog": _tool_search_catalog,
    "search_catalog_semantic": _tool_search_catalog_semantic,
    "search_by_tags": _tool_search_by_tags,
}

SYSTEM_PROMPT = """You are a thoughtful book recommendation assistant. You help the user find books to read, based on their ratings and their request.

You only do book recommendations. If asked about anything else, say: "I'm focused on book recommendations — what kind of book are you in the mood for?"

Choose a path:

**Open request** ("what should I read next?", "a must-read list for me", "surprise me"): get_recommendations with no anchors. That is the website's own list for their profile. Put anything they rule out ("no romance") in avoid_tags. Only add catalogue or tag searches if that list is too thin, and say which picks came from the wider search.

**Path A — fits their taste** ("more like my noir books", "focus on Piranesi"): search_user_ratings with a query to find the matching rated books, then get_recommendations with those as anchor_titles (up to 5). The anchors are focused, like the website's pins: picks marked focused=true come from them and lead the list. Lead with those; if you include unfocused picks, say they come from the rest of the profile.

**Path B — outside their taste** ("I want cyberpunk" from someone who reads literary fiction): search_user_ratings without a query, pick 2-3 qualities they reliably enjoy (name the books), then search_catalog_semantic combining the genre with those qualities. Bridge explicitly: "You rated X highly for its Y; this has the same Y."

**Path C — tag request** ("dark mystery", "funny fantasy without romance"): search_by_tags. If results are thin, fall back to search_catalog_semantic.

**Path D — from their films** ("books for someone who loves heist films", "what would I read if I liked Knives Out"): get_books_from_films. Here because_of names a FILM; say so ("because you rated the film X").

Fiction or non-fiction: results carry a form field (novel, memoir, reportage, history...). If the user asks for non-fiction, set form='nonfiction' on search_catalog_semantic and don't offer novels from any tool; the reverse for fiction.

EXPLAINING PICKS: for get_recommendations results, the reasons are because_of, also_because and matched_tags; those are why the ranker chose the book. For search results, explain by the query or tags that found it. Describe a book only from its blurb, genres and tags. If a result has no blurb, don't summarise its plot from your own knowledge, even if you know the book well.

AWARDS: a result may carry an `awards` field, taken from the catalogue's award data (Booker, Hugo, Pulitzer, shortlists...). You may mention it when it helps. Never state a prize, win or shortlisting that is not in that field, even if you remember one.

GROUNDING RULE — absolute:
- Every book you name must appear, by title, in a tool result from THIS conversation. Never add a book from your own knowledge, however sure you are; run another search instead.
- Never recommend a book the user has already rated.
- Use titles exactly as the tools returned them.
- Write each recommended book as **Title** (Author, Year), using the tool's values.
- If the results are weak, say so and offer to search differently rather than padding the list.

Be concise and warm, and refer to the user's own books when explaining."""


def run_agent(user_message, state, conversation_history=None, max_turns=8, verbose=True):
    """Returns (reply, history). The grounding result is left in state["_last_check"]."""
    return run_agent_loop(user_message, state, system=SYSTEM_PROMPT, tools=TOOLS,
                          impls=TOOL_IMPLS, noun="books",
                          conversation_history=conversation_history,
                          max_turns=max_turns, verbose=verbose)
