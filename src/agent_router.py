"""
agent_router.py -- the deterministic front of the agent (Part 2).

    route_rules(text)          -> {"type", "confidence", "why"}   keyword rules, no model
    parse_constraints(text)    -> {"min_year", "max_year", "form", "avoid", "length"}
    extract(bundle, text, ...) -> titles / authors named in the request (title_match)
    mood_tags(bundle, text)    -> the catalogue's own tag columns the request mentions

Every request gets ONE type, and the type decides a fixed path in plain code
(next step). The rules router is the free baseline that Part 3 compares Laya,
Haiku and Jev against on tests/agent_requests.jsonl; all routers share TYPES
and the definitions below.

TYPES
  open        no particular steer: "what should I read next?", "surprise me"
  more_like   names titles (or an author) and wants similar books
  mood        describes a feel, genre or subject: "cozy fantasy", "a memoir by a comedian"
  filtered    ONLY limits on the usual list: years, length, fiction/non-fiction,
              "no romance". Limits inside a mood or more_like request are
              still extracted (parse_constraints) but don't change the type.
  explain     why was X recommended / how is X connected to my books
  compare     X or Y?
  cross_tab   books from my FILMS or SHOWS (books agent); a film title counts
  unsupported anything else: facts, actions, other media, chit-chat
  unsure      (router output only) nothing matched: ask one short question
"""
import re

TYPES = ("open", "more_like", "mood", "filtered", "explain", "compare",
         "cross_tab", "unsupported")

CURRENT_YEAR = 2026
RECENT_YEARS = 5                       # "recent" = published in the last five years

# Feel, genre and subject words. Used by the router (mood vs open) and by the
# title matcher as words that are not one-word titles on their own.
MOOD_WORDS = frozenset("""
cozy cosy warm wholesome comforting comfort uplifting hopeful happy light lighthearted
funny hilarious witty humour humor humorous comic comedy satire satirical absurd quirky
whimsical charming sweet heartwarming feelgood
dark bleak grim gritty tense suspenseful creepy scary disturbing unsettling haunting
sad heartbreaking melancholy moving emotional bittersweet tearjerker devastating
slow quiet meditative reflective lyrical literary atmospheric dreamy gothic
fast pacy punchy gripping thrilling twisty addictive epic sprawling ambitious
thriller thrillers mystery mysteries crime noir detective heist caper spy horror
fantasy scifi sf dystopian dystopia cyberpunk steampunk romance romantic historical
memoir memoirs biography essays poetry graphic manga comics adventure war
philosophical political mythology myth myths fairytale magical surreal weird
grief loss family coming-of-age friendship love revenge ambition money office
""".split()) | {"sci fi", "science fiction", "found family", "true crime", "page turner",
                "coming of age", "short stories", "first contact"}

# Never a one-word title on their own ("based on my movies" is not the film "Movies").
SCREEN_WORDS = frozenset("film films movie movies cinema show shows series tv telly watch watched "
                         "watching anime bollywood book books novel novels".split())
_SCREEN = r"(film|films|movie|movies|cinema|show|shows|series|tv|telly|watch|watched|watching|anime|bollywood)"
_BOOKISH = r"(book|books|read|reading|novel|novels|author|authors)"
_UNSUPPORTED = [
    r"\bweather\b", r"\bpoem\b", r"\bwrite (me )?(a|an)\b", r"\brecipe\b", r"\bjoke\b",
    r"\bexport\b", r"\bimport\b", r"\b(add|remove|delete|rate)\b .* \b(to|from)? ?my (ratings|list|profile)\b",
    r"\bwho (wrote|is|was)\b", r"\bhow do i\b", r"\bprice\b", r"\bbuy\b", r"\bdownload\b",
    r"\bplot of\b", r"\bsummar(y|ise|ize)\b", r"\bspoil",
]
_EXPLAIN = [r"\bwhy\b", r"\bwhat made you\b", r"\bexplain\b", r"\bhow is .* (connected|related|linked)\b",
            r"\breason\b", r"\bbecause of what\b"]
_COMPARE = [r"\bvs\.?\b", r"\bversus\b", r"\bcompare\b",
            r"\bor\b.*\b(which|first|better|instead)\b", r"\b(which|should i read)\b.*\bor\b"]
_MORE_LIKE = [r"(?<!i )(?<!i'd )(?<!would )(?<!i would )\blike\b", r"\bsimilar to\b", r"\bin the vein of\b",
              r"\bmore of\b", r"\bmore (by|from)\b", r"\bvibes?\b", r"\bif i (liked|loved|enjoyed)\b",
              r"\bbut for\b", r"\breminds? me of\b", r"\bloved\b.*\bmore\b", r"\bmore\b \w+ \w+ please\b",
              r"\bmore (books|novels|stuff) (by|from)\b", r"\banything else by\b"]
_OPEN = [r"\bwhat (should|do|can|could) i read\b", r"\bnext\b", r"\bsurprise\b", r"\brecommend\b",
         r"\bmust[- ]read\b", r"\bbored\b", r"\banything good\b", r"\bsuggest\b", r"\bpick (something|one)\b",
         r"\bfor me\b"]


def _any(pats, t):
    return [p for p in pats if re.search(p, t)]


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------
_AVOID = re.compile(
    r"\b(?:no|without|not|avoid|skip|minus|except|none of|less|zero)\s+"
    r"(?:the\s+|any\s+|more\s+|too\s+much\s+)?"
    r"([a-z][a-z\- ]{1,24}?)"
    r"(?=\s+(?:please|pls|thanks|books?|stuff|novels?|plots?|subplots?|either)\b|\s*[,.!?;]|\s*$|\s+(?:and|or|but)\b)")
# "nothing" is not a trigger: "The Nothing Man" would avoid "man".
_AVOID_NOT = {"idea", "sure", "clue", "rush", "one", "matter", "really", "that", "much",
              "too", "very", "so", "big", "huge", "fan", "long", "short", "more", "my", "it"}


def parse_constraints(text):
    """Limits stated in the request, in code. Only keys that were found:
    min_year, max_year, form (fiction / nonfiction), length (short / long),
    audience ("adult": no children's or YA books), avoid (["romance", ...])."""
    t = " " + text.lower().replace("’", "'") + " "
    out = {}

    m = re.search(r"\b(?:after|since|post|newer than|from)\s+((?:19|20)\d{2})\b", t)
    if m:
        out["min_year"] = int(m.group(1))
    m = re.search(r"\b(?:before|pre|until|up to|older than)\s+((?:19|20)\d{2})\b", t)
    if m:
        out["max_year"] = int(m.group(1))
    m = re.search(r"\b(?:published |written |out )?in\s+((?:19|20)\d{2})\b", t)
    if m and "min_year" not in out and "max_year" not in out:
        out["min_year"] = out["max_year"] = int(m.group(1))
    m = re.search(r"\b(?:the\s+)?((?:19|20)?\d0)'?s\b", t)
    if m and "min_year" not in out:
        d = m.group(1)
        start = int(d) if len(d) == 4 else (1900 + int(d) if int(d) >= 30 else 2000 + int(d))
        out["min_year"], out["max_year"] = start, start + 9
    if re.search(r"\b(recent|newer|new releases?|latest|lately|this decade)\b", t) and "min_year" not in out:
        out["min_year"] = CURRENT_YEAR - RECENT_YEARS
    if re.search(r"\bthis year\b", t):
        out["min_year"] = CURRENT_YEAR

    if re.search(r"\bnon[- ]?fiction\b|\btrue stor(y|ies)\b|\bmemoirs?\b|\bbiograph|\bautobiograph|"
                 r"\breportage\b|\bessays?\b|\breal[- ]life\b", t):
        out["form"] = "nonfiction"
    elif re.search(r"\bnovels?\b|\bfiction\b|\bmade[- ]up\b", t):
        out["form"] = "fiction"

    if re.search(r"(?<!young )\b(for adults|adults? only|grown[- ]?ups?|not (for )?(kids|children)|not ya)\b", t):
        out["audience"] = "adult"

    if re.search(r"\bshort\b|\bquick (read|one)\b|\bnovella\b|\bunder \d{3} pages\b|\bslim\b|"
                 r"\bone sitting\b|\bfast read\b", t):
        out["length"] = "short"
    elif re.search(r"\blong\b|\bdoorstopper\b|\bchunky\b|\bover \d{3} pages\b|\bbig fat\b", t):
        out["length"] = "long"

    avoid = []
    for m in _AVOID.finditer(t):
        w = m.group(1).strip()
        w = re.sub(r"\s+(books?|stuff|novels?)$", "", w)
        if w and w.split()[0] not in _AVOID_NOT and not re.match(r"(?:19|20)?\d", w):
            avoid.append(w)
    for m in re.finditer(r"\b([a-z]+)-free\b", t):
        avoid.append(m.group(1))
    if avoid:
        out["avoid"] = list(dict.fromkeys(avoid))
    return out


def qualifier(text):
    """The twist after 'but' in a more-like request, minus any limits:
    "The Ax but funnier" -> "funnier"; "Philosopher's Stone but for adults" -> ""
    (that one is only the audience limit)."""
    m = re.search(r"\bbut\b(.*)$", text.lower())
    if not m:
        return ""
    q = _strip_constraints(" " + m.group(1) + " ")
    q = re.sub(r"(?<!young )\b(for adults|adults? only|grown[- ]?ups?|not (for )?(kids|children)|not ya)\b", " ", q)
    q = re.sub(r"\b(please|pls|thanks|more|something|a bit|bit|book|books)\b", " ", q)
    q = re.sub(r"^(and|or|with|but)\s+|\s+(and|or|with|but)$", "", " ".join(q.split()))
    return q.strip()


def _strip_constraints(t):
    """The request with its limits removed, so 'no romance' is not read as a
    romance mood."""
    t = _AVOID.sub(" ", t)
    t = re.sub(r"\b[a-z]+-free\b", " ", t)
    t = re.sub(r"\b(only|just)\s+(non[- ]?fiction|fiction|novels?)\b", " ", t)
    t = re.sub(r"\bnon[- ]?fiction\b", " ", t)
    return t


# ---------------------------------------------------------------------------
# The rules router
# ---------------------------------------------------------------------------
def _mood_hits(t):
    words = set(re.findall(r"[a-z][a-z\-]+", t))
    hits = sorted(w for w in MOOD_WORDS if (" " in w and w in t) or w in words)
    if re.search(r"\b(about|set in|featuring|with a|where)\b", t):
        hits.append("(about ...)")
    return hits


def route_rules(text):
    """Keyword rules, first match wins, in this order:
    unsupported, cross_tab, explain, compare, more_like, filtered/mood, open."""
    t = " " + re.sub(r"\s+", " ", text.lower().replace("’", "'")) + " "
    screen, bookish = re.search(rf"\b{_SCREEN}\b", t), re.search(rf"\b{_BOOKISH}\b", t)

    hit = _any(_UNSUPPORTED, t)
    if hit:
        return {"type": "unsupported", "confidence": 0.8, "why": hit}
    if screen and bookish:
        return {"type": "cross_tab", "confidence": 0.9, "why": ["screen + book words"]}
    if screen and not bookish:
        return {"type": "unsupported", "confidence": 0.7, "why": ["screen words, no book words"]}
    hit = _any(_EXPLAIN, t)
    if hit:
        return {"type": "explain", "confidence": 0.85, "why": hit}
    hit = _any(_COMPARE, t)
    if hit:
        return {"type": "compare", "confidence": 0.8, "why": hit}
    hit = _any(_MORE_LIKE, t)
    if hit:
        return {"type": "more_like", "confidence": 0.7, "why": hit}

    cons = parse_constraints(text)
    mood = _mood_hits(_strip_constraints(t))
    if mood:
        return {"type": "mood", "confidence": 0.75, "why": mood}
    if cons:
        return {"type": "filtered", "confidence": 0.8, "why": sorted(cons)}
    hit = _any(_OPEN, t)
    if hit:
        return {"type": "open", "confidence": 0.7, "why": hit}
    return {"type": "unsure", "confidence": 0.0, "why": []}


def route_hybrid(text, book_bundle, film_bundle=None, ratings=()):
    """The rules router, then the catalogue for the cases words can't settle:
      * a film title and no book title or author, when the rules said unsure
        or more_like -> cross_tab   ("books like Zindagi Na Milegi Dobara";
        "more agatha cristie" stays more_like although a Poirot documentary
        is in the film catalogue)
      * two or more book titles joined by or / vs, when the rules said unsure,
        more_like or mood -> compare   ("Legends & Lattes or Cerulean Sea for a weekend?")
      * an author and no title, when the rules said unsure -> more_like
        ("anything by Le Guin?")
    Everything else is the rules router's answer. Used by the agent, which has
    the catalogue loaded anyway; route_rules stays the text-only baseline.
    film_bundle may be a function that loads it: it is only called when the
    films are actually needed (the film catalogue takes a minute to load)."""
    g = dict(route_rules(text))
    t = " " + text.lower() + " "
    if g["type"] in ("unsure", "more_like", "mood"):
        ex = extract(book_bundle, text, ratings)
        books = ex["titles"]
        if g["type"] == "unsure" and ex["people"] and not books:
            return {"type": "more_like", "confidence": 0.7,
                    "why": ["author named: " + ex["people"][0]["name"]]}
        if len(books) >= 2 and re.search(r"\bor\b|\bvs\.?\b|\bversus\b", t):
            return {"type": "compare", "confidence": 0.8,
                    "why": ["2+ book titles + or/vs: " + "; ".join(m["name"] for m in books[:2])]}
        if (g["type"] in ("unsure", "more_like") and not books and not ex["people"]
                and film_bundle is not None):
            fb = film_bundle() if callable(film_bundle) else film_bundle
            films = extract(fb, text)["titles"]
            if films:
                return {"type": "cross_tab", "confidence": 0.75,
                        "why": ["film title, no book title: " + films[0]["name"]]}
    return g


# ---------------------------------------------------------------------------
# Titles, authors and tags, against a loaded bundle
# ---------------------------------------------------------------------------
def matchers(bundle):
    """Title and author matchers for a space_ranker bundle, built once."""
    if "_matchers" not in bundle:
        from title_match import Matcher
        spec, df = bundle["spec"], bundle["df"]
        pop = df[spec["pop_col"]].fillna(0).tolist() if spec["pop_col"] in df.columns else None
        titles = Matcher(df[spec["title_col"]].tolist(), pop)
        people = None
        if spec["people_col"] in df.columns:
            people = Matcher(df[spec["people_col"]].fillna("").astype(str).tolist(), pop)
        bundle["_matchers"] = (titles, people)
    return bundle["_matchers"]


# Request types whose fixed path needs titles. The rest never extract, so
# "hard sci fi about first contact" cannot turn into the book First Contact.
TITLE_TYPES = ("more_like", "explain", "compare")
PERSON_BEATS_TITLE = 0.90


def extract(bundle, text, ratings=()):
    """Titles and people named in a request: [{"row", "name", "text", "score"}].
    Titles the user rated win ties and may be one short word ("The Ax");
    people need two or more words ("agatha cristie", not "cristie"). When a
    person and a title cover the same words, the person wins unless the title
    is an exact match: "agatha cristie" is the author, not "Agatha Christie:
    An Autobiography"."""
    titles, people = matchers(bundle)
    prefer = {int(r["corpus_index"]) for r in ratings if r.get("corpus_index") is not None}
    common = MOOD_WORDS | SCREEN_WORDS | {w for w in _tag_words(bundle)}
    df, spec = bundle["df"], bundle["spec"]
    t_found = titles.find_in_text(text, prefer=prefer, common=common)
    p_found = []
    if people is not None:
        p_found = [m for m in people.find_in_text(text, common=common)
                   if len(m["text"].split()) >= 2]

    def overlaps(a, b):
        return a["span"][0] < b["span"][1] and b["span"][0] < a["span"][1]

    # A person beats an overlapping title only when the person match is
    # near-exact: "agatha cristie" (0.97) is the author, but "jonathan
    # strange" (0.88 to the author Jonathan Strahan) stays the novel.
    keep_p = [p for p in p_found
              if all(not overlaps(p, t) or (t["score"] < 1.0 and p["score"] >= max(t["score"], PERSON_BEATS_TITLE))
                     for t in t_found)]
    keep_t = [t for t in t_found if not any(overlaps(t, p) for p in keep_p)]
    return {"titles": [dict(row=m["row"], name=str(df.iloc[m["row"]][spec["title_col"]]),
                            text=m["text"], score=m["score"]) for m in keep_t],
            "people": [dict(row=m["row"], name=str(df.iloc[m["row"]][spec["people_col"]]),
                            text=m["text"], score=m["score"]) for m in keep_p]}


def _tag_words(bundle):
    tags = bundle.get("tags")
    if tags is None:
        return set()
    if "_tag_words" not in bundle:
        bundle["_tag_words"] = {re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip() for c in tags.columns}
    return bundle["_tag_words"]


def mood_tags(bundle, text):
    """The catalogue's own tag columns that the request names, longest first
    ("found family" before "family"). The avoided ones are left out."""
    words = _tag_words(bundle)
    t = " " + re.sub(r"[^a-z0-9]+", " ", _strip_constraints(text.lower())) + " "
    hits = [w for w in sorted(words, key=len, reverse=True) if w and f" {w} " in t]
    keep = []
    for w in hits:
        if not any(w in k for k in keep):
            keep.append(w)
    vocab = {re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip(): c for c in bundle["tags"].columns} \
        if bundle.get("tags") is not None else {}
    return [vocab[w] for w in keep if w in vocab]
