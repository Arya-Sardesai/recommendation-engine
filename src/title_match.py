"""
title_match.py -- typo-tolerant title and author matching, shared by the
deterministic agent (finding titles inside a request) and, later, the
website's search box (friends' fix list D10/D11).

Pure Python over a list of strings: no Streamlit, no Space code, so the same
file can be copied into the Space. rapidfuzz is used when it imports (fast);
otherwise difflib, which gives the same answers more slowly.

WHAT IT HANDLES (the friends' real search misses)
    "silent patint"          -> The Silent Patient        (typo)
    "palaxe of illusion"     -> The Palace of Illusions   (typos, plural)
    "god of small thi fs"    -> The God of Small Things   (split word)
    "Philospher's stone"     -> Harry Potter and the Philosopher's Stone
                                (the series title is a prefix: matched on the
                                 part after "and the" too)
    "kapoor and sons"        -> Kapoor & Sons             (& == and)
    "agatha cristie"         -> Agatha Christie           (author index)

HOW
Titles are normalised (lower case, & -> and, punctuation and leading "the/a/an"
removed, series brackets and subtitles dropped) and indexed by the first three
letters of each word. A query, or every run of 1-8 words inside a request, is
compared only with titles that share its rarest three-letter prefix and have a
similar length, so a lookup touches hundreds of titles, not 86,000.
"""
import re
import unicodedata

try:
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz.distance import Levenshtein as _rf_lev  # noqa: F401

    def _ratio(a, b):
        return _rf_fuzz.ratio(a, b) / 100.0
    ENGINE = "rapidfuzz"
except Exception:                                  # not installed, or blocked
    from difflib import SequenceMatcher

    def _ratio(a, b):
        return SequenceMatcher(None, a, b).ratio()
    ENGINE = "difflib"

_ARTICLES = ("the ", "a ", "an ")
STOP = frozenset("""a an the and or of to in on for with by at from but is it this that
my me i im i'm you your be some something anything any books book read reading novel
novels more like similar please pls want need give get recommend what which why how
should would could next one ones about than then so very really just also too as
if liked loved love enjoyed vibes vibe type kind sort stuff
no not without only who where when based""".split())

# Other names people use for a title: UK/US editions, nicknames. Pairs of
# normalised strings that mean the same; a title containing either one is
# also indexed under the other, so typo matching works on both names
# ("philospher's stone" finds the US "Sorcerer's Stone" edition).
ALIASES = (
    ("philosophers stone", "sorcerers stone"),
    ("himym", "how i met your mother"),
)

# A word in more than this many catalogue titles is an ordinary word ("list",
# "life", "after", "stone"): as a ONE-word title it needs more evidence.
RARE_DF = 3


# Words a title can end with even though they are request filler elsewhere
# ("The White Book", "Sacred Games: A Novel", "Ready Player One").
_TITLE_END_OK = frozenset({"book", "books", "novel", "novels", "one", "love", "type"})


def norm(s):
    """Lower case, accents off, & -> and, apostrophes dropped, other
    punctuation to spaces, leading article removed."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ").replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    for a in _ARTICLES:
        if s.startswith(a):
            s = s[len(a):]
            break
    return s


def short_forms(title):
    """The normalised forms a title can be asked for by:
    full, without (Series #n) brackets, without the subtitle after ':', and
    for 'X and the Y' series titles the part from 'Y' on (Philosopher's Stone)."""
    t = str(title)
    forms = {norm(t)}
    nob = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", t).strip()
    forms.add(norm(nob))
    head = re.split(r":| - | \u2013 | \u2014 ", nob)[0]       # subtitle after ':' or ' - '
    forms.add(norm(head))
    n = norm(head)
    m = re.search(r"\band the (.{4,})$", n)
    if m and len(n) - len(m.group(1)) > 8:        # "harry potter and the X" -> "X"
        forms.add(m.group(1))
    return {f for f in forms if f}


def _prefixes(s):
    return {w[:3] for w in s.split() if len(w) >= 3 and w not in STOP}


def _capitalised(text, title):
    """True when the request writes the title with its capital letters
    ("The Sea", "Grief"): a deliberate title, not the ordinary word."""
    t = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", str(title)).split(":")[0].strip()
    t = re.sub(r"^(The|A|An)\s+", "", t)
    return bool(t) and t[0].isupper() and re.search(
        r"(?<![A-Za-z])" + re.escape(t) + r"(?![a-z])", text) is not None


class Matcher:
    """Index over names (titles or authors).

    names    : list of strings, one per catalogue row (duplicates allowed)
    pop      : optional popularity per row (ties go to the more popular row)
    """

    def __init__(self, names, pop=None):
        self.names = list(names)
        self.pop = list(pop) if pop is not None else [0] * len(self.names)
        self.forms = {}                    # normalised form -> [row, ...]
        self.by_prefix = {}                # 3-letter prefix -> {form, ...}
        self.df = {}                       # word -> number of forms containing it
        for i, n in enumerate(self.names):
            if not isinstance(n, str) or not n.strip():
                continue
            forms = short_forms(n)
            for a, b in ALIASES:
                forms |= {f.replace(b, a) for f in forms if b in f}
                forms |= {f.replace(a, b) for f in forms if a in f}
            for f in forms:
                new = f not in self.forms
                self.forms.setdefault(f, []).append(i)
                for p in _prefixes(f):
                    self.by_prefix.setdefault(p, set()).add(f)
                if new:
                    for w in set(f.split()):
                        self.df[w] = self.df.get(w, 0) + 1

    # -- scoring ---------------------------------------------------------
    @staticmethod
    def _threshold(q):
        n = len(q.replace(" ", ""))
        return 1.0 if n <= 4 else 0.92 if n <= 7 else 0.86 if n <= 12 else 0.84

    def _pool(self, q):
        ps = _prefixes(q)
        if not ps:
            return set()
        lists = sorted((self.by_prefix.get(p, ()) for p in ps), key=len)
        pool = set()
        for lst in lists[:2]:              # the two rarest prefixes: tolerate one typo'd word
            pool |= set(lst)
        return pool

    def _scored(self, q):
        """[(form, score)] over the candidate pool. Similar-length forms are
        scored by edit similarity. A longer form that is the query followed
        by "and ..." -- a pair title asked for by its first half, "jonathan
        strange" -> "jonathan strange and mr norrell" -- gets a flat 0.87.
        Any other prefix is not enough: "who wrote" is not Who Wrote the Bible."""
        lo, hi = len(q) * 0.7, len(q) * 1.4 + 2
        long_prefix = len(q.split()) >= 2 and len(q) >= 8
        out = []
        for f in self._pool(q):
            if lo <= len(f) <= hi:
                out.append((f, _ratio(q, f)))
            elif long_prefix and f.startswith(q + " and "):
                out.append((f, 0.87))
        return out

    def best(self, query, prefer=()):
        """(row, score, form) for the closest name, or None below the bar.
        `prefer` = rows to choose first among equal forms (the user's ratings)."""
        q = norm(query)
        if not q:
            return None
        if q in self.forms:
            return self._pick(self.forms[q], prefer), 1.0, q
        bar = self._threshold(q)
        scored = [x for x in self._scored(q) if x[1] >= bar]
        if not scored:
            return None
        f, s = max(scored, key=lambda x: (x[1], -abs(len(x[0]) - len(q))))
        return self._pick(self.forms[f], prefer), s, f

    def search(self, query, k=5):
        """Ranked rows for a search box: exact form, then fuzzy, best first."""
        q = norm(query)
        if not q:
            return []
        out = [(self._pick(self.forms[q], ()), 1.0)] if q in self.forms else []
        bar = min(self._threshold(q), 0.75)
        scored = sorted(self._scored(q), key=lambda x: -x[1])
        seen = {r for r, _ in out}
        for f, s in scored:
            if s < bar:
                break
            r = self._pick(self.forms[f], ())
            if r not in seen:
                seen.add(r)
                out.append((r, s))
            if len(out) >= k:
                break
        return out

    def _pick(self, rows, prefer):
        pref = [r for r in rows if r in prefer]
        if pref:
            return pref[0]
        return max(rows, key=lambda r: (self.pop[r] or 0))

    # -- titles inside a request -----------------------------------------
    def find_in_text(self, text, prefer=(), common=frozenset(), max_words=8):
        """Every name mentioned in a free-text request, left to right.

        Tries each run of 1..max_words words; keeps the best non-overlapping
        matches, longer runs first. A one-word match ("the" not counted)
        counts only when exact and the user rated that book, or the request
        writes it with capitals ("The Sea", "Grief"), or the word is rare in
        the catalogue (in at most RARE_DF titles: "piranesi" yes, "list",
        "life", "stone" no) and not an ordinary request word (`common`).
        Returns [{"row", "text", "score", "span"}].
        """
        words = norm(text).split()
        cands = []
        for i in range(len(words)):
            for j in range(i + 1, min(len(words), i + max_words) + 1):
                run = words[i:j]
                if all(w in STOP for w in run):
                    continue
                q = " ".join(run)
                hit = self.best(q, prefer)
                if not hit:
                    continue
                row, score, form = hit
                # Filler at the edges is fine for an exact title ("How to Get
                # Away with Murder", "No Country for Old Men") but not for an
                # approximate one ("like the silent patint" must match as
                # "the silent patint").
                edge = (run[0] in STOP - {"the", "a", "an"}
                        or (run[-1] in STOP and run[-1] not in _TITLE_END_OK))
                if edge and score < 1.0:
                    continue
                core = norm(q)
                if len(core.split()) == 1:             # one word once "the" is off
                    if score < 1.0:
                        continue
                    evidence = (row in prefer or _capitalised(text, self.names[row])
                                or (self.df.get(core, 0) <= RARE_DF and core not in common
                                    and len(core) >= 4))
                    if not evidence:
                        continue
                cands.append((len(core.split()), score, i, j, row))
        # Longer matches first ("palaxe of illusion" beats "illusion",
        # "jonathan strange" beats "strange"), then closer ones.
        cands.sort(key=lambda c: (-c[0], -c[1]))
        taken, out = set(), []
        for _, score, i, j, row in cands:
            if taken & set(range(i, j)):
                continue
            taken |= set(range(i, j))
            out.append({"row": row, "text": " ".join(words[i:j]), "score": round(score, 3),
                        "span": (i, j)})
        return sorted(out, key=lambda m: m["span"])
