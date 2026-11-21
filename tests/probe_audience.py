"""Which signal tells a children's book from an adult one in the book catalogue?

#15 ("Philosopher's Stone but for adults") still gives Frostheart, The
Neverending Story and The Serpent's Secret after the wider genre-word filter,
so their genre labels don't say "children's". This prints, for known kids'
and known adult books:
  * genres, form label, and whether agent.is_kids catches it now
  * the strongest reader tags
  * the start of the description
  * a "kid score" from the Qwen book vectors: similarity to a children's-book
    query minus similarity to an adult-book query (higher = more childlike)
If the kid scores split the two groups cleanly, that becomes the filter.

Run:  $env:PYTHONUTF8 = "1"; python -u tests\\probe_audience.py | Out-File -Encoding utf8 tests\\probe_audience.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import agent as A
import agent_router as ar
import space_ranker as sr
from agent_common import embed_book_query

KIDS = ["Frostheart", "The Neverending Story", "The Serpent's Secret", "Matilda",
        "Harry Potter and the Philosopher's Stone", "Percy Jackson and the Lightning Thief",
        "Charlotte's Web", "Nevermoor: The Trials of Morrigan Crow", "The Hunger Games",
        "Six of Crows", "Coraline", "The Girl Who Drank the Moon"]
ADULT = ["The Name of the Wind", "Industrial Strength Magic", "The Lightning-Struck Heart",
         "Jonathan Strange & Mr Norrell", "Piranesi", "The Magicians", "Legends & Lattes",
         "The House in the Cerulean Sea", "The Ax", "The Ten Thousand Doors of January",
         "The Ocean at the End of the Lane", "American Gods"]

KID_Q = ("A children's book for young readers aged 8 to 12: a middle-grade adventure "
         "with a child hero, simple language, written for kids.")
ADULT_Q = ("A novel written for adult readers: mature themes, complex characters and "
           "sophisticated prose, aimed at grown-ups.")


def top_tags(b, pos, k=5):
    tags = b.get("tags")
    if tags is None:
        return ""
    bid = str(b["df"].iloc[pos]["book_id"])
    row = None
    for get in (lambda: tags.loc[bid], lambda: tags.loc[int(bid)], lambda: tags.iloc[pos]):
        try:
            row = get()
            break
        except Exception:
            pass
    if row is None:
        return "(tags not found)"
    row = row.select_dtypes("number") if hasattr(row, "select_dtypes") else row
    try:
        row = row.astype(float).sort_values(ascending=False)[:k]
    except Exception:
        return "(tags unreadable)"
    return ", ".join(f"{c} {v:.2f}" for c, v in row.items() if v > 0)


def main():
    b = sr.load("book")
    state = {"bundle": b}
    m = ar.matchers(b)[0]
    q_kid, index, vecs, enc = embed_book_query(state, b, KID_Q)
    q_adult = embed_book_query(state, b, ADULT_Q)[0]
    print(f"encoder: {enc}\n")
    print("columns:", ", ".join(map(str, b["df"].columns)), "\n")

    scores = {}
    for group, titles in (("KIDS", KIDS), ("ADULT", ADULT)):
        print("=" * 90, f"\n{group}\n" + "=" * 90)
        for t in titles:
            hit = m.best(t)
            if not hit:
                print(f"-- {t}: not in catalogue\n")
                continue
            pos = int(hit[0])
            row = b["df"].iloc[pos]
            v = np.asarray(vecs[pos], dtype="float32")
            score = float(v @ q_kid[0] - v @ q_adult[0])
            scores.setdefault(group, []).append((score, row["title"]))
            desc = sr.text(row.get("description"))[:200].replace("\n", " ")
            print(f"-- {row['title']} ({row.get('primary_author')})")
            print(f"   genres: {sr.split_genres(row.get('genres'))}")
            print(f"   form:   {(b['forms'] or {}).get(str(row['book_id']))}   "
                  f"is_kids now: {A.is_kids(b, pos)}   kid score: {score:+.3f}")
            print(f"   tags:   {top_tags(b, pos)}")
            print(f"   desc:   {desc}\n")

    print("=" * 90, "\nkid scores, highest first")
    allr = sorted([(s, t, g) for g, xs in scores.items() for s, t in xs], reverse=True)
    for s, t, g in allr:
        print(f"  {s:+.3f}  {g:5}  {t}")
    if scores.get("KIDS") and scores.get("ADULT"):
        lo_kid = min(s for s, _ in scores["KIDS"])
        hi_adult = max(s for s, _ in scores["ADULT"])
        print(f"\nlowest kids' score {lo_kid:+.3f}, highest adult score {hi_adult:+.3f}: "
              + ("clean split" if lo_kid > hi_adult else "groups overlap"))


if __name__ == "__main__":
    main()
