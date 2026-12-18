"""What does the book catalogue hold for the four book rules (fix list B2-B5)?

Read-only. Prints, for the books named in friends_round_issues.md:
  * every column except the long text (title, subtitle, author, genres,
    work_id, source, form label, description start)
  * other rows sharing the same work_id, or the same normalised title,
    so we can see editions and translators
and then catalogue-wide counts:
  * titles / subtitles / descriptions with series markers ("#2", "Book 2",
    "Volume 3", "second in", "sequel to")
  * genre labels that mean fan fiction
  * work_ids with several rows, and how often their authors differ
  * any file under data\\ that has a "series" column or key

Run:  $env:PYTHONUTF8 = "1"; python -u tests\\probe_book_rules.py | Out-File -Encoding utf8 tests\\probe_book_rules.txt
"""
import json
import warnings
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS = DATA / "processed" / "books_v2_hc4.parquet"
FORMS = DATA / "processed" / "book_forms_v3.parquet"

# (title to look for, why it matters)
CASES = [
    ("A Desolation Called Peace", "B3 series: Teixcalaan 2 (Wayne rejected)"),
    ("The Fall of Hyperion", "B3 series: Hyperion 2 (Wayne rejected)"),
    ("Children of Memory", "B3 series: Children of Time 3 (Wayne's list)"),
    ("Foundation and Empire", "B3 series: Foundation 2 (Nakadi rejected)"),
    ("Morning Star", "B3 series: Red Rising 3 (Nakadi rejected)"),
    ("False Gods", "B3 series: Horus Heresy 2 (Nakadi rejected)"),
    ("Disquiet Gods", "B3 series: Sun Eater (Nakadi rejected)"),
    ("Kingdoms of Death", "B3 series: Sun Eater (Nakadi rejected)"),
    ("He Who Fights with Monsters 7", "B3 series (Nakadi rejected)"),
    ("The Soldiers of Halla", "B3 series: Pendragon 10 (Atharv rejected)"),
    ("Spook's: Alice", "B3 series: Spook's (Atharv rejected)"),
    ("Manacled", "B4 fan fiction (Olivia rejected)"),
    ("All The Young Dudes", "B4 fan fiction (Atharv rejected)"),
    ("The Archer", "B5 translator as author (from The Alchemist)"),
    ("The Alchemist", "B5: who is the author on each row"),
    ("Cinema Speculation", "B2 other editions (Nakadi)"),
    ("Dune: The Graphic Novel", "B2 other editions (Nakadi)"),
    ("Dune", "B2: the rated book"),
    ("Children of Time", "B3: book 1 present?"),
    ("Red Rising", "B3: book 1 present?"),
]

SERIES_RES = {
    "hash number": re.compile(r"#\s?\d+"),
    "(Series, #n)": re.compile(r"\([^)]*,?\s*#\s?\d+(\.\d+)?\)"),
    "Book / Volume / Vol. n": re.compile(r"\b(book|volume|vol\.?|part)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I),
    "ends with a number": re.compile(r"\s\d{1,2}$"),
}
DESC_RES = {
    "second/third... in the": re.compile(r"\b(second|third|fourth|fifth|sixth|seventh|final|concluding)\s+(book|novel|volume|instal+ment|entry|part)?\s*(in|of)\s+the\b", re.I),
    "sequel to": re.compile(r"\bsequel to\b", re.I),
    "book two/2 of": re.compile(r"\bbook\s+(two|three|four|five|2|3|4|5)\b", re.I),
}
FANFIC = re.compile(r"fan\s*-?\s*fic|fanfic|fan fiction|ao3|archive of our own", re.I)


def norm(t):
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", str(t).lower())
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if hasattr(x, "tolist"):
        return list(x.tolist())
    s = str(x)
    if s.startswith("["):
        try:
            return json.loads(s)
        except Exception:
            pass
    return [p.strip() for p in s.split(",") if p.strip()]


def main():
    df = pd.read_parquet(CORPUS)
    print(f"corpus: {CORPUS.name}  rows {len(df):,}")
    print("columns:", ", ".join(df.columns))
    print("source counts:", dict(Counter(df["source"].astype(str))) if "source" in df.columns else "-")
    forms = {}
    if FORMS.exists():
        f = pd.read_parquet(FORMS)
        print(f"forms file columns: {list(f.columns)}  rows {len(f):,}")
        idc = next((c for c in f.columns if "id" in c.lower()), f.columns[0])
        lab = next((c for c in f.columns if c != idc), None)
        forms = dict(zip(f[idc].astype(str), f[lab].astype(str))) if lab else {}
    df["_n"] = df["title"].map(norm)
    has_work = "work_id" in df.columns
    if has_work:
        nonnull = df["work_id"].notna().sum()
        print(f"work_id: {nonnull:,} rows filled ({nonnull / len(df):.0%})")

    # --- the named cases ----------------------------------------------------
    print("\n" + "=" * 100 + "\nNAMED CASES\n" + "=" * 100)
    for title, why in CASES:
        n = norm(title)
        hit = df[df["_n"] == n]
        if hit.empty:
            hit = df[df["_n"].str.startswith(n)].head(5)
        print(f"\n### {title}  [{why}]")
        if hit.empty:
            print("   not in catalogue")
            continue
        for _, r in hit.head(6).iterrows():
            print(f"   id {r['book_id']}  work {r.get('work_id')}  src {r.get('source')}  "
                  f"ratings {r.get('ratings_count')}  avg {r.get('average_rating')}  year {r.get('publication_year')}")
            print(f"     title:    {r['title']}")
            if str(r.get("subtitle") or "").strip() and str(r.get("subtitle")) != "None":
                print(f"     subtitle: {r.get('subtitle')}")
            print(f"     author:   {r.get('primary_author')}   form: {forms.get(str(r['book_id']))}")
            print(f"     genres:   {as_list(r.get('genres'))[:10]}")
            d = str(r.get("description") or "")[:260].replace("\n", " ")
            print(f"     desc:     {d}")
            if has_work and pd.notna(r.get("work_id")):
                same = df[(df["work_id"] == r["work_id"]) & (df["book_id"] != r["book_id"])]
                for _, s in same.head(5).iterrows():
                    print(f"     same work: id {s['book_id']}  {s['title']}  /  {s['primary_author']}")
            same_t = df[(df["_n"] == r["_n"]) & (df["book_id"] != r["book_id"])]
            for _, s in same_t.head(5).iterrows():
                print(f"     same title: id {s['book_id']}  {s['title']}  /  {s['primary_author']}  work {s.get('work_id')}")

    # --- catalogue-wide counts ----------------------------------------------
    print("\n" + "=" * 100 + "\nSERIES MARKERS (catalogue-wide)\n" + "=" * 100)
    for col in ("title", "subtitle"):
        if col not in df.columns:
            continue
        s = df[col].fillna("").astype(str)
        for name, rx in SERIES_RES.items():
            m = s[s.str.contains(rx)]
            print(f"   {col:9s} {name:24s} {len(m):>6,}   e.g. {list(m.head(4))}")
    if "description" in df.columns:
        s = df["description"].fillna("").astype(str)
        for name, rx in DESC_RES.items():
            m = df[s.str.contains(rx)]
            print(f"   desc      {name:24s} {len(m):>6,}   e.g. {list(m['title'].head(4))}")

    print("\n" + "=" * 100 + "\nFAN FICTION MARKERS\n" + "=" * 100)
    g = df["genres"].map(lambda x: [str(v) for v in as_list(x)])
    ff = df[g.map(lambda gs: any(FANFIC.search(v) for v in gs))]
    print(f"   genre label: {len(ff):,} books   e.g. {list(ff['title'].head(8))}")
    labels = Counter(v for gs in g for v in gs if FANFIC.search(v))
    print(f"   labels: {labels.most_common(10)}")
    if "description" in df.columns:
        fd = df[df["description"].fillna("").astype(str).str.contains(FANFIC)]
        print(f"   description mentions: {len(fd):,}   e.g. {list(fd['title'].head(8))}")
    if forms:
        print(f"   form labels: {Counter(forms.values()).most_common(20)}")

    if has_work:
        print("\n" + "=" * 100 + "\nWORK_ID GROUPS (editions / translators)\n" + "=" * 100)
        w = df[df["work_id"].notna()].groupby("work_id")
        sizes = w.size()
        multi = sizes[sizes > 1]
        print(f"   works with 2+ rows: {len(multi):,} ({multi.sum():,} rows)")
        diff = [k for k in multi.index if df.loc[df["work_id"] == k, "primary_author"].nunique() > 1]
        print(f"   of those, authors differ: {len(diff):,}")
        for k in diff[:12]:
            rows = df[df["work_id"] == k]
            print(f"     work {k}: " + " | ".join(f"{t} / {a}" for t, a in
                                                   zip(rows['title'].head(4), rows['primary_author'].head(4))))

    print("\n" + "=" * 100 + "\nSAME NORMALISED TITLE + AUTHOR, DIFFERENT ROWS\n" + "=" * 100)
    key = df["_n"] + " || " + df["primary_author"].fillna("").str.lower()
    dup = key[key.duplicated(keep=False)]
    print(f"   rows: {len(dup):,}   e.g. {list(dict.fromkeys(dup.head(20)))[:8]}")

    print("\n" + "=" * 100 + "\nFILES UNDER data\\ WITH A 'series' FIELD\n" + "=" * 100)
    found = 0
    for p in sorted(DATA.rglob("*")):
        if p.suffix not in (".parquet", ".jsonl", ".json") or p.stat().st_size == 0:
            continue
        try:
            if p.suffix == ".parquet":
                import pyarrow.parquet as pq
                cols = pq.read_schema(p).names
            else:
                with open(p, encoding="utf-8") as fh:
                    first = fh.readline() if p.suffix == ".jsonl" else fh.read(200_000)
                cols = list(json.loads(first).keys()) if p.suffix == ".jsonl" else re.findall(r'"(\w*series\w*)"\s*:', first)
        except Exception:
            continue
        hits = [c for c in cols if "series" in c.lower()]
        if hits:
            found += 1
            print(f"   {p.relative_to(ROOT)}: {hits[:6]}")
    if not found:
        print("   none")


if __name__ == "__main__":
    sys.exit(main())
