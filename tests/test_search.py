"""Search v2 vs the old search, on the friends' real queries (issues 4, 5, 17).

Needs hf-space\\add_search_v2.py applied and title_match.py in hf-space.
Run from the repo root:
    $env:PYTHONUTF8 = "1"
    .\\.venv\\Scripts\\python.exe -u tests\\test_search.py | Tee-Object tests\\test_search.txt

For each query: where the expected title lands in the top 5, old search vs new
("-" = not in the top 5). "NOT IN CATALOGUE" = no row's title or creator
contains the expected name at all, so no search can find it: those go to the
gap list (issue 5) instead. Reads only.
"""
import sys
import time
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ranker_loader import load_ranker, resolve_artifacts  # noqa: E402

REPO = HERE.parent
APP = REPO.parent / "hf-space" / "app.py"
sys.path.insert(0, str(APP.parent))          # title_match.py lives next to app.py
PROCESSED = REPO / "data" / "processed"

# (query, expected text in the title or the creator / cast, who typed it)
CASES = {
    "book": [
        ("Philospher's stone", "philosophers stone", "Olivia"),
        ("silent patint", "silent patient", "KK"),
        ("palaxe of illusion", "palace of illusions", ""),
        ("god of small thi fs", "god of small things", ""),
        ("shoe doh", "shoe dog", "KK"),
        ("How to bui.d a car", "how to build a car", "Ghanty"),
        ("the five peoplw you meet", "five people you meet", "Wayne"),
        ("the five person you meet", "five people you meet", "Wayne"),
        ("life of pie", "life of pi", "Wayne"),
        ("the stranger in the life boat", "stranger in the lifeboat", "Wayne"),
        ("Agatha cristie", "agatha christie", ""),
        ("black holes brian cox", "brian cox", "Nakadi"),
        ("flow: the psychology", "flow the psychology of optimal", "Wayne"),
        ("flow psychology", "flow the psychology of optimal", "Wayne"),
        ("amidst the snowstorm", "amidst a snowstorm", "Kaatya"),
        ("suheldev", "suheldev", "Nakadi"),
        ("veronica decides", "veronika decides", "Abishek"),
        ("the ungraded transcript", "ungraded transcript", "Abishek"),
    ],
    "movie": [
        ("lapata ladies", "lost ladies", "KK"),   # TMDB English title of Laapataa Ladies
        ("dil dhadakne fo", "dil dhadakne do", ""),
        ("kapoor and sons", "kapoor sons", "KK"),
        ("you can see eveyrthing", "you can see everything", "Wayne"),
        ("your mom's going to love me", "your moms gonna love me", "Wayne"),
        ("sebatian manis", "sebastian maniscalco", "Wayne"),
        ("sebatian manes", "sebastian maniscalco", "Wayne"),
        ("ronnie chieng", "ronny chieng", "Wayne"),
        ("jimmy o'yang", "jimmy o yang", "Wayne"),
        ("andrew shultz", "andrew schulz", "Wayne"),
        ("ralph barbosa", "ralph barbosa", "Wayne"),
        ("meethe main kya hain", "main kya", "Kaatya"),
        ("life of pie", "life of pi", ""),
        ("war 2 2016", "war", "Ghanty"),
    ],
    "tv": [
        ("Himyum", "how i met your mother", "KK"),
        ("Himyim", "how i met your mother", "KK"),
        ("two broke girls", "2 broke girls", "Wayne"),
        ("f1 drive to", "drive to survive", "KK"),
        ("balika vadhu", "balika vadhu", "KK"),
        ("campus driver", "campus", "Kaatya"),
        ("Forever Designation", "designation", "Wayne"),
        ("liang jian", "liang jian", "Wayne"),
    ],
}
CREATOR = {"book": ["primary_author"], "movie": ["director", "cast"], "tv": ["created_by"]}
TITLE = {"book": "title", "movie": "title", "tv": "name"}
YEAR = {"book": "publication_year", "movie": "release_year", "tv": "start_year"}


def main():
    ns = load_ranker(APP, require=("smart_search", "_search_books_v1", "_search_movies_v1", "_search_tv_v1"),
                     verbose=False)
    # The check uses the plain normaliser (no number words), so "Two Broke
    # Girls" does not count as a hit for "2 broke girls".
    norm = ns["_normalize"]
    # The test loader turns st.cache_resource into a no-op, so without this
    # every query rebuilt the index (the Space builds it once per boot).
    _built, _build = {}, ns["build_smart_index"]
    def _cached(kind, df):
        if kind not in _built:
            _built[kind] = _build(kind, df)
        return _built[kind]
    ns["build_smart_index"] = _cached
    import title_match
    print(f"search v2 loaded from {APP}; fuzzy engine: {title_match.ENGINE}"
          + ("" if title_match.ENGINE == "rapidfuzz" else
             "  (slow: .venv\\Scripts\\python.exe -m pip install rapidfuzz)"))
    for kind, cases in CASES.items():
        art = resolve_artifacts(APP, PROCESSED, kind=kind, verbose=False)
        df = pd.read_parquet(art["CORPUS"]).reset_index(drop=True)
        old_fn = ns[f"_search_{'books' if kind == 'book' else 'movies' if kind == 'movie' else 'tv'}_v1"]
        old_idx = ns[f"build_{kind}_search_index"](df)
        tcol = TITLE[kind]
        text = df[tcol].astype(str).map(norm)
        for c in CREATOR[kind]:
            if c in df.columns:
                text = text + " | " + df[c].map(lambda v: norm(", ".join(map(str, v))
                                                               if hasattr(v, "__iter__") and not isinstance(v, str)
                                                               else str(v)))
        t0 = time.time()
        ns["build_smart_index"](kind, df)
        print(f"\n{'=' * 96}\n  {kind.upper()}  ({len(df):,} rows; index built in {time.time() - t0:.1f}s)\n{'=' * 96}")
        print(f"  {'query':<32}{'old':>5}{'new':>5}   top result (new)")
        won = lost = 0
        for q, exp, who in cases:
            e = norm(exp)
            in_cat = text.str.contains(e, regex=False).any()
            ranks = []
            for fn in (lambda: old_fn(q, df, old_idx, 5), lambda: ns["smart_search"](kind, q, df, 5)):
                try:
                    res = fn()
                except Exception as ex:
                    res = df.iloc[0:0]
                    print(f"    ({q}: {type(ex).__name__}: {ex})")
                hit = "-"
                for k, (_, r) in enumerate(res.iterrows(), 1):
                    if e in text.iloc[r.name]:
                        hit = str(k)
                        break
                ranks.append((hit, res))
            (ho, _), (hn, rn) = ranks
            top = ""
            if len(rn):
                r0 = rn.iloc[0]
                y = r0.get(YEAR[kind])
                top = f"{str(r0[tcol])[:40]}{f' ({int(y)})' if pd.notna(y) else ''}"
            flag = "" if in_cat else "   NOT IN CATALOGUE"
            if in_cat and hn != "-" and ho == "-":
                won += 1
            if in_cat and hn == "-" and ho != "-":
                lost += 1
            print(f"  {q[:31]:<32}{ho:>5}{hn:>5}   {top}{flag}" + (f"  [{who}]" if who else ""))
        t1 = time.time()
        for q, _, _ in cases:
            ns["smart_search"](kind, q, df, 12)
        print(f"  new finds {won} the old missed; old finds {lost} the new misses. "
              f"{(time.time() - t1) / len(cases) * 1000:.0f} ms per query")
    print("\nDone. Nothing was written.")


if __name__ == "__main__":
    main()
