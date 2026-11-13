"""
fix_book_award_ids.py -- trophies + award bonus for books whose id is not a number.

FOUND (build_book_awards.py on hc4, Oct 30)
    WARNING: 492 rows have a non-numeric book_id
The Google-only award books from the November merge have no Hardcover id, so
their book_id is a string. The award lookup did awards.get(int(book_id)): for
those books int() fails and they silently got no trophy and no bonus.

THE FIX (hf-space/app.py)
  * book_award_summaries keys numeric ids as int (as before) and the rest as str
  * award_bonus and award_badge look up int first, then str -- films and TV
    (always numeric TMDB ids) behave exactly as before

USAGE (repo root):
    python fix_book_award_ids.py            # dry run
    python fix_book_award_ids.py --write    # edits ..\\hf-space\\app.py, keeps app.py.bak6
"""
import shutil
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parent.parent / "hf-space"
APP = Path(sys.argv[sys.argv.index("--app") + 1]) if "--app" in sys.argv else SPACE / "app.py"

LOOKUP = '''def _award_lookup(awards, tid):
    """int key first (TMDB ids, Hardcover ids), then str (Google-only books)."""
    try:
        a = awards.get(int(tid))
    except (TypeError, ValueError):
        a = None
    return a if a is not None else awards.get(str(tid))


def award_bonus(awards, tid, win, nom):'''

EDITS = [
    ("lookup helper", "def award_bonus(awards, tid, win, nom):", LOOKUP),
    ("award_bonus uses it",
     '''    if not awards or not (win or nom):
        return 0.0
    try:
        a = awards.get(int(tid))
    except (TypeError, ValueError):
        return 0.0
''',
     '''    if not awards or not (win or nom):
        return 0.0
    a = _award_lookup(awards, tid)
'''),
    ("award_badge uses it",
     '''    if not awards:
        return ""
    try:
        a = awards.get(int(tid))
    except (TypeError, ValueError):
        return ""
''',
     '''    if not awards:
        return ""
    a = _award_lookup(awards, tid)
'''),
    ("summaries keep string ids",
     '''    adf["_id"] = pd.to_numeric(adf["book_id"], errors="coerce")
    adf = adf.dropna(subset=["_id"])
    for bid, g in adf.groupby("_id"):''',
     '''    adf["_id"] = adf["book_id"].astype(str)
    for bid, g in adf.groupby("_id"):'''),
    ("summaries key",
     '''        out[int(bid)] = {"major": major, "wins": len(won), "noms": len(won) + len(nom),''',
     '''        out[int(bid) if bid.isdigit() else bid] = {
            "major": major, "wins": len(won), "noms": len(won) + len(nom),'''),
]


def main():
    write = "--write" in sys.argv
    src = APP.read_text(encoding="utf-8")
    if "def _award_lookup(" in src:
        sys.exit("app.py already has this fix -- nothing to do")
    bad = []
    for name, old, _ in EDITS:
        n = src.count(old)
        print(f"  {'ok ' if n == 1 else 'BAD'}  {name:<26} matches {n}")
        if n != 1:
            bad.append(name)
    if bad:
        sys.exit("\nnot written. Send me the current app.py.")
    new = src
    for _, old, rep in EDITS:
        new = new.replace(old, rep, 1)
    compile(new, str(APP), "exec")
    if not write:
        print("\ndry run OK. Re-run with --write to apply.")
        return
    shutil.copy2(APP, APP.with_name("app.py.bak6"))
    APP.write_text(new, encoding="utf-8")
    print(f"\nwrote {APP} (backup app.py.bak6)")


if __name__ == "__main__":
    main()
