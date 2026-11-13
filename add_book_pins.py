"""
add_book_pins.py -- "Focus on": pin up to 5 of your books to steer the Books list.

THE FEATURE
A picker above the Books "For you" list: choose up to 5 books you rated 3.5+.
Those become the FIRST anchors in the round-robin, in the order you picked
them, so ~3 picks each come from them; the remaining slots fill from the
rest of the profile exactly as before.

WHAT IT DOES NOT CHANGE
Scoring. Every candidate is still scored against the whole profile: dislikes,
"Not interested", tags, cross-pull from other anchors. Pins only change whose
turn comes first. With nothing pinned the list is byte-for-byte today's, so
the goodbooks numbers and every sweep stay valid.

THE EDITS (hf-space/app.py)
  1. recommend_books(..., pin=None): after the diversity ordering, pinned
     anchors are moved to the front (ids compared as strings)
  2. LS_KEYS["book_pins"] -> browser storage + backup JSON, like ratings
  3. session default for book_pins
  4. import_payload: lists of plain ids are kept for *_skipped and book_pins.
     ALSO FIXES AN EXISTING BUG: import kept only dicts, so restoring a backup
     silently dropped every "Not interested" (skips are stored as bare ids).
  5. Clear all book ratings also clears pins
  6. _book_pins() / _b_pins_changed() helpers
  7. the picker + pin= on the For you call, and pin= in the export fill, so
     the export shows the list the user actually saw
  8. APP_VERSION 2026-11-10

USAGE (repo root):
    python add_book_pins.py            # dry run: every edit must match once
    python add_book_pins.py --write    # edits ..\\hf-space\\app.py, keeps app.py.bak_pins
LOCAL ONLY until the end-of-week push. Test: streamlit run ..\\hf-space\\app.py
"""
import shutil
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parent.parent / "hf-space"
APP = Path(sys.argv[sys.argv.index("--app") + 1]) if "--app" in sys.argv else SPACE / "app.py"

PIN_BLOCK_OLD = '''        anchor_w01 = anchor_w01[_order]

    _anchor_damp = np.clip(anchor_vecs @ anchor_vecs.T, 0, None) ** 2'''

PIN_BLOCK_NEW = '''        anchor_w01 = anchor_w01[_order]

    # PINNED ANCHORS (Nov 10, "Focus on"). Only the first ~7 anchors ever reach
    # a 20-book list (3 picks each, round-robin), and which 7 depends on the
    # diversity ordering above -- so a book the reader cares about could sit at
    # anchor #25 forever. Pinned books jump to the front in the order picked;
    # the rest keep their diversity order. Scoring is untouched: this changes
    # whose turn comes first, nothing else. pin=None is the old behaviour.
    if pin:
        _bids = [str(r.get("book_id")) for r in liked]
        _first = list(dict.fromkeys(_bids.index(str(p)) for p in pin if str(p) in _bids))
        if _first:
            _o = _first + [i for i in range(len(liked)) if i not in set(_first)]
            liked = [liked[i] for i in _o]
            anchor_vecs = anchor_vecs[_o]
            anchor_w01 = anchor_w01[_o]

    _anchor_damp = np.clip(anchor_vecs @ anchor_vecs.T, 0, None) ** 2'''

HELPERS = '''def b_clear():
    st.session_state.ratings = []
    st.session_state.skipped = []
    st.session_state.book_pins = []


BOOK_MAX_PINS = 5


def _book_pins():
    """Pinned ids still valid as anchors (rated 3.5+), as strings, max 5.
    Stale pins (book removed or re-rated lower) are ignored, not deleted, so
    raising the rating again brings the pin back."""
    liked = {str(r["book_id"]) for r in st.session_state.get("ratings", [])
             if float(r.get("rating") or 0) >= 3.5}
    return [str(p) for p in st.session_state.get("book_pins", []) if str(p) in liked][:BOOK_MAX_PINS]


def _b_pins_changed():
    sel = [str(x) for x in st.session_state.get("b_pins_sel", [])]
    st.session_state.book_pins = sel
    st.session_state["_b_pins_src"] = sel
'''

FORYOU_OLD = '''                recs, tags = _rec_cached("b_foryou", recommend_books, st.session_state.ratings, b_df, b_emb, b_index,
                                             tags_df=b_tags, n=20, skip_ids=st.session_state.skipped,
                                             forms=b_forms, awards=b_awards)'''

FORYOU_NEW = '''                # FOCUS ON (Nov 10): pinned books lead the round-robin.
                _liked_opts = sorted((r for r in st.session_state.ratings if float(r["rating"]) >= 3.5),
                                     key=lambda r: (-float(r["rating"]), str(r.get("matched_title", ""))))
                _opt_ids = [str(r["book_id"]) for r in _liked_opts]
                _opt_title = {str(r["book_id"]): str(r.get("matched_title", "")) for r in _liked_opts}
                _pins = _book_pins()
                # Re-seed the widget when pins change from OUTSIDE it (browser
                # storage arriving late, a restored backup, Clear all); a change
                # made in the widget itself updates _b_pins_src in its callback.
                if st.session_state.get("_b_pins_src") != _pins:
                    st.session_state["b_pins_sel"] = list(_pins)
                    st.session_state["_b_pins_src"] = list(_pins)
                st.multiselect("Focus on", _opt_ids, key="b_pins_sel", max_selections=BOOK_MAX_PINS,
                               format_func=lambda i: _opt_title.get(i, i),
                               placeholder=f"Pick up to {BOOK_MAX_PINS} of your books to steer this list",
                               help="Picks from these books come first, in the order you choose. "
                                    "Your whole profile still shapes every pick.",
                               on_change=_b_pins_changed)
                recs, tags = _rec_cached("b_foryou", recommend_books, st.session_state.ratings, b_df, b_emb, b_index,
                                             tags_df=b_tags, n=20, skip_ids=st.session_state.skipped,
                                             forms=b_forms, awards=b_awards, pin=_book_pins())'''

FILL_OLD = '''            recs, tags = _rec_cached("b_foryou", recommend_books, st.session_state.ratings, b_df, b_emb, b_index,
                                     tags_df=b_tags, n=20, skip_ids=st.session_state.skipped,
                                     forms=b_forms, awards=b_awards)'''

EDITS = [
    ("ranker: pin argument", "untagged_anchor_tags=BOOK_UNTAGGED_ANCHOR_TAGS):",
     "untagged_anchor_tags=BOOK_UNTAGGED_ANCHOR_TAGS, pin=None):"),
    ("LS_KEYS book_pins", '    "tv_progress": "re_tv_progress",\n',
     '    "tv_progress": "re_tv_progress",\n'
     '    # Focus on (Nov 10): pinned book ids, see recommend_books(pin=).\n'
     '    "book_pins": "re_books_pins",\n'),
    ("session default", '           "tv_progress"):', '           "tv_progress", "book_pins"):'),
    ("import keeps plain ids",
     "        items = [r for r in items if isinstance(r, dict)]\n",
     "        if ss_key.endswith(\"skipped\") or ss_key == \"book_pins\":\n"
     "            # bare ids, not dicts -- the dict-only filter used to drop every\n"
     "            # \"Not interested\" on restore\n"
     "            items = [r for r in items if isinstance(r, (str, int, float)) and not isinstance(r, bool)]\n"
     "        else:\n"
     "            items = [r for r in items if isinstance(r, dict)]\n"),
    ("clear + helpers", "def b_clear():\n    st.session_state.ratings = []\n    st.session_state.skipped = []\n",
     HELPERS),
    ("For you picker", FORYOU_OLD, FORYOU_NEW),
    ("export fill uses pins", FILL_OLD, FILL_OLD[:-1] + ", pin=_book_pins())"),
    ("version", 'APP_VERSION = "2026-11-09"', 'APP_VERSION = "2026-11-10"'),
]


def main():
    write = "--write" in sys.argv
    src = APP.read_text(encoding="utf-8")
    if "def _book_pins(" in src:
        sys.exit("app.py already has pins -- nothing to do")

    # The diversity block exists in recommend_movies/tv too: edit only the copy
    # inside recommend_books.
    start = src.find("def recommend_books(")
    end = src.find("\ndef ", start + 10)
    body = src[start:end]
    bad = []
    n = body.count(PIN_BLOCK_OLD)
    print(f"  {'ok ' if n == 1 else 'BAD'}  {'ranker: pin reorder':<26} matches {n} (inside recommend_books)")
    if n != 1:
        bad.append("pin reorder")
    for name, old, _ in EDITS:
        n = src.count(old)
        print(f"  {'ok ' if n == 1 else 'BAD'}  {name:<26} matches {n}")
        if n != 1:
            bad.append(name)
    if bad:
        sys.exit("\nnot written. Send me the current app.py.")

    new = src[:start] + body.replace(PIN_BLOCK_OLD, PIN_BLOCK_NEW, 1) + src[end:]
    for _, old, rep in EDITS:
        new = new.replace(old, rep, 1)
    compile(new, str(APP), "exec")
    if not write:
        print("\ndry run OK. Re-run with --write to apply.")
        return
    shutil.copy2(APP, APP.with_name("app.py.bak_pins"))
    APP.write_text(new, encoding="utf-8")
    print(f"\nwrote {APP} (backup app.py.bak_pins)")


if __name__ == "__main__":
    main()
