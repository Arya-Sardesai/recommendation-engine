"""
add_pin_board.py -- replace the "Focus on" dropdown with pins you place on books.

WHAT IT LOOKS LIKE
  * Next to "55 books rated": a small tray of five brass pins. A pin you have
    placed leaves an empty hole in the tray, so the tray is also the counter.
  * Every book you rated 4 or 5 has a faint pin outline on its row. Hover and
    it lifts and turns brass; click and it is placed on the book.
  * A pinned book moves to the top of the list with a brass edge and a
    "PINNED 1" tag (the number is its turn in the list). Click its pin to take
    it back.
  * The dropdown above "For you" is gone; a one-line "Focused on ..." replaces it.

NOT DRAG-AND-DROP, ON PURPOSE. Streamlit redraws the page from Python on every
interaction and has no drag events; real dragging needs a custom JavaScript
component in an iframe, which could not reach the list rows it would drop on.
Click-to-place keeps the pick-up-and-place feel and works on a phone. True
dragging belongs to the Supabase site rebuild.

The ranking is untouched: same book_pins list, same recommend_books(pin=...).
The pins are drawn in CSS (no emoji) in the app's brass, and the only motion
is the hover lift (the app avoids entrance animations: Streamlit would replay them
on every click).

USAGE (repo root; needs add_book_pins.py already applied):
    python add_pin_board.py            # dry run
    python add_pin_board.py --write    # edits ..\\hf-space\\app.py, keeps app.py.bak_pinboard
"""
import shutil
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parent.parent / "hf-space"
APP = Path(sys.argv[sys.argv.index("--app") + 1]) if "--app" in sys.argv else SPACE / "app.py"

_SVG = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 14 19'%3E{}%3C/svg%3E"
PIN_BRASS = _SVG.format(
    "%3Cpath d='M7 9.5v8.3' stroke='%238f8576' stroke-width='1.3' stroke-linecap='round'/%3E"
    "%3Ccircle cx='7' cy='5.4' r='4.6' fill='%23c9a86a'/%3E"
    "%3Ccircle cx='5.5' cy='4' r='1.3' fill='%23f6e7c3' opacity='.75'/%3E")
PIN_GHOST = _SVG.format(
    "%3Cpath d='M7 9.5v8.3' stroke='%237d7468' stroke-width='1.2' stroke-linecap='round'/%3E"
    "%3Ccircle cx='7' cy='5.4' r='4' fill='none' stroke='%237d7468' stroke-width='1.2'/%3E")
PIN_HOLE = _SVG.format(
    "%3Ccircle cx='7' cy='9.5' r='2.1' fill='%2314110f' stroke='%234a4136' stroke-width='1'/%3E")

CSS_ANCHOR = "    hr.row-div { margin: 6px 0 12px; border: none; border-top: 1px solid var(--border); }\n"
CSS = CSS_ANCHOR + f'''
    /* ---------- pins ("Focus on", Nov 11) ----------
       A brass map pin drawn in CSS. Unplaced = a faint outline that lifts and
       turns brass on hover (picking it up); placed = solid brass, tilted.
       The tray by the heading is the counter:
       a placed pin leaves a hole. */
    .pin-head {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin: 2px 0 8px; }}
    .pin-head b {{ color: var(--text); font-weight: 600; }}
    .pin-tray {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px 3px;
                border: 1px solid var(--border); border-radius: 999px; background: var(--surface-2); }}
    .pin-hint {{ color: var(--text-3); font-size: 0.78rem; }}
    .pin-ico {{ display: inline-block; width: 13px; height: 18px; flex-shrink: 0;
               background: center / contain no-repeat url("{PIN_BRASS}"); transform: rotate(-14deg); }}
    .pin-ico.used {{ background-image: url("{PIN_HOLE}"); transform: none; }}
    /* The app's general button rules repaint background, border and opacity
       on hover, press and disabled, at higher specificity than a bare key
       selector -- which wiped the pin. These go through .stButton to outrank
       them, and every state restates the pin.
       No entrance animation, by the rule further down: Streamlit rebuilds the
       DOM on each rerun, so a drop-in would replay on every click. The motion
       is the hover lift only. */
    [class*="st-key-b_pin_"] .stButton button,
    [class*="st-key-b_pin_"] .stButton button:hover:not(:disabled),
    [class*="st-key-b_pin_"] .stButton button:active:not(:disabled),
    [class*="st-key-b_pin_"] .stButton button:focus:not(:disabled),
    [class*="st-key-b_pin_"] .stButton button:disabled {{
        width: 36px !important; min-height: 36px !important; padding: 0 !important;
        border: 1px solid transparent !important; box-shadow: none !important;
        background: transparent center / 17px 23px no-repeat !important;
        transition: transform var(--t), opacity var(--t), filter var(--t) !important; }}
    [class*="st-key-b_pin_"] .stButton button * {{ font-size: 0 !important; color: transparent !important; }}
    [class*="st-key-b_pin_off_"] .stButton button,
    [class*="st-key-b_pin_off_"] .stButton button:active:not(:disabled),
    [class*="st-key-b_pin_off_"] .stButton button:focus:not(:disabled),
    [class*="st-key-b_pin_off_"] .stButton button:disabled {{
        background-image: url("{PIN_GHOST}") !important; opacity: 0.75 !important; }}
    [class*="st-key-b_pin_off_"] .stButton button:hover:not(:disabled) {{
        background-image: url("{PIN_BRASS}") !important; opacity: 1 !important;
        transform: translateY(-4px) rotate(-14deg); }}
    [class*="st-key-b_pin_off_"] .stButton button:disabled {{ opacity: 0.22 !important; }}
    [class*="st-key-b_pin_on_"] .stButton button,
    [class*="st-key-b_pin_on_"] .stButton button:active:not(:disabled),
    [class*="st-key-b_pin_on_"] .stButton button:focus:not(:disabled) {{
        background-image: url("{PIN_BRASS}") !important; transform: rotate(-14deg); }}
    [class*="st-key-b_pin_on_"] .stButton button:hover:not(:disabled) {{
        background-image: url("{PIN_BRASS}") !important;
        transform: translateY(-4px) rotate(-26deg); filter: brightness(1.15); }}
    /* Phones: Streamlit stacks columns, which put the pin and the X on their
       own lines under each book. Keep each rated row together. The :not()
       limits this to the row itself, not the page columns that contain it. */
    @media (max-width: 640px) {{
        [data-testid="stHorizontalBlock"]:has([class*="st-key-b_rm_"]):not(:has([data-testid="stHorizontalBlock"])) {{
            flex-wrap: nowrap !important; align-items: flex-start !important; gap: 4px !important; }}
        [data-testid="stHorizontalBlock"]:has([class*="st-key-b_rm_"]):not(:has([data-testid="stHorizontalBlock"])) > [data-testid="stColumn"] {{
            min-width: 0 !important; width: auto !important; flex: 0 0 38px !important; }}
        /* display: the app hides the last column of every 3+ column row on
           phones (the pager's spacer). Here the last column is the X. */
        [data-testid="stHorizontalBlock"]:has([class*="st-key-b_rm_"]):has(> [data-testid="stColumn"]:nth-child(3)):not(:has([data-testid="stHorizontalBlock"])) > [data-testid="stColumn"]:last-child {{
            display: block !important; flex: 0 0 46px !important; }}
        [data-testid="stHorizontalBlock"]:has([class*="st-key-b_rm_"]):not(:has([data-testid="stHorizontalBlock"])) > [data-testid="stColumn"]:first-child {{
            flex: 1 1 0 !important; }}
    }}
    .item-card.is-pinned {{ border-color: rgba(201,168,106,0.5);
                           box-shadow: inset 3px 0 0 var(--brass), var(--shadow); }}
    .pin-tag {{ display: inline-block; margin-left: 8px; padding: 1px 7px; border-radius: 999px;
               border: 1px solid rgba(201,168,106,0.45); color: var(--brass);
               font-size: 0.66rem; letter-spacing: 0.07em; text-transform: uppercase; vertical-align: 1px; }}
    .pin-focus {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
                 color: var(--text-2); font-size: 0.85rem; margin: 0 0 12px; }}
    .pin-focus b {{ color: var(--text); font-weight: 600; }}
'''

HELPERS_OLD = '''def _b_pins_changed():
    sel = [str(x) for x in st.session_state.get("b_pins_sel", [])]
    st.session_state.book_pins = sel
    st.session_state["_b_pins_src"] = sel
'''
HELPERS_NEW = '''def b_toggle_pin(book_id):
    """Place a pin on a rated book, or take it back. A new pin goes to the end:
    pins lead the list in the order they were placed."""
    bid = str(book_id)
    pins = [str(p) for p in st.session_state.get("book_pins", [])]
    if bid in pins:
        pins.remove(bid)
    elif len(_book_pins()) < BOOK_MAX_PINS:
        pins.append(bid)
    st.session_state.book_pins = pins


def pin_tray_html(n_books, placed):
    """The heading for the rated list with the tray of pins beside it."""
    left = BOOK_MAX_PINS - placed
    slots = "".join(f"<span class='pin-ico{'' if i < left else ' used'}'></span>"
                    for i in range(BOOK_MAX_PINS))
    if placed == 0:
        hint = "Place a pin on a book to steer your picks"
    elif left == 0:
        hint = "All pins placed"
    else:
        hint = f"{left} pin{'s' if left != 1 else ''} left"
    return (f"<div class='pin-head'><b>{n_books} book{'s' if n_books != 1 else ''} rated</b>"
            f"<span class='pin-tray' title='Pins: {placed} placed, {left} left'>{slots}</span>"
            f"<span class='pin-hint'>{hint}</span></div>")
'''

LIST_OLD = '''            st.markdown(f"**{nb} book{'s' if nb != 1 else ''} rated:**")
            if nb < 3:
                st.caption("Add a few more for noticeably better recommendations.")
            for r in rated_list_page(st.session_state.ratings, "b"):
                y1, y2 = st.columns([5, 1])
                with y1:
                    _im, _yr = rated_art("book", r["book_id"])
                    st.markdown(f"<div class='item-card wl-row'>{_im}<div>"
                                f"<span class='item-title'>{r['matched_title']}</span>{_yr}<br>"
                                f"<span class='item-sub'>{r['matched_author']}</span> &middot; "
                                f"<span style='color:#c9a86a'>{int(r['rating'])}/5</span></div></div>", unsafe_allow_html=True)
                with y2:
                    st.button("X", key=f"b_rm_{r['book_id']}", on_click=b_remove, args=(r["book_id"],))
'''
LIST_NEW = '''            # PIN BOARD (Nov 11). The tray sits beside the count; pinned books
            # lead the list (always visible, whatever page or sort is active)
            # and every book rated 3.5+ carries a pin to place.
            _pins = _book_pins()
            _pin_no = {p: i + 1 for i, p in enumerate(_pins)}
            _pins_left = BOOK_MAX_PINS - len(_pins)
            st.markdown(pin_tray_html(nb, len(_pins)), unsafe_allow_html=True)
            if nb < 3:
                st.caption("Add a few more for noticeably better recommendations.")
            _by_id = {str(r["book_id"]): r for r in st.session_state.ratings}
            _rest = [r for r in st.session_state.ratings if str(r["book_id"]) not in _pin_no]
            _rows = rated_list_page(_rest, "b") if _rest else []
            for r in [_by_id[p] for p in _pins] + _rows:
                _bid = str(r["book_id"])
                _on = _bid in _pin_no
                y1, yp, y2 = st.columns([5, 0.8, 0.8])
                with y1:
                    _im, _yr = rated_art("book", r["book_id"])
                    _tag = f"<span class='pin-tag'>Pinned {_pin_no[_bid]}</span>" if _on else ""
                    st.markdown(f"<div class='item-card wl-row{' is-pinned' if _on else ''}'>{_im}<div>"
                                f"<span class='item-title'>{r['matched_title']}</span>{_yr}<br>"
                                f"<span class='item-sub'>{r['matched_author']}</span> &middot; "
                                f"<span style='color:#c9a86a'>{int(r['rating'])}/5</span>{_tag}</div></div>", unsafe_allow_html=True)
                with yp:
                    if _on:
                        st.button("Unpin", key=f"b_pin_on_{r['book_id']}", on_click=b_toggle_pin,
                                  args=(r["book_id"],), help="Take this pin back")
                    elif float(r["rating"]) >= 3.5:
                        st.button("Pin", key=f"b_pin_off_{r['book_id']}", on_click=b_toggle_pin,
                                  args=(r["book_id"],), disabled=_pins_left <= 0,
                                  help=("Pin it: picks from this book come first" if _pins_left > 0
                                        else "All 5 pins are placed. Take one back first."))
                with y2:
                    st.button("X", key=f"b_rm_{r['book_id']}", on_click=b_remove, args=(r["book_id"],))
'''

PICKER_START = "                # FOCUS ON (Nov 10): pinned books lead the round-robin.\n"
PICKER_END = "                               on_change=_b_pins_changed)\n"
PICKER_NEW = '''                # FOCUS ON: pins are placed on the rated list (left column);
                # this line only says what the list is leaning on.
                _pins = _book_pins()
                if _pins:
                    _pt = {str(r["book_id"]): str(r.get("matched_title", "")) for r in st.session_state.ratings}
                    _names = " &middot; ".join(
                        "<b>" + _pt.get(p, "").replace("&", "&amp;").replace("<", "&lt;") + "</b>" for p in _pins)
                    st.markdown(f"<div class='pin-focus'><span class='pin-ico'></span>"
                                f"<span>Focused on {_names}</span></div>", unsafe_allow_html=True)
'''


def main():
    write = "--write" in sys.argv
    src = APP.read_text(encoding="utf-8")
    if "def b_toggle_pin(" in src:
        sys.exit("app.py already has the pin board -- nothing to do")
    if "def _book_pins(" not in src:
        sys.exit("apply add_book_pins.py first -- this builds on it")
    checks = [("styles", CSS_ANCHOR), ("helpers", HELPERS_OLD), ("rated list", LIST_OLD),
              ("dropdown start", PICKER_START), ("dropdown end", PICKER_END)]
    bad = []
    for name, old in checks:
        n = src.count(old)
        print(f"  {'ok ' if n == 1 else 'BAD'}  {name:<16} matches {n}")
        if n != 1:
            bad.append(name)
    if bad:
        sys.exit("\nnot written. Send me the current app.py.")
    new = src.replace(CSS_ANCHOR, CSS, 1).replace(HELPERS_OLD, HELPERS_NEW, 1).replace(LIST_OLD, LIST_NEW, 1)
    a = new.index(PICKER_START)
    b = new.index(PICKER_END) + len(PICKER_END)
    new = new[:a] + PICKER_NEW + new[b:]
    compile(new, str(APP), "exec")
    if not write:
        print("\ndry run OK. Re-run with --write to apply.")
        return
    shutil.copy2(APP, APP.with_name("app.py.bak_pinboard"))
    APP.write_text(new, encoding="utf-8")
    print(f"\nwrote {APP} (backup app.py.bak_pinboard)")


if __name__ == "__main__":
    main()
