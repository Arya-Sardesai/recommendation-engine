"""
add_continue_watching.py -- season tracking on the TV tab ("Continue watching").

WHAT IT ADDS (hf-space/app.py)
A "Continue watching" panel at the top of the TV tab's right column:
  * pick any show you've rated or saved -> it joins your backlog
  * each show is a card: poster, "Watched S1-S2 · S3 next", and a segmented
    bar with one segment per season (watched = brass)
  * one tap: "Watched S3" ticks the next season; ticking the last one moves the
    show to Finished
  * "Edit seasons" opens season pills (S1 ... Sn) to tick any combination
  * "Drop" takes a show you've gone off out of the backlog (restorable)
  * NEW SEASON: when the catalogue's season count grows past what you'd
    finished, the show comes back with a "New season" badge
  * finished + dropped shows sit in one collapsed list with Restore / Remove

DATA
One new localStorage list, tv_progress (key re_tv_progress), saved, restored,
backed up and exported exactly like the watchlist. Each entry:
    {"tv_id", "watched": [1, 2], "known_total": 3, "dropped": false,
     "rev": 0, "updated": "2026-10-30T..."}
Season counts come from number_of_seasons in the TV catalogue -- no new data,
no API calls. They are as fresh as the last quarterly refresh.

Nothing in the rankers changes. Every edit must match exactly once or
nothing is written.

USAGE (repo root):
    python add_continue_watching.py            # dry run
    python add_continue_watching.py --write    # edits ..\\hf-space\\app.py, keeps app.py.bak5
"""
import shutil
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parent.parent / "hf-space"
APP = Path(sys.argv[sys.argv.index("--app") + 1]) if "--app" in sys.argv else SPACE / "app.py"

CSS = r'''
    /* ---------- continue watching (TV season tracker) ----------
       The bar is the at-a-glance read; editing hides behind a button so a
       backlog of ten shows stays a list, not a wall of controls. */
    .cw-head   { display: flex; align-items: baseline; gap: 10px; margin: 0.2rem 0 0.1rem; }
    .cw-head h3 { margin: 0 !important; }
    .cw-count  { color: var(--text-3); font-size: 0.8rem; }
    .tp-row    { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 12px; }
    .tp-body   { flex: 1; min-width: 0; }
    .tp-line   { color: var(--brass); font-size: 0.84rem; margin-top: 2px; }
    .tp-status { color: var(--text-3); font-size: 0.76rem; margin-top: 2px; }
    .tp-new    { display: inline-block; margin-left: 8px; padding: 1px 8px;
                 border-radius: 999px; font-size: 0.7rem; letter-spacing: 0.03em;
                 text-transform: uppercase; vertical-align: 2px;
                 color: var(--sage); background: rgba(155,191,155,0.12);
                 border: 1px solid rgba(155,191,155,0.35); }
    .tp-bar    { display: flex; gap: 3px; margin-top: 9px; }
    .tp-seg    { flex: 1; height: 5px; border-radius: 3px; background: var(--border);
                 transition: background var(--t); }
    .tp-seg.on { background: var(--brass); }
    .tp-seg.fresh { background: transparent; box-shadow: inset 0 0 0 1px var(--sage); }
    .tp-empty  { color: var(--text-2); font-size: 0.86rem; line-height: 1.5; }
    .tp-done   { color: var(--text-2); font-size: 0.86rem; }
    /* "Watched S3" is the card's one forward action: brass, not the red the
       app reserves for type="primary" (destructive). Streamlit puts the widget
       key on the container as a st-key-<key> class. */
    [class*="st-key-tp_next_"] button {
        background: rgba(201,168,106,0.14) !important; color: var(--brass) !important;
        border-color: rgba(201,168,106,0.55) !important; }
    [class*="st-key-tp_next_"] button:hover:not(:disabled) {
        background: rgba(201,168,106,0.24) !important; color: #e3c98f !important;
        border-color: var(--brass) !important; }
    /* Phones: the app hides the LAST column of any 3+ column row (that is the
       pager's spacer). Tracker rows are 3 real columns -- keep all of them, and
       let the buttons share the row. Extra :has() so this outranks that rule. */
    @media (max-width: 640px) {
      [data-testid="stHorizontalBlock"]:has([class*="st-key-tp_"]):has(> [data-testid="stColumn"]:nth-child(3))
        > [data-testid="stColumn"]:last-child { display: block !important; }
      [data-testid="stHorizontalBlock"]:has([class*="st-key-tp_"]) > [data-testid="stColumn"] {
        min-width: 0 !important; }
      [class*="st-key-tp_"] button { font-size: 14px !important; padding-left: 6px !important;
        padding-right: 6px !important; }
    }
    /* season pills: selected = brass, rest = quiet outline (best effort --
       Streamlit's pill markup; harmless if the test ids change) */
    [data-testid="stBaseButton-pillsActive"] {
        background: rgba(201,168,106,0.16) !important; color: var(--brass) !important;
        border-color: var(--brass) !important; }
    [data-testid="stBaseButton-pills"] {
        background: transparent !important; color: var(--text-2) !important;
        border-color: var(--border-lift) !important; }
'''

FUNCS = r'''


# ----- continue watching: per-season progress for TV ---------------------------
# tv_progress entries: {"tv_id", "watched": [season numbers], "known_total",
# "dropped", "rev", "updated"}. known_total is the season count when the user
# last touched the show; if the catalogue later reports more and every season up
# to known_total is watched, the show is back with a "New season" badge.
# rev is part of the pills widget key: a programmatic change (Watched S3,
# Finished, Restore) bumps it so the pills redraw from the stored state instead
# of keeping their old selection.
TP_PREVIEW = 6     # in-progress cards shown before "Show all"


@st.cache_resource
def _tv_season_map(_df):
    """tmdb_id -> (name, year, seasons, status, poster_path)."""
    out = {}
    has_status = "status" in _df.columns
    for row in _df.itertuples(index=False):
        try:
            tid = int(row.tmdb_id)
        except (TypeError, ValueError):
            continue
        n = getattr(row, "number_of_seasons", None)
        n = int(n) if n is not None and pd.notna(n) else 0
        y = getattr(row, "start_year", None)
        y = int(y) if y is not None and pd.notna(y) else None
        out[tid] = (row.name, y, n, str(getattr(row, "status", "") or "") if has_status else "",
                    getattr(row, "poster_path", None))
    return out


def _tp_now():
    return pd.Timestamp.now("UTC").isoformat(timespec="seconds")


def _tp_entry(tv_id):
    for p in st.session_state.tv_progress:
        if p["tv_id"] == tv_id:
            return p
    return None


def _tp_touch(p, total, bump=False):
    p["known_total"] = max(int(total or 0), max(p["watched"], default=0))
    p["updated"] = _tp_now()
    if bump:
        p["rev"] = int(p.get("rev", 0)) + 1


def tp_add():
    tv_id = st.session_state.get("tp_add_sel")
    st.session_state["tp_add_sel"] = None
    if tv_id is None or _tp_entry(int(tv_id)):
        return
    total = _tv_season_map(t_df).get(int(tv_id), (None, None, 0, "", None))[2]
    st.session_state.tv_progress.insert(0, {
        "tv_id": int(tv_id), "watched": [], "known_total": int(total), "dropped": False,
        "rev": 0, "updated": _tp_now()})


def tp_set(tv_id, key, total):
    p = _tp_entry(tv_id)
    if p is None:
        return
    sel = st.session_state.get(key) or []
    p["watched"] = sorted({int(str(s).lstrip("S")) for s in sel})
    _tp_touch(p, total)


def tp_next(tv_id, total):
    p = _tp_entry(tv_id)
    if p is None:
        return
    nxt = next((s for s in range(1, int(total) + 1) if s not in p["watched"]), None)
    if nxt is not None:
        p["watched"] = sorted(set(p["watched"]) | {nxt})
    _tp_touch(p, total, bump=True)


def tp_finish(tv_id, total):
    p = _tp_entry(tv_id)
    if p is not None:
        p["watched"] = list(range(1, int(total) + 1))
        _tp_touch(p, total, bump=True)


def tp_drop(tv_id, dropped=True):
    p = _tp_entry(tv_id)
    if p is not None:
        p["dropped"] = bool(dropped)
        p["rev"] = int(p.get("rev", 0)) + 1
        p["updated"] = _tp_now()


def tp_remove(tv_id):
    st.session_state.tv_progress = [p for p in st.session_state.tv_progress
                                    if p["tv_id"] != tv_id]


def _tp_state(p, total):
    """'new' (finished, then a season came out), 'done', or 'progress'."""
    w = set(p.get("watched", []))
    known = int(p.get("known_total") or 0)
    if total and all(s in w for s in range(1, total + 1)):
        return "done"
    if known and total > known and all(s in w for s in range(1, known + 1)):
        return "new"
    return "progress"


def _tp_line(watched, total, state):
    w = sorted(watched)
    if not total:
        return "Season count unknown"
    if not w:
        return f"Not started · {total} season{'s' if total != 1 else ''}"
    nxt = next((s for s in range(1, total + 1) if s not in w), None)
    if w == list(range(1, len(w) + 1)):
        seen = f"S1" if len(w) == 1 else f"S1–S{len(w)}"
        return f"Watched {seen}" + (f" · S{nxt} next" if nxt else "")
    return f"{len(w)} of {total} seasons watched" + (f" · S{nxt} next" if nxt else "")


def _tp_bar(watched, total, known):
    if not total:
        return ""
    segs = []
    for s in range(1, total + 1):
        cls = "on" if s in watched else ("fresh" if known and s > known else "")
        segs.append(f"<span class='tp-seg {cls}' title='Season {s}'></span>")
    return f"<div class='tp-bar'>{''.join(segs)}</div>"


def _tp_card(p, meta):
    name, year, total, status, poster = meta
    total = int(total or p.get("known_total") or 0)
    w = set(p.get("watched", []))
    state = _tp_state(p, total)
    tid = p["tv_id"]
    purl = poster_url(poster)
    img = (f"<img class='wl-poster' loading='lazy' src='{purl}'>" if purl
           else "<div class='wl-poster cover-blank'></div>")
    yr = f" ({year})" if year else ""
    badge = "<span class='tp-new'>New season</span>" if state == "new" else ""
    stat = {"Ended": "Ended", "Canceled": "Cancelled", "Returning Series": "Still airing",
            "In Production": "In production"}.get(status, "")
    stat_html = f"<div class='tp-status'>{stat}</div>" if stat else ""
    with st.container(border=True):
        st.markdown(
            f"<div class='tp-row'>{img}<div class='tp-body'>"
            f"<span class='item-title'>{name}</span>{yr}{badge}"
            f"<div class='tp-line'>{_tp_line(w, total, state)}</div>{stat_html}"
            f"{_tp_bar(w, total, int(p.get('known_total') or 0))}"
            f"</div></div>", unsafe_allow_html=True)
        nxt = next((s for s in range(1, total + 1) if s not in w), None)
        c1, c2, c3 = st.columns([1.3, 1.1, 0.8])
        if nxt is not None:
            c1.button(f"Watched S{nxt}", key=f"tp_next_{tid}_{p.get('rev', 0)}",
                      use_container_width=True,
                      on_click=tp_next, args=(tid, total))
        _ek = f"_tp_edit_{tid}"
        edit = st.session_state.get(_ek, False)
        c2.button("Done editing" if edit else "Edit seasons", key=f"tp_edit_{tid}",
                  use_container_width=True,
                  on_click=lambda k=_ek: st.session_state.update({k: not st.session_state.get(k, False)}))
        c3.button("Drop", key=f"tp_drop_{tid}", use_container_width=True,
                  help="Not watching this any more -- moves it out of the backlog",
                  on_click=tp_drop, args=(tid,))
        if edit and total:
            opts = [f"S{s}" for s in range(1, total + 1)]
            key = f"tp_pills_{tid}_{p.get('rev', 0)}"
            default = [f"S{s}" for s in sorted(w) if s <= total]
            if hasattr(st, "pills"):
                st.pills("Seasons watched", opts, selection_mode="multi", default=default,
                         key=key, on_change=tp_set, args=(tid, key, total),
                         label_visibility="collapsed")
            else:
                st.multiselect("Seasons watched", opts, default=default, key=key,
                               on_change=tp_set, args=(tid, key, total),
                               label_visibility="collapsed")
            st.button("Mark all watched", key=f"tp_fin_{tid}_{p.get('rev', 0)}",
                      on_click=tp_finish, args=(tid, total))


def continue_watching():
    """TV tab, right column, above the recommendations."""
    smap = _tv_season_map(t_df)
    prog = st.session_state.tv_progress
    tracked = {p["tv_id"] for p in prog}
    # Candidates: anything rated or saved that has a season count.
    cand = {}
    for r in st.session_state.tv_ratings:
        cand.setdefault(int(r["tv_id"]), None)
    for wl in st.session_state.tv_watchlist:
        cand.setdefault(int(wl["tv_id"]), None)
    options = [i for i in cand if i not in tracked and smap.get(i, (0, 0, 0))[2] >= 1]
    options.sort(key=lambda i: str(smap[i][0]).lower())

    active, shelf = [], []
    for p in prog:
        meta = smap.get(p["tv_id"])
        if meta is None:
            continue
        total = int(meta[2] or p.get("known_total") or 0)
        state = _tp_state(p, total)
        if p.get("dropped") or state == "done":
            shelf.append((p, meta, "dropped" if p.get("dropped") else "done"))
        else:
            active.append((p, meta, state))
    # new seasons first, then most recently touched
    active.sort(key=lambda x: x[0].get("updated", ""), reverse=True)
    active.sort(key=lambda x: x[2] != "new")      # stable: keeps recency within groups

    if not prog and not options:
        return
    n_new = sum(1 for a in active if a[2] == "new")
    cnt = (f"{len(active)} in progress" + (f" · {n_new} with a new season" if n_new else "")
           if active else "")
    st.markdown(f"<div class='cw-head'><h3>Continue watching</h3>"
                f"<span class='cw-count'>{cnt}</span></div>", unsafe_allow_html=True)
    if not active:
        st.markdown("<div class='tp-empty'>Finish what you started before picking something "
                    "new: add a show you're partway through and tick off seasons as you go."
                    "</div>", unsafe_allow_html=True)
    if options:
        st.selectbox("Track a show", options, index=None, key="tp_add_sel",
                     format_func=lambda i: (f"{smap[i][0]}"
                                            + (f" ({smap[i][1]})" if smap[i][1] else "")
                                            + f" · {smap[i][2]} season{'s' if smap[i][2] != 1 else ''}"),
                     placeholder="Track a show you're partway through…",
                     label_visibility="collapsed", on_change=tp_add)
    show_all = st.session_state.get("_tp_all", False)
    for p, meta, _ in (active if show_all else active[:TP_PREVIEW]):
        _tp_card(p, meta)
    if len(active) > TP_PREVIEW:
        st.button("Show fewer" if show_all else f"Show all {len(active)}", key="tp_more",
                  on_click=lambda: st.session_state.update({"_tp_all": not show_all}))
    if shelf:
        n_done = sum(1 for s in shelf if s[2] == "done")
        n_drop = len(shelf) - n_done
        label = " · ".join(b for b in [f"Finished {n_done}" if n_done else "",
                                        f"Dropped {n_drop}" if n_drop else ""] if b)
        with st.expander(label):
            for p, meta, kind in shelf:
                d1, d2, d3 = st.columns([4, 1.2, 1])
                d1.markdown(f"<div class='tp-done'>{meta[0]}"
                            f"{' (' + str(meta[1]) + ')' if meta[1] else ''} · "
                            f"{'finished' if kind == 'done' else 'dropped'}</div>",
                            unsafe_allow_html=True)
                if kind == "dropped":
                    d2.button("Restore", key=f"tp_rest_{p['tv_id']}", use_container_width=True,
                              on_click=tp_drop, args=(p["tv_id"], False))
                d3.button("Remove", key=f"tp_rm_{p['tv_id']}", use_container_width=True,
                          on_click=tp_remove, args=(p["tv_id"],))
    st.markdown("<hr class='row-div'>", unsafe_allow_html=True)
'''

EDITS = [
    ("storage key",
     '"skipped": "re_books_skip", "movie_skipped": "re_movies_skip", "tv_skipped": "re_tv_skip",\n',
     '"skipped": "re_books_skip", "movie_skipped": "re_movies_skip", "tv_skipped": "re_tv_skip",\n'
     '    # Continue watching (Oct 30): per-season progress for TV, see continue_watching().\n'
     '    "tv_progress": "re_tv_progress",\n'),
    ("session init",
     '"skipped", "movie_skipped", "tv_skipped", "shown_log", "search_misses"):',
     '"skipped", "movie_skipped", "tv_skipped", "shown_log", "search_misses",\n'
     '           "tv_progress"):'),
    ("functions",
     "def t_skip(tv_id):\n"
     "    if tv_id not in st.session_state.tv_skipped:\n"
     "        st.session_state.tv_skipped.append(tv_id)\n",
     "def t_skip(tv_id):\n"
     "    if tv_id not in st.session_state.tv_skipped:\n"
     "        st.session_state.tv_skipped.append(tv_id)\n" + FUNCS),
    ("styles",
     "    .cover-blank { border: 1px dashed #3a342c; background: var(--surface-2); box-shadow: none; }\n",
     "    .cover-blank { border: 1px dashed #3a342c; background: var(--surface-2); box-shadow: none; }\n" + CSS),
    ("panel on the TV tab",
     '    with tr:\n        st.subheader("Recommended for you")\n        if st.session_state.tv_watchlist:',
     '    with tr:\n        continue_watching()\n        st.subheader("Recommended for you")\n'
     '        if st.session_state.tv_watchlist:'),
]


def main():
    write = "--write" in sys.argv
    src = APP.read_text(encoding="utf-8")
    if "def continue_watching(" in src:
        sys.exit("app.py already has continue_watching -- nothing to do")
    bad = []
    for name, old, _ in EDITS:
        n = src.count(old)
        print(f"  {'ok ' if n == 1 else 'BAD'}  {name:<22} matches {n}")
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
    shutil.copy2(APP, APP.with_name("app.py.bak5"))
    APP.write_text(new, encoding="utf-8")
    print(f"\nwrote {APP} (backup app.py.bak5)")


if __name__ == "__main__":
    main()
