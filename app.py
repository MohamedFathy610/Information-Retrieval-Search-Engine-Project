import glob
import html
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

from search_engine import STOP_WORDS, SearchEngine, analyze, fmt, intersect_skip, skip_pointers, stem

st.set_page_config(page_title="Search Engine", page_icon="🔎", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "documents")   # <- put your .txt files here

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.block-container { padding-top: 4.6rem; max-width: 1400px; }

/* hero banner */
.hero { background: linear-gradient(120deg, #4f46e5 0%, #0ea5e9 55%, #14b8a6 100%);
        color: #fff; border-radius: 20px; padding: 1.5rem 1.8rem; margin-bottom: .9rem;
        box-shadow: 0 10px 30px rgba(79,70,229,.25); }
.hero-title { font-size: 2.2rem; font-weight: 800; letter-spacing: -.5px; margin: 0; line-height: 1.15; }
.hero-sub { margin: .35rem 0 0 0; opacity: .92; font-size: 1rem; }
.chip { display: inline-block; background: rgba(255,255,255,.2); border-radius: 999px;
        padding: .18rem .8rem; margin: .7rem .45rem 0 0; font-size: .85rem; font-weight: 600; }

/* pinned query bar */
[data-testid="stLayoutWrapper"]:has(> .st-key-search_bar),
[data-testid="stElementContainer"]:has(> .st-key-search_bar),
.st-key-search_bar { position: sticky; top: 3.5rem; z-index: 999; }
.st-key-search_bar {
    background-color: var(--st-background-color, var(--background-color, Canvas));
    padding: .75rem .9rem .5rem .9rem; border-radius: 16px;
    border: 1px solid rgba(99,102,241,.35);
    box-shadow: 0 8px 22px rgba(0,0,0,.14);
}

/* section headers */
.sec { font-size: 1.35rem; font-weight: 800; margin: 1.1rem 0 .4rem 0; }
.model-head { font-size: 1.2rem; font-weight: 800; padding: .35rem .8rem; margin: .1rem 0 .5rem 0;
              border-left: 6px solid #6366f1; background: rgba(99,102,241,.10); border-radius: 8px; }
.model-head small { font-weight: 500; opacity: .75; }
.m-bool { border-color: #6366f1; background: rgba(99,102,241,.10); }
.m-inv  { border-color: #0ea5e9; background: rgba(14,165,233,.10); }
.m-phr  { border-color: #14b8a6; background: rgba(20,184,166,.10); }
.m-sdx  { border-color: #f59e0b; background: rgba(245,158,11,.12); }
.m-q    { border-color: #ec4899; background: rgba(236,72,153,.10); }
.m-perm { border-color: #8b5cf6; background: rgba(139,92,246,.12); }
.m-kg   { border-color: #ef4444; background: rgba(239,68,68,.10); }

/* result cards */
[data-testid="stMetric"] { background: rgba(99,102,241,.08); border: 1px solid rgba(99,102,241,.25);
                           border-radius: 14px; padding: .6rem .9rem; }
[data-testid="stMetricValue"] { font-size: 1.7rem; font-weight: 800; }
[data-testid="stMetricLabel"] p { font-weight: 700; }
[data-testid="stExpander"] { border-radius: 14px; margin-bottom: .6rem; }
[data-testid="stExpander"] summary p { font-weight: 700; font-size: 1.02rem; }

/* tabs */
button[data-baseweb="tab"] { font-weight: 700; }

/* document viewer */
.docview { line-height: 1.65; white-space: normal; }
.docview mark { background: #fde047; color: #111; border-radius: 4px; padding: 0 .15rem; }

/* footer */
.app-footer { margin-top: 2.2rem; padding: 1.6rem 1.2rem; border-radius: 20px; text-align: center;
              color: #e5e7eb;
              background: linear-gradient(120deg, #1e1b4b 0%, #312e81 50%, #134e4a 100%); }
.app-footer .ft-title { font-size: 1.25rem; font-weight: 800; margin-bottom: .7rem; color: #fff; }
.app-footer .ft-chip { display: inline-block; margin: .25rem .3rem; padding: .3rem .95rem; border-radius: 999px;
                       background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.2); font-weight: 600; }
.app-footer .ft-sup { margin-top: 1rem; font-size: 1.05rem; color: #fde68a; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ corpus (loaded automatically)
@st.cache_resource
def load_engine(folder, signature):
    docs = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            docs[os.path.basename(f)] = html.unescape(fh.read())
    return SearchEngine(docs) if docs else None


os.makedirs(DOCS_DIR, exist_ok=True)
files = sorted(glob.glob(os.path.join(DOCS_DIR, "*.txt")))
signature = tuple((os.path.basename(f), os.path.getmtime(f)) for f in files)  # reload if files change
engine = load_engine(DOCS_DIR, signature)

if engine is None:
    st.error(f"No .txt files found. Put your documents in:  {DOCS_DIR}")
    st.stop()

n_tokens = sum(len(r) for r in engine.analysis.values())
st.markdown(f"""
<div class="hero">
  <div class="hero-title">🔎 Search Engine</div>
  <div class="hero-sub">Index construction · Boolean retrieval · Inverted index (with &amp; without skip pointers) · Phrase queries · Soundex</div>
  <span class="chip">📄 {len(engine.names)} documents</span>
  <span class="chip">🔤 {n_tokens:,} tokens</span>
  <span class="chip">📚 {len(engine.inverted):,} index terms</span>
</div>
""", unsafe_allow_html=True)

RENDERED = set()   # dataframe keys drawn in this run


@st.cache_data
def matrix_df(sig):
    """Term-document incidence matrix, built with numpy (uint8) so it stays small even for 1000+ documents."""
    ids = list(engine.names)
    col = {d: j for j, d in enumerate(ids)}
    terms = list(engine.inverted)
    M = np.zeros((len(terms), len(ids)), dtype=np.uint8)
    for r, t in enumerate(terms):
        for d in engine.inverted[t]:
            M[r, col[d]] = 1
    df = pd.DataFrame(M, columns=[f"D{i}" for i in ids])
    df.insert(0, "DF", M.sum(axis=1).astype(int))
    df.insert(0, "Term", terms)
    return df


def dname(i):
    return f"D{i}"


def dlist(ids):
    return ", ".join(dname(d) for d in ids) or "∅"


# ------------------------------------------------------------------ document viewer (click a row)
query_stems = set()   # filled below, used for highlighting


def highlight_html(text, stems):
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z0-9'’]+", text):
        tok = m.group().lower().replace("'", "").replace("’", "")
        out.append(html.escape(text[last:m.start()]).replace("\n", "<br>"))
        w = html.escape(m.group())
        if tok and tok not in STOP_WORDS and stem(tok) in stems:
            w = f"<mark>{w}</mark>"
        out.append(w)
        last = m.end()
    out.append(html.escape(text[last:]).replace("\n", "<br>"))
    return "".join(out)


def open_doc(doc_id):
    @st.dialog(f"📄 {dname(doc_id)} · {engine.names[doc_id]}", width="medium")
    def _show():
        c1, c2 = st.columns([3, 2])
        size = c1.radio("Window size", ["Small", "Medium", "Large", "Full"], index=1, horizontal=True)
        font = c2.slider("Text size", 12, 26, 15)
        width = {"Small": "380px", "Medium": "640px", "Large": "920px", "Full": "96vw"}[size]
        st.markdown(
            "<style>div[data-testid='stDialog'] div[role='dialog']"
            f"{{width:{width};max-width:96vw;resize:both;overflow:auto;min-width:300px;}}</style>",
            unsafe_allow_html=True)
        body = highlight_html(engine.texts[doc_id], query_stems)
        st.markdown(f'<div class="docview" style="font-size:{font}px">{body}</div>', unsafe_allow_html=True)
        st.caption("Tip: drag the bottom-right corner of this window to resize it freely."
                   + (" Words matching your query are highlighted." if query_stems else ""))
    _show()


def doc_table(ids, key, with_tokens=False):
    """Table of documents; click a row to open the file in a resizable window."""
    rows = []
    for i in ids:
        text = engine.texts[i]
        row = {"Doc": dname(i), "File": engine.names[i]}
        if with_tokens:
            row["Tokens"] = len(engine.analysis[i])
        row["Preview"] = text[:160].replace("\n", " ") + ("…" if len(text) > 160 else "")
        rows.append(row)
    ev = st.dataframe(pd.DataFrame(rows), hide_index=True, on_select="rerun",
                      selection_mode="single-row", key=f"{key}_{hash(tuple(ids))}")
    RENDERED.add(key)
    last = st.session_state.setdefault("_last_pick", {})
    sel = [r for r in ev.selection.rows if 0 <= r < len(ids)]
    if sel:
        token = (sel[0], ids[sel[0]])
        if last.get(key) != token:
            last[key] = token
            st.session_state["_open_doc"] = ids[sel[0]]
    else:
        last.pop(key, None)


def show_result(ids, key):
    if ids:
        st.success(f"Result: {fmt(ids)}  —  {len(ids)} document(s)   ·   click a row to open the file")
        doc_table(ids, key)
    else:
        st.warning("Result: ∅ — no document matches this query.")


def render_matrix(steps):
    """Boolean (incidence) matrix: one row per term / sub-expression, one column per document."""
    rows, seen = [], set()
    for s in steps:
        if s["expr"] in seen:
            continue
        seen.add(s["expr"])
        row = {"Term / expression": s["expr"], "DF": len(s["result"])}
        row.update({dname(i): int(i in s["result"]) for i in engine.names})
        rows.append(row)
    dfm = pd.DataFrame(rows)
    doc_cols = [dname(i) for i in engine.names]
    try:  # colouring needs jinja2; fall back to a plain table if it is not installed
        styler = dfm.style
        mark = getattr(styler, "map", None) or styler.applymap
        styler = mark(lambda v: "background-color: rgba(46,160,67,.35)" if v == 1 else "", subset=doc_cols)
        st.dataframe(styler, hide_index=True)
    except (AttributeError, ImportError):
        st.dataframe(dfm, hide_index=True)


def removed_note(out):
    if out.get("removed"):
        st.caption("🧹 Stop words removed from the query (exactly like in the documents): "
                   + ", ".join(f"`{w}`" for w in out["removed"]))


def tokens_table(tokens):
    st.dataframe(pd.DataFrame(tokens).rename(columns={"token": "token", "type": "type", "stem": "stem"}),
                 hide_index=True)


# ------------------------------------------------------------------ model renderers
def render_expansion(exp):
    """Show how a wildcard / dictionary word was expanded by the Permuterm or the k-gram index."""
    if exp["method"] == "permuterm":
        st.markdown(f"**Permuterm lookup for `{exp['pattern']}`** — {exp['explain']}")
        st.caption(f"{exp['n_rotations']} rotation(s) of the index start with `{exp['prefix']}`"
                   + (f" (first {len(exp['rotations'])} shown)" if exp["rotations"] else ""))
        if exp["rotations"]:
            st.dataframe(pd.DataFrame(exp["rotations"]), hide_index=True)
    else:
        st.markdown(f"**{exp['k']}-gram lookup for `{exp['pattern']}`** — the pattern is cut into {exp['k']}-grams "
                    "(`$` marks the word boundary) and the term lists of all its grams are intersected")
        st.dataframe(pd.DataFrame(exp["grams"]).rename(columns={"gram": f"{exp['k']}-gram", "terms": "terms containing it"}),
                     hide_index=True)
    removed = [t for t in exp["candidates"] if t not in exp["terms"]]
    st.write(f"Candidate terms: **{len(exp['candidates'])}** → after checking the exact pattern: **{len(exp['terms'])}**"
             + (f"  (false positives removed: {', '.join(removed[:12])}{' …' if len(removed) > 12 else ''})" if removed else ""))
    if exp["detail"]:
        st.dataframe(pd.DataFrame([{"matching term": x["term"], "documents": dlist(x["docs"])} for x in exp["detail"]]),
                     hide_index=True)
    else:
        st.write("No vocabulary term matches this pattern.")
    st.code("→ " + fmt(exp["docs"]))


def render_expansions(steps):
    for t in steps:
        if t.get("expansion"):
            with st.expander(f"Wildcard expansion of “{t['word']}” → {len(t['expansion']['terms'])} term(s)",
                             expanded=False):
                render_expansion(t["expansion"])


def run_boolean(query):
    out = engine.boolean_search(query, WC)
    st.markdown("**Step 1 · Parse the query** (operators, parentheses, terms → stop-word removal → stemming). "
                "Two terms side by side mean AND.")
    tokens_table(out["tokens"])
    removed_note(out)

    terms = [s for s in out["steps"] if s["op"] == "TERM"]
    st.markdown("**Step 2 · Take each term's row from the Boolean matrix** (1 = the document contains the term)")
    render_matrix(terms)
    render_expansions(terms)

    ops = [s for s in out["steps"] if s["op"] != "TERM"]
    st.markdown("**Step 3 · Apply the operators bitwise on those rows** (NOT → AND → OR)")
    if not ops:
        st.write("Single term: its row is the answer.")
    for n, s in enumerate(ops, 1):
        st.markdown(f"**3.{n} · {s['op']}** — `{s['expr']}`")
        st.write(s["detail"])
        st.code("→ " + fmt(s["result"]))

    st.markdown("**Step 4 · Full matrix** (terms + every intermediate result)")
    render_matrix(out["steps"])
    st.markdown("**Step 5 · Final result**")
    show_result(out["result"], "res_boolean")
    return out["result"]


def trace_expander(label, trace):
    rows = trace["rows"]
    with st.expander(f"{label} — {trace['comparisons']} comparisons, {len(rows)} steps", expanded=len(rows) <= 25):
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def run_inverted(query):
    out = engine.index_search(query, WC)
    st.markdown("**Step 1 · Parse the query** (operators, parentheses, terms → stop-word removal → stemming)")
    tokens_table(out["tokens"])
    removed_note(out)

    terms = [s for s in out["steps"] if s["op"] == "TERM"]
    st.markdown("**Step 2 · Look each term up in the Inverted Index** — with the skip pointers built on its postings list "
                "(a pointer from every ⌊√L⌋-th entry to the entry ⌊√L⌋ places ahead)")
    st.dataframe(pd.DataFrame([{
        "term": t["word"], "stem": t["stem"], "DF": len(t["postings"]),
        "postings list": dlist(t["postings"]),
        "skip every": str(t["skip_step"]) if t["skip_step"] else "— (list too short)",
        "skip pointers": " | ".join(f"{dname(a)}→{dname(b)}" for a, b in t["skips"]) or "—"} for t in terms]),
        hide_index=True)
    render_expansions(terms)

    ops = [s for s in out["steps"] if s["op"] != "TERM"]
    st.markdown("**Step 3 · Merge the postings lists, operator by operator** — AND is shown "
                "**without** and **with** skip pointers (you choose which list gets the pointers)")
    tot_plain = tot_steps = tot_skip = 0
    if not ops:
        st.write("Single term: its postings list is the answer.")
    for n, s in enumerate(ops, 1):
        st.markdown(f"**3.{n} · {s['op']}** — `{s['expr']}`")
        st.write(s["detail"])
        if s["op"].startswith("AND"):
            left, right = s["left"], s["right"]
            o1, o2 = st.columns([3.2, 1.4])
            side_label = o1.radio("Apply skip pointers to", ["Both lists", "Left list", "Right list", "Longer list"],
                                  horizontal=True, key=f"skipside_{n}_{s['expr']}")
            dist = o2.number_input("Skip distance (0 = ⌊√L⌋)", min_value=0, max_value=60, value=0, step=1,
                                   key=f"skipdist_{n}_{s['expr']}")
            side = {"Both lists": "both", "Left list": "left", "Right list": "right", "Longer list": "longer"}[side_label]
            p = s["plain"]
            k = intersect_skip(left, right, side, int(dist))
            tot_plain += p["comparisons"]
            tot_steps += k["merge_steps"]
            tot_skip += k["comparisons"]
            st.caption(f"Left list: {len(left)} entries · right list: {len(right)} entries · "
                       f"skip distance used: left {k['skip_steps'][0] or '—'}, right {k['skip_steps'][1] or '—'} · "
                       f"entries jumped over: {k['entries_skipped']}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Without skip pointers", p["comparisons"], help="one comparison per merge step")
            m2.metric("With skip — postings visited", k["merge_steps"], delta=k["merge_steps"] - p["comparisons"],
                      delta_color="inverse", help="merge steps: entries compared in the main loop (this is what skipping saves)")
            m3.metric("With skip — skip tests", k["skip_tests"],
                      help="comparisons with a skip pointer's target; the target entry is not visited")
            m4.metric("With skip — total", k["comparisons"], delta=k["comparisons"] - p["comparisons"],
                      delta_color="inverse", help="merge steps + skip tests")
            trace_expander("Merge WITHOUT skip pointers", p)
            trace_expander("Merge WITH skip pointers", k)
        elif s["op"].startswith("OR"):
            st.caption("A union must output every entry of both lists, so skip pointers cannot help here.")
            trace_expander("Union merge", s["union"])
        st.code("→ " + fmt(s["result"]))
    if tot_plain:
        st.info(f"All AND merges together — without skip pointers: **{tot_plain}** comparisons · with skip pointers: "
                f"**{tot_steps}** postings visited + **{tot_skip - tot_steps}** skip tests = **{tot_skip}** total. "
                "Skip pointers always reduce the postings visited, but every skip test is an extra comparison: they pay off "
                "on long lists, especially when one list is much longer than the other (try “Longer list”, or change the "
                "skip distance). On very short lists the tests can cost more than they save. The result is identical.")
    st.markdown("**Step 4 · Final result**")
    show_result(out["result"], "res_inverted")
    return out["result"]


def run_phrase(query):
    out = engine.phrase_search(query)
    if out["cleaned"] != query.strip():
        st.caption(f"Operators / parentheses / quotes were ignored → phrase used: `{out['cleaned']}`")
    st.markdown("**Step 1 · Process the query** (tokenize → remove stop words → stem). Stop words are removed exactly like "
                "in the documents; the remaining words get consecutive positions, so the phrase means "
                "“these words next to each other once stop words are gone”.")
    st.dataframe(pd.DataFrame([{"pos": r["pos"], "token": r["token"],
                                "stop word?": "yes (removed)" if r["stop"] else "no",
                                "stem": r["stem"] or "—",
                                "position in index": "—" if r["ipos"] is None else str(r["ipos"])}
                               for r in out["query_rows"]]), hide_index=True)
    st.markdown("**Step 2 · Fetch each term's postings from the Positional Index**")
    st.dataframe(pd.DataFrame([{
        "term (stem)": t["term"], "offset in phrase": t["offset"],
        "positional postings": " | ".join(f"{dname(d)}: {p}" for d, p in t["postings"].items()) or "∅"}
        for t in out["terms"]]), hide_index=True)
    st.markdown("**Step 3 · Intersect the document lists** (documents containing ALL the terms)")
    st.code("→ " + fmt(out["candidates"]))
    st.markdown("**Step 4 · Positional check** — term *i* must appear at `start + offset`")
    if not out["checks"]:
        st.write("No candidate documents to check.")
    for c in out["checks"]:
        if c["starts"]:
            st.write(f"✅ {dname(c['doc'])}: phrase found, starting at position(s) {c['starts']}")
        else:
            st.write(f"❌ {dname(c['doc'])}: all terms occur, but never in the required order/adjacency")
    st.markdown("**Step 5 · Final result**")
    show_result(out["result"], "res_phrase")
    return out["result"]


def run_soundex(query):
    out = engine.soundex_search(query)
    st.markdown("**Step 1 · Parse the query** — `AND` / `OR` / `NOT` and parentheses are operators; "
                "every other word is encoded with Soundex. Words written side by side are combined with AND.")
    tokens_table([{**t, "stem": "-"} for t in out["tokens"]])
    removed_note(out)
    terms = [s for s in out["steps"] if s["op"] == "TERM"]
    st.markdown("**Step 2 · Soundex code of every word and the vocabulary terms that share it**")
    for t in terms:
        with st.expander(f"“{t['word']}”  →  Soundex {t['code'] or '—'}  ·  {len(t['matches'])} matching term(s)  ·  "
                         f"{len(t['result'])} document(s)", expanded=len(terms) <= 2):
            if t["trace"]:
                st.dataframe(pd.DataFrame(t["trace"]), hide_index=True)
            if t["matches"]:
                st.dataframe(pd.DataFrame([{"term": m["term"], "documents": dlist(m["docs"])}
                                           for m in t["matches"]]), hide_index=True)
            else:
                st.write("No term in the corpus has this code.")
            st.code("→ " + fmt(t["result"]))
    ops = [s for s in out["steps"] if s["op"] != "TERM"]
    st.markdown("**Step 3 · Combine the document sets with the operators** (NOT → AND → OR)")
    if not ops:
        st.write("Single word: its document set is the answer.")
    for n, s in enumerate(ops, 1):
        st.markdown(f"**3.{n} · {s['op']}** — `{s['expr']}`")
        st.write(s["detail"])
        st.code("→ " + fmt(s["result"]))
    st.markdown("**Step 4 · Final result**")
    show_result(out["result"], "res_soundex")
    return out["result"]


def run_wildcard(query, method, label, key):
    out = engine.wildcard_search(query, method, WC[1])
    st.markdown("**Step 1 · Parse the query** — `AND` / `OR` / `NOT` and parentheses are operators; every other word is "
                "looked up in the " + label + " (use `*` as a wildcard). Words side by side are combined with AND.")
    tokens_table([{**t, "stem": "-"} for t in out["tokens"]])
    removed_note(out)
    terms = [s for s in out["steps"] if s["op"] == "TERM"]
    st.markdown("**Step 2 · Look every word up in the " + label + "**")
    for t in terms:
        exp = t["expansion"]
        with st.expander(f"“{t['word']}”  →  {len(exp['terms'])} matching term(s)  ·  {len(t['result'])} document(s)",
                         expanded=len(terms) <= 2):
            render_expansion(exp)
    ops = [s for s in out["steps"] if s["op"] != "TERM"]
    st.markdown("**Step 3 · Combine the document sets with the operators** (NOT → AND → OR)")
    if not ops:
        st.write("Single word: its document set is the answer.")
    for n, s in enumerate(ops, 1):
        st.markdown(f"**3.{n} · {s['op']}** — `{s['expr']}`")
        st.write(s["detail"])
        st.code("→ " + fmt(s["result"]))
    st.markdown("**Step 4 · Final result**")
    show_result(out["result"], key)
    return out["result"]


def run_permuterm(query):
    return run_wildcard(query, "permuterm", "Permuterm index", "res_permuterm")


def run_kgram(query):
    return run_wildcard(query, "kgram", f"{WC[1]}-gram index", "res_kgram")


MODELS = {
    "Boolean Matrix": ("Boolean Retrieval <small>· term–document incidence matrix</small>", "m-bool", run_boolean),
    "Inverted Index": ("Inverted Index Retrieval <small>· postings merge, with &amp; without skip pointers</small>", "m-inv", run_inverted),
    "Phrase Query": ("Phrase Query <small>· positional index</small>", "m-phr", run_phrase),
    "Soundex": ("Soundex Phonetic Search <small>· AND / OR / NOT aware</small>", "m-sdx", run_soundex),
    "Permuterm": ("Permuterm Index <small>· wildcard queries (X*, *X, X*Y, *X*) · AND / OR / NOT aware</small>", "m-perm", run_permuterm),
    "K-gram": ("K-gram Index <small>· {k}-grams, wildcard queries · AND / OR / NOT aware</small>", "m-kg", run_kgram),
}

# ------------------------------------------------------------------ pinned query bar — live results
with st.container(key="search_bar"):
    query = st.text_input("Query", label_visibility="collapsed",
                          placeholder="🔍 Type a query, press Enter  ·  e.g.  coffee AND (bra* OR colom*)   ·   *ing")
    cols = st.columns(6)
    flags = {
        "Boolean Matrix": cols[0].checkbox("Boolean Matrix", value=True),
        "Inverted Index": cols[1].checkbox("Inverted Index", value=True),
        "Phrase Query": cols[2].checkbox("Phrase", value=True),
        "Soundex": cols[3].checkbox("Soundex", value=True),
        "Permuterm": cols[4].checkbox("Permuterm", value=False),
        "K-gram": cols[5].checkbox("K-gram", value=False),
    }

    # extra options appear only when they matter
    stored_wc = st.session_state.get("_wc", "permuterm")
    stored_k = st.session_state.get("_k", 2)
    wc_method, kk = stored_wc, stored_k
    need_wc = "*" in query and (flags["Boolean Matrix"] or flags["Inverted Index"])
    if need_wc or flags["K-gram"]:
        oc = st.columns([3, 1.4, 4])
        if need_wc:
            wc_method = oc[0].selectbox("Wildcard index", ["permuterm", "kgram"], key="wc_widget",
                                        index=["permuterm", "kgram"].index(stored_wc), label_visibility="collapsed",
                                        format_func=lambda m: "Boolean / Inverted wildcards via " + ("Permuterm" if m == "permuterm" else "K-gram"))
            st.session_state["_wc"] = wc_method
        if flags["K-gram"] or (need_wc and wc_method == "kgram"):
            kk = oc[1].selectbox("k", [2, 3], key="k_widget", index=[2, 3].index(stored_k),
                                 label_visibility="collapsed", format_func=lambda x: f"k = {x}")
            st.session_state["_k"] = kk
WC = (wc_method, kk)
chosen = [m for m, on in flags.items() if on]

st.caption(f"{len(engine.names)} documents loaded from the `documents` folder · "
           "Operators: `AND` `OR` `NOT` + parentheses (words side by side = AND) — used by Boolean, Inverted Index and Soundex · "
           "Wildcards: `*` (e.g. `inf*`, `*ing`, `re*al`) work in Boolean, Inverted Index, Permuterm and K-gram "
           "(the last two are off until you tick them) · stop words are removed from the query like from the documents · "
           "Phrase: the words in order, adjacent · Results update instantly when you tick/untick a model · "
           "Click any file row to open it.")

if not query.strip():
    st.info("Type a query above and press Enter.")
elif not chosen:
    st.warning("Tick at least one retrieval model.")
else:
    st.markdown('<div class="sec">📋 Results</div>', unsafe_allow_html=True)
    summary_box = st.container()

    # --- the query goes through the SAME pipeline as the documents
    cleaned = re.sub(r"\s+", " ", re.sub(r"\b(?:AND|OR|NOT)\b|[()\"]", " ", query)).strip()
    qrows = []
    for w in re.findall(r"[A-Za-z0-9*]+", cleaned.replace("'", "")):
        w = w.lower()
        if "*" in w:
            qrows.append({"pos": len(qrows), "token": w, "stop": False, "stem": "(wildcard, not stemmed)"})
        else:
            r = analyze(w)[0]
            qrows.append({**r, "pos": len(qrows)})
    query_stems = {r["stem"] for r in qrows if not r["stop"] and "*" not in r["token"]}
    with st.container(border=True):
        st.markdown('<div class="model-head m-q">Query processing <small>· the same pipeline applied to the documents</small></div>',
                    unsafe_allow_html=True)
        if cleaned != query.strip():
            st.caption("Operators `AND` `OR` `NOT`, parentheses and quotes are not part of the text, so they are left out here.")
        q1, q2, q3 = st.columns(3)
        q1.markdown("**1 · Tokenization**")
        q1.write(" · ".join(r["token"] for r in qrows) or "—")
        q2.markdown("**2 · Stop-word removal**")
        q2.write(" · ".join(r["token"] for r in qrows if not r["stop"]) or "—")
        q3.markdown("**3 · Stemming (Porter)**")
        q3.write(" · ".join(r["stem"] for r in qrows if not r["stop"]) or "—")

    summary = []
    for name in chosen:
        heading, css, runner = MODELS[name]
        heading = heading.replace("{k}", str(kk))
        with st.container(border=True):
            st.markdown(f'<div class="model-head {css}">{heading}</div>', unsafe_allow_html=True)
            try:
                res = runner(query)
                summary.append({"Model": name, "Documents": fmt(res), "Count": len(res)})
            except ValueError as e:
                st.error(str(e))
                summary.append({"Model": name, "Documents": f"error: {e}", "Count": 0})
    with summary_box:
        cols = st.columns(len(summary))
        for col, row in zip(cols, summary):
            col.metric(row["Model"], f"{row['Count']} docs" if not row["Documents"].startswith("error") else "error")
        with st.expander("Result sets of the selected models", expanded=False):
            st.dataframe(pd.DataFrame(summary), hide_index=True)

# ------------------------------------------------------------------ index construction
st.divider()
st.markdown('<div class="sec">🏗️ Index construction (step by step)</div>', unsafe_allow_html=True)
tabs = st.tabs(["Documents", "Processing", "Inverted Index", "Boolean Matrix", "Positional Index", "Soundex Index", "Permuterm Index", "K-gram Index"])

with tabs[0]:
    st.caption("Click a row to open the file.")
    doc_table(list(engine.names), "docs_tab", with_tokens=True)

with tabs[1]:
    doc_id = st.selectbox("Document", list(engine.names), format_func=lambda i: f"{dname(i)} — {engine.names[i]}")
    rows = engine.analysis[doc_id]
    st.markdown("**1 · Tokenization** (lower-case, split on non-alphanumerics)")
    st.write(" · ".join(r["token"] for r in rows))
    st.markdown("**2 · Stop-word removal**")
    st.write(" · ".join(r["token"] for r in rows if not r["stop"]))
    st.markdown("**3 · Stemming (Porter)**")
    st.write(" · ".join(r["stem"] for r in rows if not r["stop"]))
    with st.expander("Token table (with original positions)"):
        st.dataframe(pd.DataFrame([{"pos": r["pos"], "token": r["token"],
                                    "stop word?": "yes" if r["stop"] else "no",
                                    "stem": r["stem"] or "—",
                                    "position in index": "—" if r["ipos"] is None else str(r["ipos"])} for r in rows]),
                     hide_index=True)

with tabs[2]:
    st.caption("Skip pointers: from every ⌊√L⌋-th entry of a postings list to the entry ⌊√L⌋ places ahead (lists shorter than 4 get none).")
    inv_rows = []
    for t, p in engine.inverted.items():
        step, ptrs = skip_pointers(p)
        inv_rows.append({"Term": t, "DF": len(p), "Postings": dlist(p), "Skip every": str(step) if step else "—",
                         "Skip pointers": " | ".join(f"{dname(a)}→{dname(b)}" for a, b in ptrs) or "—"})
    st.dataframe(pd.DataFrame(inv_rows), hide_index=True)

with tabs[3]:
    st.caption("Term–document incidence matrix of the whole corpus: 1 = the term occurs in the document.")
    st.dataframe(matrix_df(signature), hide_index=True)

with tabs[4]:
    st.caption("Positions are counted after stop-word removal (the 1st kept word of a document has position 0).")
    st.dataframe(pd.DataFrame([{"Term": t, "Postings (doc: positions)": " | ".join(f"{dname(d)}: {p}" for d, p in docs_.items())}
                               for t, docs_ in engine.positional.items()]), hide_index=True)

with tabs[5]:
    st.dataframe(pd.DataFrame([{"Soundex": c, "Terms": ", ".join(t)} for c, t in engine.soundex_index.items()]),
                 hide_index=True)

@st.cache_data
def permuterm_df(sig):
    return pd.DataFrame({"Rotation": engine.perm_keys, "Term": engine.perm_terms})


@st.cache_data
def kgram_df(sig, k):
    return pd.DataFrame([{f"{k}-gram": g, "Terms": len(ts), "Terms containing it": ", ".join(ts)}
                         for g, ts in engine.kgram[k].items()])


with tabs[6]:
    st.caption("Permuterm index: every rotation of  term$  points back to its term, so a wildcard query can be rotated "
               "to  X*  and answered with a prefix search on the sorted rotations.")
    pf = st.text_input("Show only rotations starting with", key="perm_filter", placeholder="e.g.  ing$  or  $inf")
    pdf = permuterm_df(signature)
    if pf:
        pdf = pdf[pdf["Rotation"].str.startswith(pf.lower())]
    st.caption(f"{len(pdf):,} rotation(s) shown")
    st.dataframe(pdf, hide_index=True)

with tabs[7]:
    st.caption("k-gram index: every term is cut into k-grams ($ marks the word boundaries); a gram points to all terms containing it.")
    kshow = st.radio("k", [2, 3], index=0 if kk == 2 else 1, horizontal=True, key="kgram_tab_k",
                     format_func=lambda x: f"{x}-gram ({'bigram' if x == 2 else 'trigram'})")
    st.dataframe(kgram_df(signature, kshow), hide_index=True)

# ------------------------------------------------------------------ footer
st.markdown("""
<div class="app-footer">
  <div class="ft-title">Our Team</div>
  <div>
    <span class="ft-chip">Mohamed Fathy Sayed</span>
    <span class="ft-chip">Mohamed Fathy Mahmoud</span>
    <span class="ft-chip">Youssef Yasser</span>
    <span class="ft-chip">Omar Mohamed Mohamed Madi</span>
    <span class="ft-chip">Amr Ramadan</span>
    <span class="ft-chip">Shahd Hany</span>
  </div>
  <div class="ft-sup">Under the supervision of Dr. Azza and Eng. Phoebe</div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ open the clicked file (once)
last_picks = st.session_state.get("_last_pick", {})
for k in [k for k in last_picks if k not in RENDERED]:
    del last_picks[k]
pending = st.session_state.pop("_open_doc", None)
if pending is not None:
    open_doc(pending)