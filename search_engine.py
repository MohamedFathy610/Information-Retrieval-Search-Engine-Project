"""Core search-engine logic: preprocessing, indexes, Boolean / Phrase / Soundex retrieval."""
import bisect
import math
import re
from collections import defaultdict

from nltk.stem import PorterStemmer

STOP_WORDS = set("""
a about above after again against all am an and any are arent as at be because been before being below
between both but by cant cannot could couldnt did didnt do does doesnt doing dont down during each few for
from further had hadnt has hasnt have havent having he hed hell hes her here heres hers herself him himself
his how hows i id ill im ive if in into is isnt it its itself lets me more most mustnt my myself no nor not
of off on once only or other ought our ours ourselves out over own same shant she shed shell shes should
shouldnt so some such than that thats the their theirs them themselves then there theres these they theyd
theyll theyre theyve this those through to too under until up very was wasnt we wed well were weve werent
what whats when whens where wheres which while who whos whom why whys with wont would wouldnt you youd youll
youre youve your yours yourself yourselves
""".split())

_stemmer = PorterStemmer()


# ----------------------------------------------------------------------------
# Step 1-3: document / query processing
# ----------------------------------------------------------------------------
def tokenize(text):
    """Lower-case, drop apostrophes, split on anything that is not a letter/digit."""
    text = text.lower().replace("'", "").replace("\u2019", "")
    return re.findall(r"[a-z0-9]+", text)


def stem(word):
    return _stemmer.stem(word)


def analyze(text):
    """Return one row per token: original position, token, stop-word flag, stem and 'ipos' =
    its position in the token stream AFTER stop-word removal (this is what the positional index stores)."""
    rows, ipos = [], 0
    for pos, tok in enumerate(tokenize(text)):
        is_stop = tok in STOP_WORDS
        rows.append({"pos": pos, "token": tok, "stop": is_stop,
                     "stem": None if is_stop else stem(tok),
                     "ipos": None if is_stop else ipos})
        if not is_stop:
            ipos += 1
    return rows


# ----------------------------------------------------------------------------
# Soundex
# ----------------------------------------------------------------------------
_SOUNDEX_CODES = {}
for _letters, _digit in (("bfpv", "1"), ("cgjkqsxz", "2"), ("dt", "3"), ("l", "4"), ("mn", "5"), ("r", "6")):
    for _ch in _letters:
        _SOUNDEX_CODES[_ch] = _digit


def soundex_trace(word):
    """American Soundex. Returns (code, steps) where steps explains every letter."""
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return "", []
    steps = [{"letter": word[0].upper(), "digit": _SOUNDEX_CODES.get(word[0], "-"),
              "action": "first letter is kept as is"}]
    result = word[0].upper()
    prev = _SOUNDEX_CODES.get(word[0], "")
    for ch in word[1:]:
        digit = _SOUNDEX_CODES.get(ch, "")
        if len(result) == 4:
            steps.append({"letter": ch, "digit": digit or "-", "action": "ignored (code already has 4 characters)"})
            continue
        if ch in "hw":
            steps.append({"letter": ch, "digit": "-", "action": "ignored (h/w do not separate equal codes)"})
            continue
        if not digit:
            steps.append({"letter": ch, "digit": "-", "action": "ignored (vowel/y, but resets the previous code)"})
            prev = ""
            continue
        if digit == prev:
            steps.append({"letter": ch, "digit": digit, "action": "skipped (same code as previous letter)"})
        else:
            result += digit
            steps.append({"letter": ch, "digit": digit, "action": f"added -> {result}"})
        prev = digit
    padded = (result + "000")[:4]
    if padded != result:
        steps.append({"letter": "", "digit": "", "action": f"padded with zeros -> {padded}"})
    return padded, steps


def soundex(word):
    return soundex_trace(word)[0]


def fmt(ids):
    ids = sorted(ids)
    return "{" + ", ".join(f"D{i}" for i in ids) + "}" if ids else "\u2205 (empty)"


# ----------------------------------------------------------------------------
# Query parsing (shared by Boolean model, Inverted-Index model and Soundex)
# ----------------------------------------------------------------------------
def parse_query(query):
    """Parse  AND / OR / NOT / ( )  expressions into an AST.
    Precedence NOT > AND > OR.  Two operands side by side mean AND (implicit AND)."""
    toks = re.findall(r"\(|\)|[A-Za-z0-9*]+", query.replace("'", "").replace("\u2019", ""))
    if not toks:
        raise ValueError("The query is empty.")
    state = {"i": 0}

    def peek():
        return toks[state["i"]] if state["i"] < len(toks) else None

    def advance():
        state["i"] += 1

    def is_op(t):
        return t is not None and t.lower() in ("and", "or", "not")

    def parse_or():
        left = parse_and()
        while peek() is not None and peek().lower() == "or":
            advance()
            left = {"t": "or", "a": left, "b": parse_and()}
        return left

    def parse_and():
        left = parse_not()
        while True:
            p = peek()
            if p is None or p == ")" or p.lower() == "or":
                break
            if p.lower() == "and":
                advance()
            left = {"t": "and", "a": left, "b": parse_not()}
        return left

    def parse_not():
        p = peek()
        if p is not None and p.lower() == "not":
            advance()
            return {"t": "not", "a": parse_not()}
        return parse_primary()

    def parse_primary():
        p = peek()
        if p is None:
            raise ValueError("The query ends unexpectedly (missing a term after an operator).")
        if p == "(":
            advance()
            node = parse_or()
            if peek() != ")":
                raise ValueError("Missing closing parenthesis ')'.")
            advance()
            return node
        if p == ")" or is_op(p):
            raise ValueError(f"Unexpected '{p}' in the query.")
        advance()
        return {"t": "term", "word": p.lower()}

    ast = parse_or()
    if peek() is not None:
        raise ValueError(f"Unexpected '{peek()}' in the query.")

    removed = []

    def prune(node):
        """Drop stop-word terms (like in the documents) together with the operator that joined them."""
        t = node["t"]
        if t == "term":
            w = node["word"]
            if "*" not in w and w in STOP_WORDS:
                removed.append(w)
                return None
            return node
        if t == "not":
            a = prune(node["a"])
            return None if a is None else {"t": "not", "a": a}
        a, b = prune(node["a"]), prune(node["b"])
        if a is None:
            return b
        if b is None:
            return a
        return {"t": t, "a": a, "b": b}

    ast = prune(ast)
    if ast is None:
        raise ValueError("Every word of the query is a stop word - stop words are removed during processing "
                         "(exactly like in the documents), so nothing is left to search for.")
    info = []
    for t in toks:
        if t in "()":
            info.append({"token": t, "type": "parenthesis", "stem": "-"})
        elif is_op(t):
            info.append({"token": t, "type": "operator", "stem": "-"})
        elif "*" in t:
            info.append({"token": t, "type": "wildcard term", "stem": "(not stemmed)"})
        elif t.lower() in STOP_WORDS:
            info.append({"token": t, "type": "stop word → removed", "stem": "-"})
        else:
            info.append({"token": t, "type": "term", "stem": stem(t.lower())})
    return ast, info, list(dict.fromkeys(removed))


def expr_of(node):
    t = node["t"]
    if t == "term":
        return node["word"]
    if t == "not":
        return "NOT " + expr_of(node["a"])
    return f"({expr_of(node['a'])} {'AND' if t == 'and' else 'OR'} {expr_of(node['b'])})"


def evaluate(node, leaf, h_not, h_and, h_or):
    """Post-order evaluation of the AST. Every handler gets/returns (value, expression)."""
    t = node["t"]
    if t == "term":
        return leaf(node["word"])
    if t == "not":
        return h_not(evaluate(node["a"], leaf, h_not, h_and, h_or))
    left = evaluate(node["a"], leaf, h_not, h_and, h_or)
    right = evaluate(node["b"], leaf, h_not, h_and, h_or)
    return (h_and if t == "and" else h_or)(left, right)


def _set_handlers(steps, universe):
    """Set-based AND / OR / NOT handlers that log every step."""
    def add(op, expr, detail, res, **extra):
        steps.append({"op": op, "expr": expr, "detail": detail, "result": sorted(res), **extra})

    def h_not(a):
        v, e = a
        res, expr = universe - v, f"NOT {e}"
        add("NOT (complement)", expr, f"All documents {fmt(universe)}  \u2212  {fmt(v)}", res)
        return res, expr

    def h_and(a, b):
        (l, ls), (r, rs) = a, b
        res, expr = l & r, f"({ls} AND {rs})"
        add("AND (intersection)", expr, f"{fmt(l)}  \u2229  {fmt(r)}", res)
        return res, expr

    def h_or(a, b):
        (l, ls), (r, rs) = a, b
        res, expr = l | r, f"({ls} OR {rs})"
        add("OR (union)", expr, f"{fmt(l)}  \u222a  {fmt(r)}", res)
        return res, expr

    return add, h_not, h_and, h_or


# ----------------------------------------------------------------------------
# Postings-list merging, with and without skip pointers
# ----------------------------------------------------------------------------
def skip_step(n):
    """Skip distance = floor(sqrt(list length)); lists that are too short get no skips."""
    s = int(math.sqrt(n))
    return s if s >= 2 else 0


def skip_pointers(postings):
    s = skip_step(len(postings))
    if not s:
        return 0, []
    return s, [(postings[i], postings[i + s]) for i in range(0, len(postings), s) if i + s < len(postings)]


def _has_skip(i, n, s):
    return bool(s) and i % s == 0 and i + s < n


def _skip_advance(lst, idx, step, target):
    """Advance in `lst` from idx, following skip pointers whose target is <= `target`.
    Returns (new index, comparisons spent on skip tests, followed?)."""
    comps = 0
    if _has_skip(idx, len(lst), step):
        comps += 1
        if lst[idx + step] <= target:
            new = idx + step
            while _has_skip(new, len(lst), step):
                comps += 1
                if lst[new + step] <= target:
                    new += step
                else:
                    break
            return new, comps, True
    return idx + 1, comps, False


def intersect_plain(a, b):
    rows, res, i, j, comps = [], [], 0, 0, 0
    while i < len(a) and j < len(b):
        comps += 1
        x, y = a[i], b[j]
        if x == y:
            res.append(x)
            act = f"equal \u2192 add D{x} to the result, advance both lists"
            i += 1
            j += 1
        elif x < y:
            act = f"D{x} < D{y} \u2192 advance the left list"
            i += 1
        else:
            act = f"D{x} > D{y} \u2192 advance the right list"
            j += 1
        rows.append({"#": len(rows) + 1, "left": f"D{x}", "right": f"D{y}", "action": act})
    return {"rows": rows, "comparisons": comps, "merge_steps": comps, "skip_tests": 0, "result": res}


def intersect_skip(a, b, side="both", dist=0):
    """Merge with skip pointers.
    side: which list(s) get skip pointers: "both" | "left" | "right" | "longer".
    dist: skip distance (0 = automatic floor(sqrt(length)))."""
    use_a = side in ("both", "left") or (side == "longer" and len(a) >= len(b))
    use_b = side in ("both", "right") or (side == "longer" and len(b) > len(a))

    def step_for(lst, use):
        if not use:
            return 0
        s = dist if dist >= 2 else skip_step(len(lst))
        return s if s >= 2 else 0

    sa, sb = step_for(a, use_a), step_for(b, use_b)
    rows, res, i, j, steps, tests, jumped = [], [], 0, 0, 0, 0, 0
    while i < len(a) and j < len(b):
        steps += 1
        x, y = a[i], b[j]
        if x == y:
            res.append(x)
            act = f"equal \u2192 add D{x} to the result, advance both lists"
            i += 1
            j += 1
        elif x < y:
            new, c, followed = _skip_advance(a, i, sa, y)
            tests += c
            if followed:
                jumped += new - i - 1
                act = (f"D{x} < D{y} and the skip target is \u2264 D{y} \u2192 SKIP left list: "
                       f"position {i} \u2192 {new} (D{x} \u2192 D{a[new]}), jumping over {new - i - 1} entries")
            elif c:
                act = f"D{x} < D{y}; skip target D{a[i + sa]} is larger than D{y} \u2192 no skip, advance by one"
            else:
                act = f"D{x} < D{y} \u2192 advance the left list (no skip pointer here)"
            i = new
        else:
            new, c, followed = _skip_advance(b, j, sb, x)
            tests += c
            if followed:
                jumped += new - j - 1
                act = (f"D{x} > D{y} and the skip target is \u2264 D{x} \u2192 SKIP right list: "
                       f"position {j} \u2192 {new} (D{y} \u2192 D{b[new]}), jumping over {new - j - 1} entries")
            elif c:
                act = f"D{x} > D{y}; skip target D{b[j + sb]} is larger than D{x} \u2192 no skip, advance by one"
            else:
                act = f"D{x} > D{y} \u2192 advance the right list (no skip pointer here)"
            j = new
        rows.append({"#": len(rows) + 1, "left": f"D{x}", "right": f"D{y}", "action": act})
    return {"rows": rows, "comparisons": steps + tests, "merge_steps": steps, "skip_tests": tests,
            "entries_skipped": jumped, "skip_steps": (sa, sb), "result": res}


def union_merge(a, b):
    rows, res, i, j, comps = [], [], 0, 0, 0
    while i < len(a) and j < len(b):
        comps += 1
        x, y = a[i], b[j]
        if x == y:
            res.append(x)
            act = f"equal \u2192 add D{x} once, advance both"
            i += 1
            j += 1
        elif x < y:
            res.append(x)
            act = f"D{x} < D{y} \u2192 add D{x}, advance left"
            i += 1
        else:
            res.append(y)
            act = f"D{x} > D{y} \u2192 add D{y}, advance right"
            j += 1
        rows.append({"#": len(rows) + 1, "left": f"D{x}", "right": f"D{y}", "action": act})
    rest = a[i:] + b[j:]
    if rest:
        res.extend(rest)
        rows.append({"#": len(rows) + 1, "left": "", "right": "",
                     "action": "one list is exhausted \u2192 append the rest: " + ", ".join(f"D{d}" for d in rest)})
    return {"rows": rows, "comparisons": comps, "result": res}

# ----------------------------------------------------------------------------
# The engine
# ----------------------------------------------------------------------------
class SearchEngine:
    def __init__(self, docs):
        """docs: dict {file name: text}"""
        self.names = {}      # doc id -> file name
        self.texts = {}      # doc id -> raw text
        self.analysis = {}   # doc id -> analyze() rows
        for i, (name, text) in enumerate(docs.items(), 1):
            self.names[i] = name
            self.texts[i] = text
            self.analysis[i] = analyze(text)
        self.universe = set(self.names)
        self._build_indexes()

    # ---- index construction -------------------------------------------------
    def _build_indexes(self):
        inverted = defaultdict(set)
        positional = defaultdict(lambda: defaultdict(list))
        raw_vocab = defaultdict(set)
        for doc_id, rows in self.analysis.items():
            for r in rows:
                if r["stop"]:
                    continue                                       # stop words are removed
                if r["token"].isalpha():
                    raw_vocab[r["token"]].add(doc_id)
                inverted[r["stem"]].add(doc_id)                    # Inverted Index
                positional[r["stem"]][doc_id].append(r["ipos"])    # Positional Index
        self.inverted = {t: sorted(d) for t, d in sorted(inverted.items())}
        self.positional = {t: {d: p for d, p in sorted(docs.items())}
                           for t, docs in sorted(positional.items())}
        self.raw_vocab = {t: sorted(d) for t, d in sorted(raw_vocab.items())}
        sx = defaultdict(list)
        for term in self.raw_vocab:
            sx[soundex(term)].append(term)
        self.soundex_index = {c: sorted(t) for c, t in sorted(sx.items())}
        self._build_wildcard_indexes()

    def _build_wildcard_indexes(self):
        vocab = sorted(self.raw_vocab)
        # Permuterm index: every rotation of  term$  points back to the term
        rots = []
        for t in vocab:
            ts = t + "$"
            for i in range(len(ts)):
                rots.append((ts[i:] + ts[:i], t))
        rots.sort()
        self.perm_keys = [r for r, _ in rots]
        self.perm_terms = [t for _, t in rots]
        # k-gram indexes (k = 2 bigram, k = 3 trigram): gram -> terms containing it ($ marks word boundaries)
        self.kgram = {}
        for k in (2, 3):
            idx = defaultdict(list)
            for t in vocab:
                padded = "$" + t + "$"
                for g in sorted({padded[i:i + k] for i in range(len(padded) - k + 1)}):
                    idx[g].append(t)
            self.kgram[k] = {g: sorted(v) for g, v in sorted(idx.items())}

    # ---- wildcard lookups ---------------------------------------------------
    @staticmethod
    def _wild_regex(pattern):
        return re.compile(".*".join(re.escape(p) for p in pattern.split("*")))

    def permuterm_lookup(self, pattern):
        """Rotate the wildcard query so the * is at the end, then do a prefix search on the sorted rotations."""
        parts = pattern.split("*")
        p0, pn = parts[0], parts[-1]
        if len(parts) == 1:
            prefix, why = pattern + "$", "no wildcard: look up the rotation  term$"
        elif pn:
            prefix = pn + "$" + p0
            why = f"rotate so the last * is at the end:  {pn}${p0}*   (prefix searched: {prefix})"
        elif p0:
            prefix = "$" + p0
            why = f"the pattern ends with *:  ${p0}*   (prefix searched: {prefix})"
        else:
            prefix = max(parts, key=len)
            why = f"pattern starts and ends with *: search rotations that begin with the longest literal part  ({prefix})"
        if not prefix.strip("$"):
            raise ValueError(f"The wildcard '{pattern}' needs at least one letter.")
        i = bisect.bisect_left(self.perm_keys, prefix)
        j = bisect.bisect_left(self.perm_keys, prefix + "\uffff")
        rows = [{"rotation": self.perm_keys[x], "term": self.perm_terms[x]} for x in range(i, min(j, i + 15))]
        candidates = sorted(set(self.perm_terms[i:j]))
        rx = self._wild_regex(pattern)
        terms = [t for t in candidates if rx.fullmatch(t)]
        return {"method": "permuterm", "pattern": pattern, "prefix": prefix, "explain": why,
                "n_rotations": j - i, "rotations": rows, "candidates": candidates, "terms": terms}

    def kgram_lookup(self, pattern, k=2):
        """Intersect the postings of every k-gram of the pattern, then drop false positives with a regex."""
        idx = self.kgram[k]
        parts = pattern.split("*")
        grams = []
        for n, p in enumerate(parts):
            seg = ("$" if n == 0 else "") + p + ("$" if n == len(parts) - 1 else "")
            grams += [seg[i:i + k] for i in range(len(seg) - k + 1)]
        grams = list(dict.fromkeys(grams))
        if not grams:
            raise ValueError(f"The pattern '{pattern}' is too short for {k}-grams - use a longer pattern or a smaller k.")
        cand = None
        for g in grams:
            ts = set(idx.get(g, []))
            cand = ts if cand is None else cand & ts
        candidates = sorted(cand)
        rx = self._wild_regex(pattern)
        terms = [t for t in candidates if rx.fullmatch(t)]
        return {"method": "kgram", "k": k, "pattern": pattern,
                "grams": [{"gram": g, "terms": len(idx.get(g, []))} for g in grams],
                "candidates": candidates, "terms": terms}

    def expand(self, pattern, wc=("permuterm", 2)):
        """Expand a (wildcard) word into vocabulary terms and the documents containing them."""
        method, k = wc
        tr = self.permuterm_lookup(pattern) if method == "permuterm" else self.kgram_lookup(pattern, k)
        detail = [{"term": t, "docs": self.raw_vocab[t]} for t in tr["terms"]]
        tr["detail"] = detail
        tr["docs"] = sorted({d for x in detail for d in x["docs"]})
        return tr

    # ---- Boolean retrieval (term-document incidence matrix, bitwise on rows) ---
    def boolean_search(self, query, wc=("permuterm", 2)):
        ast, tokens, removed = parse_query(query)
        steps = []
        add, h_not, h_and, h_or = _set_handlers(steps, self.universe)

        def leaf(word):
            if "*" in word:
                exp = self.expand(word, wc)
                res = set(exp["docs"])
                add("TERM", word, f"wildcard '{word}' -> {len(exp['terms'])} term(s) via the "
                    f"{'permuterm' if exp['method'] == 'permuterm' else str(exp['k']) + '-gram'} index "
                    "-> OR of their rows", res, word=word, stem="(wildcard)", postings=sorted(res), expansion=exp)
            elif word in STOP_WORDS:
                res = set()
                add("TERM", word, f"'{word}' is a stop word -> removed during processing, matches nothing", res,
                    word=word, stem="-", postings=[])
            else:
                st = stem(word)
                res = set(self.inverted.get(st, []))
                add("TERM", word, f"'{word}' -> stem '{st}' -> its row in the Boolean matrix", res,
                    word=word, stem=st, postings=sorted(res))
            return res, word

        result, _ = evaluate(ast, leaf, h_not, h_and, h_or)
        return {"tokens": tokens, "removed": removed, "steps": steps, "result": sorted(result)}

    # ---- Inverted-index retrieval (postings merging, with / without skip pointers)
    def index_search(self, query, wc=("permuterm", 2)):
        ast, tokens, removed = parse_query(query)
        steps = []
        all_docs = sorted(self.universe)

        def leaf(word):
            exp = None
            if "*" in word:
                exp = self.expand(word, wc)
                postings, st = list(exp["docs"]), "(wildcard)"
                detail = (f"wildcard '{word}' -> {len(exp['terms'])} term(s) via the "
                          f"{'permuterm' if exp['method'] == 'permuterm' else str(exp['k']) + '-gram'} index "
                          "-> union of their postings lists")
            elif word in STOP_WORDS:
                postings, st = [], "-"
                detail = f"'{word}' is a stop word -> removed during processing, matches nothing"
            else:
                st = stem(word)
                postings = list(self.inverted.get(st, []))
                detail = f"'{word}' -> stem '{st}' -> postings list from the Inverted Index"
            step, ptrs = skip_pointers(postings)
            steps.append({"op": "TERM", "expr": word, "detail": detail, "word": word, "stem": st,
                          "postings": postings, "skip_step": step, "skips": ptrs, "result": postings,
                          "expansion": exp})
            return postings, word

        def h_not(a):
            v, e = a
            res = [d for d in all_docs if d not in set(v)]
            expr = f"NOT {e}"
            steps.append({"op": "NOT (complement)", "expr": expr,
                          "detail": f"All documents {fmt(all_docs)}  \u2212  {fmt(v)}", "result": res})
            return res, expr

        def h_and(a, b):
            (l, ls), (r, rs) = a, b
            plain, skip = intersect_plain(l, r), intersect_skip(l, r)
            expr = f"({ls} AND {rs})"
            steps.append({"op": "AND (intersection)", "expr": expr,
                          "detail": f"{fmt(l)}  \u2229  {fmt(r)}", "plain": plain, "skip": skip,
                          "left": l, "right": r, "result": plain["result"]})
            return plain["result"], expr

        def h_or(a, b):
            (l, ls), (r, rs) = a, b
            u = union_merge(l, r)
            expr = f"({ls} OR {rs})"
            steps.append({"op": "OR (union)", "expr": expr, "detail": f"{fmt(l)}  \u222a  {fmt(r)}",
                          "union": u, "result": u["result"]})
            return u["result"], expr

        result, _ = evaluate(ast, leaf, h_not, h_and, h_or)
        return {"tokens": tokens, "removed": removed, "steps": steps, "result": sorted(result)}

    # ---- Phrase query -------------------------------------------------------
    def phrase_search(self, query):
        cleaned = re.sub(r"\b(?:AND|OR|NOT)\b|[()\"]", " ", query)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        rows = analyze(cleaned)
        kept = [r for r in rows if not r["stop"]]
        if not kept:
            raise ValueError("The phrase has no searchable words (only stop words or empty).")
        base = kept[0]["ipos"]
        terms = []
        for r in kept:
            terms.append({"term": r["stem"], "word": r["token"], "offset": r["ipos"] - base,
                          "postings": self.positional.get(r["stem"], {})})
        candidates = set(self.universe)
        for t in terms:
            candidates &= set(t["postings"])
        checks, result = [], []
        for d in sorted(candidates):
            starts = [p for p in terms[0]["postings"][d]
                      if all((p + t["offset"]) in t["postings"][d] for t in terms[1:])]
            checks.append({"doc": d, "starts": starts})
            if starts:
                result.append(d)
        return {"cleaned": cleaned, "query_rows": rows, "terms": terms, "candidates": sorted(candidates),
                "checks": checks, "result": result}

    # ---- Permuterm / k-gram wildcard search — AND / OR / NOT aware ---------------
    def wildcard_search(self, query, method="permuterm", k=2):
        ast, tokens, removed = parse_query(query)
        steps = []
        add, h_not, h_and, h_or = _set_handlers(steps, self.universe)

        def leaf(word):
            exp = self.expand(word, (method, k))
            res = set(exp["docs"])
            kind = "wildcard" if "*" in word else "word"
            add("TERM", word, f"{kind} '{word}' -> {len(exp['terms'])} matching term(s) -> documents containing any of them",
                res, word=word, expansion=exp)
            return res, word

        result, _ = evaluate(ast, leaf, h_not, h_and, h_or)
        return {"tokens": tokens, "removed": removed, "steps": steps, "result": sorted(result)}

    # ---- Soundex (phonetic) search — understands AND / OR / NOT -----------------
    def soundex_search(self, query):
        ast, tokens, removed = parse_query(query)
        steps = []
        add, h_not, h_and, h_or = _set_handlers(steps, self.universe)

        def leaf(word):
            letters = re.sub(r"[^a-z]", "", word)
            if not letters:
                add("TERM", word, f"'{word}' has no letters -> no Soundex code, matches nothing", set(),
                    word=word, code="", trace=[], matches=[])
                return set(), word
            code, trace = soundex_trace(letters)
            terms = self.soundex_index.get(code, [])
            docs = {d for t in terms for d in self.raw_vocab[t]}
            add("TERM", word, f"'{word}' -> Soundex {code} -> every term with the same code", docs,
                word=word, code=code, trace=trace,
                matches=[{"term": t, "docs": self.raw_vocab[t]} for t in terms])
            return docs, word

        result, _ = evaluate(ast, leaf, h_not, h_and, h_or)
        return {"tokens": tokens, "removed": removed, "steps": steps, "result": sorted(result)}