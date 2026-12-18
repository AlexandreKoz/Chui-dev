#!/usr/bin/env python3
"""ctx: deterministic, local code-navigation queries for CHUI agents.

ctx moves repository exploration (where is X, what calls X, which tests cover
X, which docs own X) from model inference to cheap local computation.  It is a
navigation layer over the real source, never a replacement for it: every
answer points at file:line ranges in the tree.

Zero dependencies beyond Python >= 3.8.  The C++ index is a lexical scope
scanner (comments/strings/inactive #else branches masked, braces matched),
not a compiler front end; name-based answers (callers, tests-for) can include
false positives for overloaded or very common names.

Run `python3 tools/ctx/ctx.py --help`, or see tools/ctx/README.md.
"""

import sys

sys.dont_write_bytecode = True  # never leave __pycache__ in the tree (repo hygiene)

import argparse  # noqa: E402
import bisect  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

INDEX_VERSION = 3
CPP_EXTS = {".cpp", ".hpp", ".h", ".cc", ".cxx", ".hh", ".hxx", ".cu", ".cuh", ".inl", ".ipp", ".c"}
SKIP_DIRS = {".git", "build", "_deps", "Testing", "CMakeFiles", "chui_data", "resources",
             "release", "docs", "agent_prompts", "__pycache__", "output", "node_modules"}
SKIP_DIR_PREFIXES = ("build-", "cmake-build-")
DEF_KINDS = {"function", "class", "struct", "union", "enum"}
TYPE_KINDS = {"class", "struct", "union", "enum"}


def approx_tokens(text):
    """Rough token estimate (chars / 4). Labelled approximate everywhere."""
    return max(1, len(text) // 4)


def fmt_tokens(n):
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


# ---------------------------------------------------------------------------
# Repository / cache location
# ---------------------------------------------------------------------------

def find_root(explicit=None):
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("CHUI_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for cand in [here.parent, *here.parents, Path.cwd(), *Path.cwd().parents]:
        if (cand / "AGENTS.md").is_file() and (cand / "CMakeLists.txt").is_file() and (cand / "src").is_dir():
            return cand
    sys.exit("ctx: cannot locate the CHUI repository root (use --root or CHUI_ROOT)")


def cache_path(root):
    env = os.environ.get("CHUI_CTX_CACHE")
    if env:
        return Path(env)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    digest = hashlib.sha1(str(root).encode()).hexdigest()[:12]
    return base / "chui_ctx" / digest / "index.json"


# ---------------------------------------------------------------------------
# Lexical masking
# ---------------------------------------------------------------------------

_LEX_RE = re.compile(
    r'//[^\n]*'
    r'|/\*.*?\*/'
    r'|(?:\b(?:u8|u|U|L))?R"(?P<d>[^()\\\s"]{0,16})\(.*?\)(?P=d)"'
    r'|(?:\b(?:u8|u|U|L))?"(?:\\.|[^"\\\n])*"'
    r"|(?:\b(?:u8|u|U|L))?'(?:\\.|[^'\\\n])*'",
    re.S,
)
_DIGIT_SEP_RE = re.compile(r"(?<=[0-9])'(?=[0-9a-fA-F])")
_NON_NL_RE = re.compile(r"[^\n]")
_PP_RE = re.compile(r"^[ \t]*#[ \t]*(\w+)(.*)$")


def _blank(match):
    return _NON_NL_RE.sub(" ", match.group(0))


def mask_source(text):
    """Return text of identical length/line layout with comments, string and
    char literals, preprocessor directives and inactive #else/#elif branches
    replaced by spaces.  The first branch of every conditional is kept (the
    second branch of `#if 0`), which keeps brace structure balanced."""
    masked = _LEX_RE.sub(_blank, _DIGIT_SEP_RE.sub("_", text))
    lines = masked.split("\n")
    stack = []  # [skip, taken]
    cont = False
    for i, line in enumerate(lines):
        if cont:
            cont = line.endswith("\\")
            lines[i] = " " * len(line)
            continue
        m = _PP_RE.match(line)
        if m:
            directive, rest = m.group(1), m.group(2).strip()
            if directive in ("if", "ifdef", "ifndef"):
                zero = directive == "if" and rest in ("0", "(0)", "false")
                stack.append([zero, not zero])
            elif directive in ("elif", "elifdef", "elifndef") and stack:
                top = stack[-1]
                if top[1]:
                    top[0] = True
                else:
                    zero = directive == "elif" and rest in ("0", "(0)", "false")
                    top[0], top[1] = zero, not zero
            elif directive == "else" and stack:
                top = stack[-1]
                top[0] = top[1]
                top[1] = True
            elif directive == "endif" and stack:
                stack.pop()
            cont = line.endswith("\\")
            lines[i] = " " * len(line)
            continue
        if stack and any(e[0] for e in stack):
            lines[i] = " " * len(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Declaration-header analysis
# ---------------------------------------------------------------------------

_ACCESS_RE = re.compile(r"^\s*(?:public|private|protected|signals|slots)\s*:(?!:)")
_ATTR_RE = re.compile(r"\[\[.*?\]\]|__attribute__\s*\(\(.*?\)\)|__declspec\s*\([^)]*\)", re.S)
_OPERATOR_RE = re.compile(
    r"\boperator\s*(\(\s*\)|\[\s*\]|<=>|->\*|->|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||\+\+|--|"
    r"new\s*\[\s*\]|delete\s*\[\s*\]|new\b|delete\b|[-+*/%^&|~!=<>,]=?|"
    r"(?:const\s+)?[A-Za-z_][\w:]*(?:\s*<[^()]*>)?[\s*&]*(?=\s*\())"
)
_NAME_BEFORE_PAREN_RE = re.compile(
    r"((?:(?:~?[A-Za-z_]\w*)(?:\s*<[^;{}()]*?>)?\s*::\s*)*(?:~?[A-Za-z_]\w*))\s*$"
)
_NOT_FUNC_NAMES = {
    "if", "for", "while", "switch", "catch", "return", "sizeof", "alignof", "alignas", "decltype",
    "noexcept", "requires", "static_assert", "throw", "new", "delete", "void", "int", "double",
    "float", "char", "bool", "auto", "long", "short", "unsigned", "signed", "const", "volatile",
    "typeid", "assert", "defined", "__attribute__", "explicit", "case", "else", "do", "using",
    "typename", "template", "class", "struct", "union", "enum",
}
_TAIL_OK_RE = re.compile(
    r"^(?:\s|const\b|volatile\b|override\b|final\b|mutable\b|constexpr\b|&&|&|try\b|"
    r"noexcept\b(?:\s*\((?:[^()]|\([^()]*\))*\))?|throw\s*\([^)]*\)|"
    r"[A-Z_][A-Z0-9_]{2,}\b(?:\s*\([^()]*\))?)*"
    r"(?:->.*|requires\b.*|(?<!:):(?!:).*|=\s*(?:0|default|delete)\s*)?$",
    re.S,
)
_CLASS_RE = re.compile(
    r"^\s*(?:typedef\s+)?(?:(?:export|inline)\s+)?"
    r"(class|struct|union|enum\s+class|enum\s+struct|enum)\b\s*"
    r"(?:[A-Z_][A-Z0-9_]*\s+)?(?:alignas\s*\((?:[^()]|\([^()]*\))*\)\s*)?"
    r"([A-Za-z_][\w:]*)?\s*(?:<.*>)?\s*(?:final\b\s*)?(?::(?!:).*)?$",
    re.S,
)
_NAMESPACE_RE = re.compile(r"^\s*(?:inline\s+)?namespace\b\s*(.*?)\s*$", re.S)
_EXTERN_RE = re.compile(r"^\s*extern\s*$")
_ALIAS_RE = re.compile(r"^\s*(?:template\s*<.*>\s*)?using\s+([A-Za-z_]\w*)\s*=", re.S)
_TYPEDEF_RE = re.compile(r"^\s*typedef\b.*?([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", re.S)
_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", re.M)
_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"]+)[>"]', re.M)
_WS_RE = re.compile(r"\s+")
_LEADING_JUNK_RE = re.compile(r"^[\s;]*")
_OP_NAMES = {}


def _strip_template_prefixes(h):
    while True:
        m = re.match(r"\s*template\s*<", h)
        if not m:
            return h
        depth, pdepth, i = 1, 0, m.end()
        while i < len(h) and depth:
            c = h[i]
            if c == "(":
                pdepth += 1
            elif c == ")":
                pdepth -= 1
            elif pdepth == 0 and c == "<":
                depth += 1
            elif pdepth == 0 and c == ">":
                depth -= 1
            i += 1
        h = h[i:]


def _clean_header(h):
    """Remove access specifiers, template prefixes and attributes.  Returns
    (cleaned, offset_of_cleaned_start_in_h) where the offset is only used to
    locate the first meaningful character."""
    prev = None
    while prev != h:
        prev = h
        h = _ACCESS_RE.sub("", h, count=1)
    h = _strip_template_prefixes(h)
    return _ATTR_RE.sub(lambda m: " " * len(m.group(0)), h)


def _top_level_parens(h):
    """Yield (open_idx, close_idx) of parenthesis groups at depth 0."""
    depth, start = 0, -1
    for i, c in enumerate(h):
        if c == "(":
            if depth == 0:
                start = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0 and start >= 0:
                yield start, i
                start = -1
            if depth < 0:
                depth = 0


def _has_toplevel_assign(s):
    depth = 0
    for i, c in enumerate(s):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "=" and depth == 0:
            prev = s[i - 1] if i else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if prev not in "=!<>" and nxt != "=":
                return True
    return False


def analyse_function_header(h, allow_pure=False):
    """If header text h (masked) introduces a function, return
    (name, qualified_name_as_written, name_offset_in_h).  Otherwise None."""
    ops = []

    def sub_op(m):
        tok = m.group(1).strip()
        ops.append("operator " + _WS_RE.sub(" ", tok) if tok[:1].isalpha() and not tok.startswith(("new", "delete"))
                   else "operator" + _WS_RE.sub("", tok))
        return f"operator_PH{len(ops) - 1}" + " " * max(0, len(m.group(0)) - len(f"operator_PH{len(ops) - 1}"))

    hh = _OPERATOR_RE.sub(sub_op, h)
    for p_open, p_close in _top_level_parens(hh):
        before = hh[:p_open]
        m = _NAME_BEFORE_PAREN_RE.search(before)
        if not m:
            continue
        written = _WS_RE.sub("", m.group(1))
        last = written.split("::")[-1].lstrip("~")
        if last in _NOT_FUNC_NAMES:
            continue
        if _has_toplevel_assign(before):
            return None
        tail = hh[p_close + 1:]
        if not allow_pure and re.search(r"=\s*(?:0|default|delete)\s*$", tail):
            return None
        if not _TAIL_OK_RE.match(tail):
            continue
        name_written = written
        for k, op in enumerate(ops):
            name_written = name_written.replace(f"operator_PH{k}", op)
        comps = name_written.split("::")
        comps = [c if c.startswith("operator") else re.sub(r"<.*>$", "", c) for c in comps]
        return comps[-1], "::".join(comps), m.start(1)
    return None


# ---------------------------------------------------------------------------
# Scope scanner
# ---------------------------------------------------------------------------

_EVENT_RE = re.compile(r"[{}();]")
_BRACE_RE = re.compile(r"[{}]")


class _LineMap:
    def __init__(self, text):
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line(self, pos):
        return bisect.bisect_right(self.starts, pos)


def _match_brace(masked, open_pos):
    depth = 0
    for m in _BRACE_RE.finditer(masked, open_pos):
        if m.group(0) == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start()
    return len(masked) - 1


def _first_content(h, base):
    m = _LEADING_JUNK_RE.match(h)
    return base + (m.end() if m else 0)


def _content_start(raw, base):
    """Absolute position of the first meaningful character of a statement,
    skipping whitespace, stray semicolons and access specifiers (but keeping
    template<...> prefixes so slices include them)."""
    r = raw
    prev = None
    while prev != r:
        prev = r
        r = _ACCESS_RE.sub("", r, count=1)
    m = _LEADING_JUNK_RE.match(r)
    return base + (len(raw) - len(r)) + (m.end() if m else 0)


def _is_class_header(h):
    if not re.match(r"\s*(?:typedef\s+|export\s+|inline\s+)?(?:class|struct|union|enum)\b", h):
        return None
    cm = _CLASS_RE.match(h)
    if not cm:
        return None
    pre = re.sub(r"alignas\s*\((?:[^()]|\([^()]*\))*\)", "", h)
    pre = re.split(r"(?<!:):(?!:)", pre, maxsplit=1)[0]
    if "(" in pre:
        return None
    return cm.group(1).split()[0], (cm.group(2) or "").split("::")[-1]


def scan_cpp(text):
    """Return (symbols, includes) for one C++ source text.

    symbol = [kind, name, qname, start_line, end_line, name_line, signature]
    kinds: namespace- and class-level function definitions ("function"),
    "class"/"struct"/"union"/"enum" definitions, "decl" (function
    declarations), "alias" (using/typedef) and "macro" (#define).
    Function bodies are skipped wholesale (local classes/lambdas are not
    indexed).
    """
    masked = mask_source(text)
    lm = _LineMap(masked)
    symbols = []
    scopes = [["file", "", 0, None]]  # [kind, name, paren_depth, symbol_index]
    stmt_start = 0
    pos = 0
    n = len(masked)

    def qual(name):
        parts = [s[1] for s in scopes if s[0] in ("namespace", "class") and s[1]]
        return "::".join(parts + [name]) if parts else name

    def sig_of(a, b):
        return _WS_RE.sub(" ", masked[a:b]).strip()[:240]

    while pos < n:
        m = _EVENT_RE.search(masked, pos)
        if not m:
            break
        c, p = m.group(0), m.start()
        scope = scopes[-1]
        pos = p + 1
        if c == "(":
            scope[2] += 1
            continue
        if c == ")":
            scope[2] = max(0, scope[2] - 1)
            continue
        if c == ";":
            if scope[2] == 0:
                raw = masked[stmt_start:p]
                h = _clean_header(raw)
                hs = h.strip()
                if hs and not hs.startswith(("return", "friend class", "friend struct")):
                    a0 = _content_start(raw, stmt_start)
                    am = _ALIAS_RE.match(h)
                    tm = _TYPEDEF_RE.match(h) if hs.startswith("typedef") else None
                    if am or tm:
                        nm_ = (am or tm).group(1)
                        symbols.append(["alias", nm_, qual(nm_), lm.line(a0), lm.line(p), lm.line(a0), sig_of(a0, p)])
                    elif "(" in h:
                        fn = analyse_function_header(h, allow_pure=True)
                        if fn and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", fn[0]):
                            nl = lm.line(stmt_start + (len(raw) - len(h)) + fn[2])
                            symbols.append(["decl", fn[0], qual(fn[1]), lm.line(a0), lm.line(p), nl, sig_of(a0, p)])
            scope[2] = 0
            stmt_start = p + 1
            continue
        if c == "}":
            if len(scopes) > 1:
                closed = scopes.pop()
                if closed[3] is not None:
                    symbols[closed[3]][4] = lm.line(p)
            stmt_start = p + 1
            continue
        # c == "{" at namespace/class scope
        if scope[2] > 0:  # brace inside parentheses: default argument, lambda argument...
            pos = _match_brace(masked, p) + 1
            continue
        raw = masked[stmt_start:p]
        h = _clean_header(raw)
        hs = h.strip()
        a0 = _content_start(raw, stmt_start)
        # constructor member-initialiser brace `: m_a(x), m_b{y}` -> part of the header
        if re.search(r"\)\s*(?:noexcept\s*)?(?<!:):(?!:)", h) and re.search(r"[\w>]\s*$", h):
            pos = _match_brace(masked, p) + 1
            continue
        if re.match(r"\s*(?:inline\s+)?namespace\b", h):
            name = re.sub(r"\binline\b|\s", "", _NAMESPACE_RE.match(h).group(1))
            scopes.append(["namespace", name, 0, None])
            stmt_start = p + 1
            continue
        if _EXTERN_RE.match(h):
            scopes.append(["transparent", "", 0, None])
            stmt_start = p + 1
            continue
        cls = _is_class_header(h)
        if cls:
            kind, name = cls
            idx = None
            if name:
                symbols.append([kind, name, qual(name), lm.line(a0), lm.line(p), lm.line(a0), sig_of(a0, p)])
                idx = len(symbols) - 1
            scopes.append(["class", name, 0, idx])
            stmt_start = p + 1
            continue
        close = _match_brace(masked, p)
        fn = analyse_function_header(h) if "(" in h else None
        if fn:
            name_line = lm.line(stmt_start + (len(raw) - len(h)) + fn[2])
            symbols.append(["function", fn[0], qual(fn[1]), lm.line(a0), lm.line(close), name_line, sig_of(a0, p)])
            stmt_start = close + 1
            pos = close + 1
            continue
        if hs == "":
            scopes.append(["transparent", "", 0, None])
            stmt_start = p + 1
            continue
        # initialiser, member brace-init, lambda, unrecognised macro block: opaque;
        # the statement continues to its terminating ';'
        pos = close + 1

    for dm in _DEFINE_RE.finditer(text):
        ln = lm.line(dm.start())
        symbols.append(["macro", dm.group(1), dm.group(1), ln, ln, ln, ""])
    includes = [im.group(1) for im in _INCLUDE_RE.finditer(text)]
    return symbols, includes


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def iter_cpp_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in SKIP_DIRS and not d.startswith(SKIP_DIR_PREFIXES) and not d.startswith("."))
        for fn in sorted(filenames):
            if os.path.splitext(fn)[1] in CPP_EXTS:
                yield os.path.join(dirpath, fn)


def _scan_file(args):
    root, rel = args
    try:
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            text = f.read()
        sym, inc = scan_cpp(text)
        return rel, sym, inc, text.count("\n") + 1, len(text)
    except Exception as exc:  # pragma: no cover - defensive
        return rel, [], [], 0, 0, str(exc)


class Index:
    def __init__(self, root, data):
        self.root = root
        self.files = data["files"]
        self._by_name = None

    # -- construction -----------------------------------------------------
    @classmethod
    def load(cls, root, rebuild=False, verbose=False, jobs=None):
        cpath = cache_path(root)
        old = {}
        if cpath.is_file() and not rebuild:
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("version") == INDEX_VERSION and data.get("root") == str(root):
                    old = data["files"]
            except (OSError, ValueError):
                old = {}
        files, todo = {}, []
        for path in iter_cpp_files(str(root)):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            st = os.stat(path)
            prev = old.get(rel)
            if prev and prev["m"] == st.st_mtime_ns and prev["s"] == st.st_size:
                files[rel] = prev
            else:
                files[rel] = {"m": st.st_mtime_ns, "s": st.st_size}
                todo.append(rel)
        if todo:
            if verbose:
                print(f"[ctx] indexing {len(todo)} changed file(s)...", file=sys.stderr)
            work = [(str(root), rel) for rel in todo]
            if len(todo) > 40:
                jobs = jobs or min(32, os.cpu_count() or 2)
                with ProcessPoolExecutor(max_workers=jobs) as pool:
                    results = list(pool.map(_scan_file, work, chunksize=8))
            else:
                results = [_scan_file(w) for w in work]
            for res in results:
                rel, sym, inc, nlines, nchars = res[:5]
                files[rel].update({"sym": sym, "inc": inc, "n": nlines, "c": nchars})
        if todo or len(files) != len(old):
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": INDEX_VERSION, "root": str(root), "files": files}, f,
                          separators=(",", ":"))
            os.replace(tmp, cpath)
        return cls(root, {"files": files})

    # -- queries -------------------------------------------------------------
    def all_symbols(self):
        for rel, info in self.files.items():
            for s in info.get("sym", ()):
                yield rel, s

    def by_name(self):
        if self._by_name is None:
            d = {}
            for rel, s in self.all_symbols():
                d.setdefault(s[1], []).append((rel, s))
            self._by_name = d
        return self._by_name

    def lookup(self, query, kinds=None, file_filter=None, contains=False):
        """Match on the bare name, or on a trailing qualified suffix A::b."""
        q = query.strip()
        parts = [p for p in q.split("::") if p]
        out = []
        if contains:
            ql = q.lower()
            cand = ((rel, s) for rel, s in self.all_symbols() if ql in s[2].lower())
        else:
            cand = self.by_name().get(parts[-1] if parts else q, [])
        for rel, s in cand:
            if kinds and s[0] not in kinds:
                continue
            if file_filter and file_filter not in rel:
                continue
            if not contains and len(parts) > 1:
                qparts = [p for p in s[2].split("::") if p]
                if qparts[-len(parts):] != parts:
                    continue
            out.append((rel, s))
        out.sort(key=lambda t: (_kind_rank(t[1][0]), _path_rank(t[0]), t[0], t[1][3]))
        return out

    def enclosing(self, rel, line, kinds=("function",)):
        best = None
        for s in self.files.get(rel, {}).get("sym", ()):
            if s[0] in kinds and s[3] <= line <= s[4]:
                if best is None or (s[4] - s[3]) < (best[4] - best[3]):
                    best = s
        return best

    def resolve_path(self, path):
        """Map an arbitrary (absolute/build) path to an indexed repo path."""
        p = path.replace("\\", "/")
        if p in self.files:
            return p
        try:
            rp = os.path.relpath(os.path.realpath(p), self.root).replace(os.sep, "/")
            if rp in self.files:
                return rp
        except ValueError:
            pass
        best = None
        base = p.rsplit("/", 1)[-1]
        for rel in self.files:
            if rel.rsplit("/", 1)[-1] == base and (p.endswith("/" + rel) or p == rel):
                if best is None or len(rel) > len(best):
                    best = rel
        if best is None:
            cands = [rel for rel in self.files if rel.rsplit("/", 1)[-1] == base]
            if len(cands) == 1:
                best = cands[0]
        return best


def _kind_rank(kind):
    return {"function": 0, "class": 1, "struct": 1, "union": 1, "enum": 2, "decl": 3, "alias": 4,
            "macro": 5}.get(kind, 9)


def _path_rank(rel):
    for i, pre in enumerate(("src/", "include/", "tools/", "bench/", "tests/")):
        if rel.startswith(pre):
            return i
    return 9


def read_lines(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
        return f.read().split("\n")


def leading_comment_start(lines, start):
    """1-based line where the contiguous comment block above `start` begins."""
    i = start - 2
    taken = 0
    while i >= 0 and taken < 15:
        t = lines[i].strip()
        if t.startswith(("//", "/*", "*", "*/")):
            i -= 1
            taken += 1
        else:
            break
    return i + 2


def render_range(lines, a, b, mark=None, header=None):
    out = []
    if header:
        out.append(header)
    width = len(str(b))
    for ln in range(a, b + 1):
        if 1 <= ln <= len(lines):
            flag = ">>" if mark is not None and ln == mark else "  "
            out.append(f"{flag}{ln:>{width}}| {lines[ln - 1]}")
    return out


# ---------------------------------------------------------------------------
# CMake test registry
# ---------------------------------------------------------------------------

_CMAKE_CMD_RE = re.compile(r"^[ \t]*([A-Za-z_]\w*)[ \t]*\(", re.M)
_UBIQUITOUS_CONDS = {"COSMOSIM_ENABLE_TESTS", "BUILD_TESTING"}


def _cmake_args(text, open_idx):
    depth, i = 0, open_idx
    while i < len(text):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        elif c == '"':
            j = text.find('"', i + 1)
            i = j if j > 0 else i
        i += 1
    body = text[open_idx + 1:i]
    return re.findall(r'"[^"]*"|[^\s"]+', body), i


def _strip_cmake_comments(text):
    out = []
    for line in text.split("\n"):
        if "#" in line:
            in_q = False
            for i, ch in enumerate(line):
                if ch == '"':
                    in_q = not in_q
                elif ch == "#" and not in_q and not (i and line[i - 1] == "$"):
                    line = line[:i]
                    break
        out.append(line)
    return "\n".join(out)


def load_test_registry(root):
    exes, tests = {}, {}
    files = [root / "CMakeLists.txt"] + sorted((root / "cmake").glob("*.cmake")) + \
        sorted(p for p in root.glob("*/**/CMakeLists.txt")
               if not any(part in SKIP_DIRS or part.startswith(SKIP_DIR_PREFIXES)
                          for part in p.parts[len(root.parts):-1]))
    for cf in files:
        try:
            text = _strip_cmake_comments(cf.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        reldir = os.path.relpath(cf.parent, root).replace(os.sep, "/")
        reldir = "" if reldir == "." else reldir + "/"
        conds, loops = [], []

        def expand(name):
            names = [name]
            for var, items in loops:
                if "${" + var + "}" in name:
                    names = [n.replace("${" + var + "}", it) for n in names for it in items]
            return names

        for m in _CMAKE_CMD_RE.finditer(text):
            cmd = m.group(1).lower()
            args, _ = _cmake_args(text, m.end() - 1)
            args = [a.strip('"') for a in args]
            if cmd == "foreach" and args:
                items = args[3:] if args[1:3] == ["IN", "ITEMS"] else ([] if "IN" in args[1:2] else args[1:])
                loops.append((args[0], items))
            elif cmd == "endforeach" and loops:
                loops.pop()
            elif cmd == "if":
                conds.append(" ".join(args))
            elif cmd == "elseif" and conds:
                conds[-1] = " ".join(args)
            elif cmd == "else" and conds:
                conds[-1] = f"NOT ({conds[-1]})"
            elif cmd == "endif" and conds:
                conds.pop()
            elif cmd == "add_executable" and args:
                srcs = []
                for a in args[1:]:
                    a = re.sub(r"^\$\{(?:CMAKE_SOURCE_DIR|PROJECT_SOURCE_DIR|CMAKE_CURRENT_SOURCE_DIR)\}/", "", a)
                    if os.path.splitext(a)[1] in CPP_EXTS:
                        srcs.append(reldir + a if reldir and not a.startswith(reldir) else a)
                exes[args[0]] = srcs
            elif cmd == "add_test" and args:
                if args[0] == "NAME" and len(args) > 1:
                    name = args[1]
                    rest = args[args.index("COMMAND") + 1:] if "COMMAND" in args else args[2:]
                else:
                    name, rest = args[0], args[1:]
                for nm in (expand(name) if loops else [name]):
                    tests[nm] = {"cmd": rest, "labels": [], "file": str(cf.name),
                                 "conds": [c for c in conds if c and c not in _UBIQUITOUS_CONDS]}
            elif cmd in ("cosmosim_mark_runtime_truth_test", "cosmosim_append_test_labels") and args:
                for nm in (expand(args[0]) if loops else [args[0]]):
                    t = tests.get(nm)
                    if t is not None:
                        extra = ["runtime_truth", "p0"] if cmd == "cosmosim_mark_runtime_truth_test" else []
                        t["labels"] = sorted(set(t["labels"] + extra + args[1:]))
            elif cmd == "set_tests_properties" and "LABELS" in args:
                lab = args[args.index("LABELS") + 1].split(";") if args.index("LABELS") + 1 < len(args) else []
                for tn in args[:args.index("PROPERTIES")] if "PROPERTIES" in args else []:
                    if tn in tests:
                        tests[tn]["labels"] = sorted(set(tests[tn]["labels"] + lab))
    for name, t in tests.items():
        srcs = []
        for tok in t["cmd"]:
            for cand in re.findall(r"\$<TARGET_FILE:([^>]+)>", tok) + [tok]:
                if cand in exes:
                    srcs.extend(exes[cand])
            clean = re.sub(r"^\$\{(?:CMAKE_SOURCE_DIR|PROJECT_SOURCE_DIR|CMAKE_CURRENT_SOURCE_DIR)\}/", "", tok)
            if clean.endswith((".py", ".cmake", ".sh")) and (root / clean).exists():
                srcs.append(clean)
        t["sources"] = sorted(set(srcs))
    return tests


# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------

HISTORY_RE = re.compile(
    r"(pass\d|_status|audit|closeout|closure|preflight|after_action|amendment|corrective|campaign|"
    r"exec_plan|handoff|verdict|patch_plan|attempt|recap|repair|_report|round\d|continuation|"
    r"readiness|acceptance|_notes|change_map|freeze|stabilization|_20\d\d|_v0\d_status)", re.I)
LEDGER_DOCS = ["docs/repair_open_issues.md", "docs/repair_state_recap.md", "CURRENT_STATUS.md",
               "docs/releases/known_issues.md"]
_HEADING_RE = re.compile(r"^(#{1,5})\s+(.*\S)\s*$")
_STATUS_RE = re.compile(r"\b(OPEN|CLOSED|RESOLVED|NOT RUN|BUILT AND RUN|BLOCKED|FIXED|PENDING|SUPERSEDED)\b")


def load_routes(root):
    p = Path(__file__).resolve().parent / "doc_routes.json"
    if not p.is_file():
        p = root / "tools" / "ctx" / "doc_routes.json"
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"modules": {}, "aliases": {}}


def module_of_path(rel, routes):
    mods = routes.get("modules", {})
    parts = rel.split("/")
    aliases = routes.get("aliases", {})
    for i, part in enumerate(parts[:-1]):
        if i == 0 or parts[i - 1] in ("src", "cosmosim", "unit", "integration", "validation"):
            if part in mods:
                return part
            if part in aliases:
                return aliases[part]
    stem = parts[-1]
    for alias, mod in sorted(routes.get("aliases", {}).items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(^|_){re.escape(alias)}(_|\.|$)", stem):
            return mod
    for part in parts:
        if part in mods:
            return part
    return None


_DATE_RE = re.compile(r"(20\d\d)-?(\d\d)-?(\d\d)")


def _section_date(sec):
    """yyyymmdd from the heading breadcrumb, 0 if undated."""
    best = 0
    for text in [sec["title"]] + sec["path"]:
        for y, mth, d in _DATE_RE.findall(text):
            if "01" <= mth <= "12" and "01" <= d <= "31":
                best = max(best, int(y + mth + d))
    return best


def doc_sections(root, rel):
    try:
        lines = (root / rel).read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        return []
    sections, path, fence = [], [], False
    cur = None
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence else _HEADING_RE.match(line)
        if m:
            if cur:
                cur["end"] = i - 1
                sections.append(cur)
            level = len(m.group(1))
            path = [p for p in path if p[0] < level] + [(level, m.group(2))]
            cur = {"file": rel, "start": i, "end": i, "title": m.group(2), "path": [p[1] for p in path[:-1]],
                   "lines": lines}
        elif cur is None:
            cur = {"file": rel, "start": 1, "end": 1, "title": "(preamble)", "path": [], "lines": lines}
    if cur:
        cur["end"] = len(lines)
        sections.append(cur)
    return sections


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _fmt_sym(rel, s, show_sig=True):
    kind, name, qn, a, b, nl = s[:6]
    rng = f"{a}" if a == b else f"{a}-{b}"
    out = f"{kind:<8} {qn}  {rel}:{rng}"
    if kind in DEF_KINDS:
        out += f"  ({b - a + 1} lines)"
    if show_sig and s[6]:
        out += f"\n         {s[6][:200]}"
    return out


def cmd_sym(idx, args):
    kinds = set(args.kind.split(",")) if args.kind else None
    res = idx.lookup(args.name, kinds=kinds, file_filter=args.file, contains=args.contains)
    if not res:
        print(f"ctx sym: no symbol matching '{args.name}'. Try --contains, or rg.")
        return 1
    for rel, s in res[:args.limit]:
        print(_fmt_sym(rel, s, show_sig=not args.brief))
    if len(res) > args.limit:
        print(f"... {len(res) - args.limit} more (narrow with --file/--kind or a Class:: qualifier)")
    return 0


def cmd_outline(idx, args):
    rel = idx.resolve_path(args.file)
    if not rel:
        print(f"ctx outline: '{args.file}' is not an indexed C++ file")
        return 1
    info = idx.files[rel]
    kinds = {"function", "class", "struct", "union", "enum"} | ({"decl", "alias"} if args.decls else set())
    syms = sorted((s for s in info.get("sym", ()) if s[0] in kinds), key=lambda s: (s[3], -s[4]))
    print(f"{rel}: {info.get('n', '?')} lines, ≈{fmt_tokens(info.get('c', 0) // 4)} tokens if read whole")
    for s in syms:
        rng = f"{s[3]}-{s[4]}"
        size = f"{s[4] - s[3] + 1:>5}" if s[0] in DEF_KINDS else "     "
        print(f"  {rng:>11} {size}  {s[0]:<8} {s[2]}")
    if not syms:
        print("  (no definitions found)")
    return 0


def _parse_loc(spec):
    m = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", spec)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3)) if m.group(3) else None


def cmd_slice(idx, args):
    out = []
    loc = _parse_loc(args.target)
    targets = []
    if loc and idx.resolve_path(loc[0]):
        rel = idx.resolve_path(loc[0])
        a, b = loc[1], loc[2]
        if b is not None:
            targets.append((rel, None, a, b, None))
        else:
            s = idx.enclosing(rel, a, kinds=tuple(DEF_KINDS))
            if s is None:
                targets.append((rel, None, max(1, a - args.context), a + args.context, a))
            else:
                targets.append((rel, s, s[3], s[4], a))
    else:
        kinds = set(args.kind.split(",")) if args.kind else DEF_KINDS
        res = idx.lookup(args.target, kinds=kinds, file_filter=args.file)
        if not res:
            res_decl = idx.lookup(args.target, kinds={"decl", "alias"}, file_filter=args.file)
            if res_decl:
                print(f"ctx slice: '{args.target}' is only declared (no body indexed):")
                for rel, s in res_decl[:10]:
                    print("  " + _fmt_sym(rel, s, show_sig=True).replace("\n", "\n  "))
                return 0
            print(f"ctx slice: no definition matching '{args.target}' (try ctx sym --contains)")
            return 1
        total = sum(s[4] - s[3] + 1 for _, s in res)
        if len(res) > 1 and not args.all and (len(res) > 4 or total > args.max_lines):
            print(f"ctx slice: '{args.target}' is ambiguous ({len(res)} definitions, {total} lines). "
                  f"Pick one by file:line, Class:: qualifier, --file, or pass --all:")
            for rel, s in res[:25]:
                print(f"  {s[0]:<8} {s[2]}  {rel}:{s[3]}-{s[4]}")
            return 2
        for rel, s in res:
            targets.append((rel, s, s[3], s[4], None))
    for rel, s, a, b, mark in targets:
        lines = read_lines(idx.root, rel)
        if s is not None and not args.no_doc:
            a = leading_comment_start(lines, a)
        title = f"// {rel}:{a}-{b}" + (f"  [{s[0]} {s[2]}]" if s else "")
        length = b - a + 1
        if length > args.max_lines and not args.full:
            if mark:
                head_end = min(b, (s[5] if s else a) + 3)
                lo, hi = max(head_end + 1, mark - args.max_lines // 2), min(b, mark + args.max_lines // 2)
                out += render_range(lines, a, head_end, header=title + f"  ({length} lines; window around {mark})")
                out.append(f"  ... lines {head_end + 1}-{lo - 1} omitted ...")
                out += render_range(lines, lo, hi, mark=mark)
                if hi < b:
                    out.append(f"  ... lines {hi + 1}-{b} omitted (ctx slice {rel}:{hi + 1}-{b}) ...")
            else:
                cut = a + args.max_lines - 1
                out += render_range(lines, a, cut, header=title + f"  ({length} lines; truncated)")
                out.append(f"  ... {b - cut} more lines: ctx slice {rel}:{cut + 1}-{b}  (or --full)")
        else:
            out += render_range(lines, a, b, mark=mark, header=title)
        out.append("")
    text = "\n".join(out)
    print(text)
    if not args.quiet:
        print(f"-- ctx: {text.count(chr(10))} lines, ≈{fmt_tokens(approx_tokens(text))} tokens")
    return 0


def _grep_word(root, name, extra_paths=None):
    """Return list of (rel, line, col, text) for `name(` call-like hits."""
    pat = rf"\b{re.escape(name)}\b\s*(?:<[^;{{}}()]*>)?\s*\("
    roots = extra_paths or ["src", "include", "tests", "tools", "bench", "validation", "python"]
    roots = [r for r in roots if (root / r).exists()]
    hits = []
    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "-n", "--column", "--no-heading", "--color", "never", "-e", pat]
        for ext in sorted(CPP_EXTS):
            cmd += ["-g", f"*{ext}"]
        proc = subprocess.run(cmd + roots, cwd=root, capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            parts = line.split(":", 3)
            if len(parts) == 4 and parts[1].isdigit():
                hits.append((parts[0].replace("\\", "/"), int(parts[1]), int(parts[2]), parts[3]))
    else:
        cre = re.compile(pat)
        for r in roots:
            for path in iter_cpp_files(str(root / r)):
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                for i, line in enumerate(read_lines(root, rel), 1):
                    m = cre.search(line)
                    if m:
                        hits.append((rel, i, m.start() + 1, line))
    return hits


def find_callers(idx, name):
    bare = name.split("::")[-1]
    hits = _grep_word(idx.root, bare)
    decl_lines = {(rel, s[5]) for rel, s in idx.by_name().get(bare, []) if s[0] in ("function", "decl")}
    masked_cache, groups = {}, {}
    for rel, ln, col, text in hits:
        if (rel, ln) in decl_lines:
            continue
        if rel not in masked_cache:
            try:
                masked_cache[rel] = mask_source("\n".join(read_lines(idx.root, rel))).split("\n")
            except OSError:
                masked_cache[rel] = None
        ml = masked_cache[rel]
        if ml is not None and ln <= len(ml) and bare not in ml[ln - 1]:
            continue  # inside a comment or string
        enc = idx.enclosing(rel, ln)
        key = (rel, enc[2], enc[3], enc[4]) if enc else (rel, "<file scope>", 0, 0)
        groups.setdefault(key, []).append((ln, text.strip()))
    return groups


def cmd_callers(idx, args):
    groups = find_callers(idx, args.name)
    if args.file:
        groups = {k: v for k, v in groups.items() if args.file in k[0]}
    if not groups:
        print(f"ctx callers: no call sites of '{args.name}' found")
        return 1
    order = sorted(groups.items(), key=lambda kv: (_path_rank(kv[0][0]), kv[0][0], kv[0][2]))
    n_sites = sum(len(v) for v in groups.values())
    print(f"{n_sites} call site(s) of {args.name}( in {len(groups)} function(s)  [name-based: overloads/same-named "
          f"methods are not distinguished]")
    shown = 0
    for (rel, qn, a, b), sites in order:
        if shown >= args.limit:
            print(f"... {len(order) - shown} more callers (use --file to narrow)")
            break
        rng = f"{rel}:{a}-{b}" if a else rel
        print(f"  {qn}  {rng}")
        for ln, text in sites[:3]:
            print(f"      {ln}: {text[:150]}")
        if len(sites) > 3:
            print(f"      ... +{len(sites) - 3} more in this function")
        shown += 1
    return 0


_COMMON_NAMES = {"size", "data", "begin", "end", "get", "set", "run", "main", "clear", "reset", "empty",
                 "value", "count", "name", "init", "update", "apply", "make", "create", "build", "check",
                 "validate", "load", "save", "write", "read", "push", "pop", "find", "at", "swap", "resize",
                 "reserve", "step", "execute", "compute", "process", "operator()", "operator=", "operator==",
                 "describe", "toString", "kind", "type", "id", "index", "valid", "isValid", "ok", "status", "finalize",
                 "initialize", "close", "open", "flush", "summary", "report", "total", "append", "insert", "erase"}


def tests_for(idx, target, limit=8):
    root = idx.root
    registry = load_test_registry(root)
    rel = idx.resolve_path(target) if ("/" in target or "." in target) else None
    names, headers = set(), set()
    if rel:
        own = [s for s in idx.files[rel].get("sym", ()) if s[0] in ("function", "class", "struct", "enum", "decl")]
        names = {s[1] for s in own if len(s[1]) > 3 and s[1] not in _COMMON_NAMES and not s[1].startswith("operator")}
        stem = os.path.splitext(os.path.basename(rel))[0]
        if rel.endswith((".hpp", ".h", ".hh", ".cuh")):
            headers.add(rel)
        for other in idx.files:
            if other.endswith((".hpp", ".h", ".hh")) and os.path.splitext(os.path.basename(other))[0] == stem \
                    and not other.startswith("tests/"):
                headers.add(other)
        fnames = {s[1] for s in own if s[0] == "function"} - _COMMON_NAMES
        if fnames:
            counts = {}
            for name in fnames:
                for orel, s in idx.by_name().get(name, []):
                    if s[0] == "decl" and orel.endswith((".hpp", ".h")) and not orel.startswith("tests/"):
                        counts[orel] = counts.get(orel, 0) + 1
            for h, cnt in counts.items():
                if cnt >= max(2, len(fnames) // 5):
                    headers.add(h)
    else:
        bare = target.split("::")[-1]
        names = {bare}
        for orel, s in idx.lookup(target):
            if orel.endswith((".hpp", ".h", ".hh")) and not orel.startswith("tests/"):
                headers.add(orel)
    header_keys = {h.split("include/", 1)[-1] for h in headers} | {os.path.basename(h) for h in headers}
    # test-support headers that pull in a target header
    support = {r for r, info in idx.files.items() if r.startswith("tests/") and r.endswith((".hpp", ".h"))
               and any(inc in header_keys or os.path.basename(inc) in header_keys for inc in info.get("inc", ()))}
    support_keys = {os.path.basename(s) for s in support}
    name_res = {n: re.compile(rf"\b{re.escape(n)}\b") for n in list(names)[:400]}
    scored = []
    text_cache = {}
    for tname, t in registry.items():
        score, reasons, mentioned = 0, [], set()
        for src in t["sources"]:
            info = idx.files.get(src)
            incs = info.get("inc", ()) if info else ()
            direct = [i for i in incs if i in header_keys or os.path.basename(i) in header_keys]
            if direct:
                score += 10
                reasons.append("includes " + ", ".join(sorted(set(os.path.basename(d) for d in direct))[:3]))
            via = [i for i in incs if os.path.basename(i) in support_keys]
            if via and not direct:
                score += 5
                reasons.append("via " + ", ".join(sorted(set(os.path.basename(v) for v in via))[:2]))
            if src not in text_cache:
                try:
                    text_cache[src] = (root / src).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    text_cache[src] = ""
            body = text_cache[src]
            for n, cre in name_res.items():
                if n in body and cre.search(body):
                    mentioned.add(n)
        if mentioned:
            score += min(len(mentioned), 15)
            reasons.append(f"mentions {len(mentioned)}: " + ", ".join(sorted(mentioned)[:4]) +
                           (" ..." if len(mentioned) > 4 else ""))
        if score >= (3 if rel else 1) or (score and not rel):
            scored.append((score, tname, t, reasons))
    scored.sort(key=lambda x: (-x[0], len(x[2]["conds"]), x[1]))
    return scored[:limit], headers, len(registry)


def cmd_tests_for(idx, args):
    rows, headers, ntests = tests_for(idx, args.target, args.limit)
    if not rows:
        print(f"ctx tests-for: no registered ctest covers '{args.target}' by include or name "
              f"({ntests} tests scanned). The evidence floor is the module preset run.")
        return 1
    if headers:
        print("headers considered: " + ", ".join(sorted(headers)[:6]))
    for score, name, t, reasons in rows:
        print(f"  {name}  [score {score}]")
        print(f"      src: {', '.join(t['sources'][:3]) or '?'}")
        if t["labels"]:
            print(f"      labels: {' '.join(t['labels'][:8])}")
        if t["conds"]:
            print(f"      requires: {' AND '.join(t['conds'])}")
        print(f"      why: {'; '.join(reasons)}")
    plain = [r[1] for r in rows if "$" not in r[1]]
    if plain:
        print(f"\nrun: ctest --preset test-cpu-debug --output-on-failure -R '^({'|'.join(plain)})$'")
        print("     (tests under `requires:` need the matching preset from docs/build_instructions.md)")
    return 0


def cmd_docs(idx_unused, args, root):
    routes = load_routes(root)
    mods = routes.get("modules", {})
    if not args.module:
        print("modules: " + ", ".join(sorted(mods)))
        print("usage: ctx docs <module|path>")
        return 0
    mod = args.module
    if mod not in mods:
        guess = module_of_path(mod, routes) or routes.get("aliases", {}).get(mod)
        if not guess:
            print(f"ctx docs: unknown module '{mod}'. Known: {', '.join(sorted(mods))}")
            return 1
        print(f"({mod} -> module '{guess}')")
        mod = guess
    entry = mods[mod]
    print(f"# {mod}: {entry.get('summary', '')}")
    print(f"code: {', '.join(entry.get('code', []))}")
    print("\ncanonical docs (read these; large ones by section with `ctx notes --doc`):")
    canon = set()
    for d in entry.get("docs", []):
        p = root / d
        canon.add(d)
        if not p.is_file():
            print(f"  [missing] {d}")
            continue
        size = p.stat().st_size
        hint = f"  -> query: ctx notes --doc {Path(d).stem} <terms>" if size > 40000 else ""
        print(f"  {d}  (≈{fmt_tokens(size // 4)} tok){hint}")
    for note in entry.get("notes", []):
        print(f"  note: {note}")
    # history docs that mention this module
    keys = [mod] + [a for a, m in routes.get("aliases", {}).items() if m == mod]
    hist = []
    for p in sorted((root / "docs").rglob("*.md")):
        rel = p.relative_to(root).as_posix()
        if rel in canon or rel in LEDGER_DOCS:
            continue
        stem = p.stem.lower()
        if HISTORY_RE.search(stem) and any(re.search(rf"(^|_){re.escape(k)}(_|$|\d)", stem) for k in keys):
            hist.append((rel, p.stat().st_size))
    if hist:
        tot = sum(s for _, s in hist)
        print(f"\nhistory ({len(hist)} pass/audit/closeout docs, ≈{fmt_tokens(tot // 4)} tok): evidence archive, "
              f"read only when the task cites one:")
        for rel, s in hist[:args.limit]:
            print(f"  {rel}")
        if len(hist) > args.limit:
            print(f"  ... +{len(hist) - args.limit} more")
    print(f"\nknown blockers: ctx notes {mod}   (searches {', '.join(Path(d).name for d in LEDGER_DOCS)})")
    return 0


def cmd_notes(root, args):
    terms = [t.lower() for t in args.terms]
    if args.doc:
        docs = []
        for want in args.doc:
            matches = sorted(p.relative_to(root).as_posix() for p in root.glob("**/*.md")
                             if want.lower() in p.relative_to(root).as_posix().lower()
                             and not any(part.startswith(("build", ".git", "cmake-build"))
                                         for part in p.parts[len(root.parts):-1]))
            if not matches:
                print(f"ctx notes: no markdown file matches '{want}'")
                return 1
            docs += matches[:5]
    elif args.all:
        docs = sorted(p.relative_to(root).as_posix() for p in (root / "docs").rglob("*.md"))
        docs = [d for d in LEDGER_DOCS if (root / d).exists()] + [d for d in docs if d not in LEDGER_DOCS]
    else:
        docs = [d for d in LEDGER_DOCS if (root / d).exists()]
    if args.show:
        loc = _parse_loc(args.show)
        if not loc:
            print("ctx notes --show expects FILE:LINE")
            return 1
        for sec in doc_sections(root, loc[0]):
            if sec["start"] <= loc[1] <= sec["end"]:
                print("\n".join(sec["lines"][sec["start"] - 1:sec["end"]]))
                return 0
        print("ctx notes: no section at that location")
        return 1
    if not terms:
        print("ctx notes: give search terms (all must appear in a section unless --any)")
        return 1
    res = []
    order = 0
    for d in docs:
        for sec in doc_sections(root, d):
            order += 1
            body = "\n".join(sec["lines"][sec["start"] - 1:sec["end"]]).lower()
            title_l = (sec["title"] + " " + " ".join(sec["path"])).lower()
            found = [t for t in terms if t in body or t in title_l]
            if (args.any and found) or len(found) == len(terms):
                hits = sum(body.count(t) for t in terms)
                res.append((-len(found), -_section_date(sec), -min(hits, 20) // 5, order, sec))
    if not res:
        print(f"ctx notes: no section in {len(docs)} doc(s) contains all of: {' '.join(terms)}")
        return 1
    res.sort(key=lambda x: x[:4])
    out = [f"{len(res)} matching section(s) in {len(docs)} doc(s); showing {min(len(res), args.limit)} "
           f"(dated sections newest first)"]
    for *_, sec in res[:args.limit]:
        body_lines = sec["lines"][sec["start"] - 1:sec["end"]]
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
        statuses = sorted(set(_STATUS_RE.findall("\n".join(body_lines[:60]))))
        crumb = " > ".join(sec["path"][-2:] + [sec["title"]])
        out.append(f"\n== {sec['file']}:{sec['start']}-{sec['end']}  {crumb[:160]}"
                   + (f"  [{', '.join(statuses)}]" if statuses else ""))
        shown = body_lines[1:1 + args.max_lines]
        out += shown
        if len(body_lines) - 1 > args.max_lines:
            out.append(f"   ... +{len(body_lines) - 1 - args.max_lines} lines: ctx notes --show {sec['file']}:{sec['start']}")
    if len(res) > args.limit:
        out.append(f"\n... {len(res) - args.limit} more matching sections (add terms, or --limit)")
    text = "\n".join(out)
    print(text)
    print(f"-- ctx: ≈{fmt_tokens(approx_tokens(text))} tokens "
          f"(vs ≈{fmt_tokens(sum((root / d).stat().st_size for d in docs) // 4)} to read these docs whole)")
    return 0


# ---------------------------------------------------------------------------
# Fault-log context packs
# ---------------------------------------------------------------------------

_FRAME_PATTERNS = [
    # AddressSanitizer / LeakSanitizer / TSan / gdb-like "#N 0x... in func file:line:col"
    re.compile(r"^\s*#(?P<n>\d+)\s+0x[0-9a-fA-F]+\s+in\s+(?P<func>.+?)\s+(?P<file>[^\s()]+?):(?P<line>\d+)(?::\d+)?\s*$"),
    # gdb backtrace "#N  0x... in func (args) at file:line" or "#N  func (args) at file:line"
    re.compile(r"^\s*#(?P<n>\d+)\s+(?:0x[0-9a-fA-F]+\s+in\s+)?(?P<func>.+?)\s+\(.*\)\s+at\s+(?P<file>\S+?):(?P<line>\d+)\s*$"),
    # valgrind "==123==    at 0x...: func (file.cpp:123)"
    re.compile(r"^==\d+==\s+(?:at|by)\s+0x[0-9A-Fa-f]+:\s+(?P<func>.+?)\s+\((?P<file>[^\s():]+?):(?P<line>\d+)\)\s*$"),
]
_EXTERNAL_FRAME_RE = re.compile(r"^\s*#(\d+)\s+0x[0-9a-fA-F]+\s+in\s+(.+?)\s+\(([^)]*)\)\s*$|^==\d+==\s+(?:at|by)\s+0x[0-9A-Fa-f]+:\s+(.+?)\s+\(in\s+([^)]*)\)")
_UBSAN_RE = re.compile(r"^(?P<file>[^\s:]+\.(?:cpp|hpp|h|cc|cu)):(?P<line>\d+):(?:\d+:)?\s+runtime error:\s+(?P<msg>.*)$")
_COMPILER_RE = re.compile(r"^(?P<file>[^\s:]+\.(?:cpp|hpp|h|cc|cu)):(?P<line>\d+):(?:\d+:)?\s*(?P<msg>(?:fatal )?error:.*|Assertion.*)$")
_SECTION_RE = re.compile(r"(freed by thread|previously allocated by thread|allocated by thread|Address 0x[0-9a-f]+ is|"
                         r"Block was alloc'd at|Block was freed|Uninitialised value was created|is located)", re.I)
_HEADLINE_RE = re.compile(r"(ERROR: \w+Sanitizer.*|runtime error:.*|Invalid (?:read|write|free).*|Conditional jump.*|"
                          r"definitely lost.*|SUMMARY: .*|(?:READ|WRITE) of size.*|.*is located .*|Assertion .*failed.*|"
                          r"terminate called.*|Segmentation fault.*|signal SIG\w+.*|Process terminating.*|"
                          r"Address 0x[0-9A-Fa-f]+ is .*)")


def parse_fault_log(text, idx):
    sections = [{"label": "fault stack", "frames": []}]
    headlines = []
    for raw in text.splitlines():
        line = raw.rstrip()
        hm = _HEADLINE_RE.search(line)
        if hm and len(headlines) < 8:
            hl = hm.group(0).strip()
            if hl not in headlines:
                headlines.append(hl)
        sm = _SECTION_RE.search(line)
        if sm and not line.lstrip().startswith("#") and not re.search(r"\b(?:at|by) 0x", line):
            label = re.sub(r"^==\d+==\s*", "", line.strip()).strip(":")[:110]
            if sections[-1]["frames"]:
                sections.append({"label": label, "frames": []})
            elif len(sections) > 1:
                sections[-1]["label"] = label
            continue
        um = _UBSAN_RE.match(line.strip()) or _COMPILER_RE.match(line.strip())
        if um:
            rel = idx.resolve_path(um.group("file"))
            sections[-1]["frames"].append({"n": len(sections[-1]["frames"]), "func": um.group("msg")[:80],
                                           "file": um.group("file"), "line": int(um.group("line")), "rel": rel})
            continue
        for pat in _FRAME_PATTERNS:
            fm = pat.match(line)
            if fm:
                rel = idx.resolve_path(fm.group("file"))
                n = int(fm.group("n")) if "n" in fm.groupdict() and fm.group("n") else len(sections[-1]["frames"])
                if n == 0 and sections[-1]["frames"]:
                    sections.append({"label": "stack", "frames": []})
                sections[-1]["frames"].append({"n": n, "func": fm.group("func"), "file": fm.group("file"),
                                               "line": int(fm.group("line")), "rel": rel})
                break
        else:
            em = _EXTERNAL_FRAME_RE.match(line)
            if em:
                func = em.group(2) or em.group(4)
                lib = em.group(3) or em.group(5)
                n = int(em.group(1)) if em.group(1) else len(sections[-1]["frames"])
                if n == 0 and sections[-1]["frames"]:
                    sections.append({"label": "stack", "frames": []})
                sections[-1]["frames"].append({"n": n, "func": func, "file": lib, "line": 0, "rel": None})
    sections = [s for s in sections if s["frames"]]
    if not any(f["rel"] for s in sections for f in s["frames"]):
        # fallback: any repo path:line mentioned anywhere
        frames = []
        for m in re.finditer(r"([\w./-]+\.(?:cpp|hpp|h|cc|cu)):(\d+)", text):
            rel = idx.resolve_path(m.group(1))
            if rel:
                frames.append({"n": len(frames), "func": "?", "file": m.group(1), "line": int(m.group(2)), "rel": rel})
        if frames:
            sections = [{"label": "locations mentioned in log", "frames": frames}]
    return headlines, sections


def _short_func(func):
    f = re.sub(r"\(.*\)\s*(const)?\s*$", "", func)
    return f if len(f) <= 90 else "..." + f[-87:]


def build_pack(idx, root, headlines, sections, max_funcs=6, max_lines=100, title="context pack"):
    out = [f"# ctx {title}", ""]
    if headlines:
        out.append("## Fault")
        out += [f"- {h}" for h in headlines]
        out.append("")
    out.append("## Stacks (repo frames marked *)")
    picked, seen = [], set()
    per_section_quota = [max_funcs] + [max(2, max_funcs // 3)] * (len(sections) - 1)
    for si, sec in enumerate(sections):
        out.append(f"### {sec['label']}")
        ext_run = 0
        quota = per_section_quota[si] if si < len(per_section_quota) else 2
        for fr in sec["frames"]:
            if fr["rel"]:
                if ext_run:
                    out.append(f"    ... {ext_run} external frame(s)")
                    ext_run = 0
                out.append(f"  * #{fr['n']:<2} {_short_func(fr['func'])}  {fr['rel']}:{fr['line']}")
                enc = idx.enclosing(fr["rel"], fr["line"], kinds=tuple(DEF_KINDS))
                key = (fr["rel"], enc[3]) if enc else (fr["rel"], fr["line"])
                if key not in seen and quota > 0:
                    seen.add(key)
                    picked.append((sec["label"], fr, enc))
                    quota -= 1
            else:
                ext_run += 1
        if ext_run:
            out.append(f"    ... {ext_run} external frame(s)")
    out.append("")
    out.append("## Code at repo frames")
    known_types = {}
    for rel, s in idx.all_symbols():
        if s[0] in TYPE_KINDS and not rel.startswith("tests/"):
            known_types.setdefault(s[1], (rel, s))
    files_involved, type_score, fault_lines = [], {}, []
    section_rank = {}
    for label, fr, enc in picked:
        rank = section_rank.get(label, 0)
        section_rank[label] = rank + 1
        rel = fr["rel"]
        if rel not in files_involved:
            files_involved.append(rel)
        lines = read_lines(root, rel)
        # near frames get whole functions; deeper callers get a window around the call
        budget = max_lines if rank < 2 else max(24, max_lines // 4)
        if enc:
            a, b = leading_comment_start(lines, enc[3]), enc[4]
            head = f"### {enc[2]}  {rel}:{enc[3]}-{enc[4]}  (frame #{fr['n']} in {label}, line {fr['line']})"
        else:
            a, b = max(1, fr["line"] - budget // 2), fr["line"] + budget // 2
            head = f"### {rel}:{a}-{b}  (frame #{fr['n']}, no enclosing definition indexed)"
        out.append(head)
        out.append("```cpp")
        if b - a + 1 > budget:
            hend = min(b, (enc[5] if enc else a) + 1)
            lo = max(hend + 1, fr["line"] - int(budget * 0.6))
            hi = min(b, max(lo, fr["line"]) + int(budget * 0.4))
            body = render_range(lines, a, hend)
            if lo > hend + 1:
                body.append(f"   ... {lo - hend - 1} lines omitted ...")
            body += render_range(lines, lo, hi, mark=fr["line"])
            if hi < b:
                body.append(f"   ... {b - hi} lines omitted (ctx slice {rel}:{hi + 1}-{b}) ...")
        else:
            body = render_range(lines, a, b, mark=fr["line"])
        out += body
        out.append("```")
        if rank < 2 and 1 <= fr["line"] <= len(lines):
            fault_lines.append((rel, lines[fr["line"] - 1], enc))
        weight = 3 if rank < 2 else 1
        joined = "\n".join(body)
        for tname in set(re.findall(r"\b([A-Z][A-Za-z0-9_]{3,})\b", joined)):
            if tname in known_types and known_types[tname][1][0] != "enum":
                type_score[tname] = type_score.get(tname, 0) + weight * min(joined.count(tname), 5)
        if enc and rank < 2:
            for comp in enc[2].split("::")[:-1]:
                if comp in known_types:
                    type_score[comp] = type_score.get(comp, 0) + 100
    # helpers called on the faulting lines (index arithmetic, accessors): often where the bug is
    stack_names = {enc[1] for _, _, enc in picked if enc}
    callee_seen, callees = set(), []
    for rel, text, enc in fault_lines:
        for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", text):
            if name in stack_names or name in callee_seen or name in _NOT_FUNC_NAMES or name in _COMMON_NAMES:
                continue
            defs = [(r, s) for r, s in idx.lookup(name, kinds={"function"}) if not r.startswith("tests/")]
            if not defs or len(defs) > 3:
                continue
            callee_seen.add(name)
            # prefer the definition in the same class as the frame, then same module
            cls = enc[2].rsplit("::", 1)[0] if enc else ""
            defs.sort(key=lambda d: (0 if cls and d[1][2].startswith(cls) else 1,
                                     0 if d[0].split("/")[:2] == rel.split("/")[:2] else 1))
            callees.append(defs[0])
    if callees:
        out.append("")
        out.append("## Helpers called on the faulting lines")
        for rel, s in callees[:4]:
            lines = read_lines(root, rel)
            a, b = s[3], s[4]
            out.append(f"### {s[2]}  {rel}:{a}-{b}")
            out.append("```cpp")
            out += render_range(lines, a, min(b, a + 39))
            if b > a + 39:
                out.append(f"   ... {b - a - 39} more lines: ctx slice {rel}:{a + 40}-{b}")
            out.append("```")
            for tname in set(re.findall(r"\b([A-Z][A-Za-z0-9_]{3,})\b", s[2])):
                if tname in known_types:
                    type_score[tname] = type_score.get(tname, 0) + 50
    if type_score:
        out.append("")
        out.append("## Types at the fault (definitions)")
        for tname, _ in sorted(type_score.items(), key=lambda kv: -kv[1])[:3]:
            rel, s = known_types[tname]
            lines = read_lines(root, rel)
            a, b = s[3], s[4]
            out.append(f"### {s[0]} {s[2]}  {rel}:{a}-{b}")
            out.append("```cpp")
            if b - a + 1 > 45:
                out += render_range(lines, a, a + 44)
                out.append(f"   ... {b - a - 44} more lines: ctx slice {rel}:{a + 45}-{b}")
            else:
                out += render_range(lines, a, b)
            out.append("```")
    # tests
    out.append("")
    out.append("## Tests likely to exercise these files")
    merged = {}
    for rel in files_involved[:3]:
        rows, _, _ = tests_for(idx, rel, limit=6)
        for score, name, t, reasons in rows:
            if name not in merged or merged[name][0] < score:
                merged[name] = (score, t, reasons)
    if merged:
        for name, (score, t, reasons) in sorted(merged.items(), key=lambda kv: -kv[1][0])[:8]:
            req = f"  requires {' AND '.join(t['conds'])}" if t["conds"] else ""
            out.append(f"- {name}  ({'; '.join(reasons)[:120]}){req}")
    else:
        out.append("- none found by include/name; use the module preset run")
    # docs and ledger
    routes = load_routes(root)
    mods = []
    for rel in files_involved:
        m = module_of_path(rel, routes)
        if m and m not in mods:
            mods.append(m)
    if mods:
        out.append("")
        out.append("## Owning modules and contracts")
        for m in mods:
            docs = routes.get("modules", {}).get(m, {}).get("docs", [])
            out.append(f"- {m}: " + ", ".join(docs[:5]) + (f" (+{len(docs) - 5})" if len(docs) > 5 else ""))
    terms = []
    for _, fr, enc in picked:
        if enc and len(enc[1]) > 4 and enc[1] not in terms and enc[1] not in _COMMON_NAMES \
                and re.search(r"[A-Z_]", enc[1]):
            terms.append(enc[1])
    terms += [t for t, _ in sorted(type_score.items(), key=lambda kv: -kv[1])[:3] if t not in terms]
    ledger_hits = []
    for d in LEDGER_DOCS:
        if not (root / d).exists():
            continue
        for sec in doc_sections(root, d):
            body = "\n".join(sec["lines"][sec["start"] - 1:sec["end"]])
            found = [t for t in terms if t in body and re.search(rf"\b{re.escape(t)}\b", body)]
            if found:
                ledger_hits.append((-len(found), -_section_date(sec), found, sec))
    if ledger_hits:
        ledger_hits.sort(key=lambda x: x[:2])
        out.append("")
        out.append("## Ledger sections naming these symbols (`ctx notes --show FILE:LINE` for full text)")
        for _, _, found, sec in ledger_hits[:4]:
            out.append(f"- {sec['file']}:{sec['start']}  {sec['title'][:100]}  [{', '.join(found[:3])}]")
    out.append("")
    out.append("## Next queries")
    if picked:
        _, fr, enc = picked[0]
        if enc:
            out.append(f"- ctx callers {enc[1]}")
        out.append(f"- ctx outline {fr['rel']}")
    out.append("- ctx sym <TypeOrFunction>   ctx slice <Name|file:line>   ctx notes <terms>")
    text = "\n".join(out)
    return text + f"\n\n-- ctx: pack ≈{fmt_tokens(approx_tokens(text))} tokens\n"


def cmd_pack(idx, root, args):
    if args.log:
        text = sys.stdin.read() if args.log == "-" else Path(args.log).read_text(encoding="utf-8", errors="replace")
        headlines, sections = parse_fault_log(text, idx)
    else:
        headlines, frames = [], []
        for i, spec in enumerate(args.at or []):
            loc = _parse_loc(spec)
            rel = idx.resolve_path(loc[0]) if loc else None
            if not rel:
                print(f"ctx pack: cannot resolve '{spec}'")
                return 1
            frames.append({"n": i, "func": "", "file": loc[0], "line": loc[1], "rel": rel})
        sections = [{"label": "requested locations", "frames": frames}]
    if not any(f["rel"] for s in sections for f in s["frames"]):
        print("ctx pack: no frames resolving to repository files were found in the log.\n"
              "Build with -g (e.g. the asan preset) so frames carry file:line, or pass --at FILE:LINE.")
        return 1
    text = build_pack(idx, root, headlines, sections, args.max_funcs, args.max_lines,
                      title="fault context pack" if args.log else "context pack")
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"ctx pack: wrote {args.output} (≈{fmt_tokens(approx_tokens(text))} tokens)")
    else:
        sys.stdout.write(text)
    return 0


def cmd_stats(idx, args):
    files = idx.files
    tot_lines = sum(f.get("n", 0) for f in files.values())
    tot_chars = sum(f.get("c", 0) for f in files.values())
    kinds = {}
    for _, s in idx.all_symbols():
        kinds[s[0]] = kinds.get(s[0], 0) + 1
    print(f"indexed C++ files: {len(files)}  lines: {tot_lines}  ≈{fmt_tokens(tot_chars // 4)} tokens to read all")
    print("symbols: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    print(f"cache: {cache_path(idx.root)}")
    big = sorted(files.items(), key=lambda kv: -kv[1].get("n", 0))[:args.limit]
    print("\nlargest files (prefer `ctx outline` + `ctx slice` over reading these whole):")
    for rel, f in big:
        print(f"  {f.get('n', 0):>6} lines ≈{fmt_tokens(f.get('c', 0) // 4):>6} tok  {rel}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="ctx",
        description="Deterministic code-navigation queries for CHUI agents (local, no model calls).",
        epilog="Typical loop: ctx docs <module> -> ctx notes <terms> -> ctx sym/outline/slice -> "
               "ctx callers -> ctx tests-for.  Faults: ctx pack --log asan.txt")
    p.add_argument("--root", help="repository root (default: auto-detect)")
    p.add_argument("--rebuild", action="store_true", help="rebuild the index from scratch")
    p.add_argument("-j", "--jobs", type=int, help="parallel indexing workers")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sym", help="where a symbol is defined/declared (name or Class::name)")
    s.add_argument("name")
    s.add_argument("--kind", help="comma list: function,class,struct,enum,decl,alias,macro")
    s.add_argument("--file", help="substring filter on path")
    s.add_argument("--contains", action="store_true", help="substring match on qualified name")
    s.add_argument("--brief", action="store_true", help="omit signatures")
    s.add_argument("--limit", type=int, default=20)

    s = sub.add_parser("outline", help="definitions in one file with line ranges")
    s.add_argument("file")
    s.add_argument("--decls", action="store_true", help="also list declarations and aliases")

    s = sub.add_parser("slice", help="print a definition's source (name, Class::name, file:line, file:a-b)")
    s.add_argument("target")
    s.add_argument("--kind")
    s.add_argument("--file", help="substring filter on path")
    s.add_argument("--all", action="store_true", help="print every matching definition")
    s.add_argument("--full", action="store_true", help="never truncate")
    s.add_argument("--max-lines", type=int, default=220)
    s.add_argument("--context", type=int, default=25, help="lines around file:line outside any definition")
    s.add_argument("--no-doc", action="store_true", help="omit the comment block above the definition")
    s.add_argument("--quiet", action="store_true", help="omit the token footer")

    s = sub.add_parser("callers", help="call sites of a function, grouped by enclosing function")
    s.add_argument("name")
    s.add_argument("--file", help="substring filter on caller path")
    s.add_argument("--limit", type=int, default=30)

    s = sub.add_parser("tests-for", help="registered ctest targets that exercise a file or symbol")
    s.add_argument("target", help="repo path or symbol name")
    s.add_argument("--limit", type=int, default=8)

    s = sub.add_parser("docs", help="canonical docs for a module (vs. history/audit docs)")
    s.add_argument("module", nargs="?")
    s.add_argument("--limit", type=int, default=8)

    s = sub.add_parser("notes", help="search ledger/docs by section instead of reading them whole")
    s.add_argument("terms", nargs="*")
    s.add_argument("--doc", action="append", help="substring of a markdown path to search (repeatable)")
    s.add_argument("--all", action="store_true", help="search every docs/**/*.md")
    s.add_argument("--any", action="store_true", help="match sections with any term (default: all)")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--max-lines", type=int, default=30)
    s.add_argument("--show", help="print the whole section at FILE:LINE")

    s = sub.add_parser("pack", help="context package for a fault (ASan/UBSan/Valgrind/gdb log or --at)")
    s.add_argument("--log", help="log file, or - for stdin")
    s.add_argument("--at", action="append", help="FILE:LINE location (repeatable)")
    s.add_argument("--max-funcs", type=int, default=6)
    s.add_argument("--max-lines", type=int, default=100)
    s.add_argument("-o", "--output")

    s = sub.add_parser("stats", help="index statistics and largest files")
    s.add_argument("--limit", type=int, default=15)

    sub.add_parser("index", help="build/refresh the index and report its size")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = find_root(args.root)
    if args.cmd == "notes":
        return cmd_notes(root, args)
    if args.cmd == "docs":
        return cmd_docs(None, args, root)
    if args.cmd == "pack" and not args.log and not args.at:
        print("ctx pack: give --log FILE or --at FILE:LINE")
        return 1
    idx = Index.load(root, rebuild=args.rebuild, verbose=True, jobs=args.jobs)
    if args.cmd == "index":
        n = sum(len(f.get("sym", ())) for f in idx.files.values())
        print(f"ctx: {len(idx.files)} files, {n} symbols; cache {cache_path(root)}")
        return 0
    handlers = {"sym": cmd_sym, "outline": cmd_outline, "slice": cmd_slice, "callers": cmd_callers,
                "tests-for": cmd_tests_for, "stats": cmd_stats}
    if args.cmd == "pack":
        return cmd_pack(idx, root, args)
    return handlers[args.cmd](idx, args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
