#!/usr/bin/env python
"""Word-native display equations, built as OMML rather than typed as plain text.

WHY NOT PLAIN TEXT. The first Methods draft set its equations as ordinary runs in an indented
paragraph, which renders as a line of prose that happens to contain an equals sign. Word has a
native math format, the template already declares its namespace on the document root, and a
reader of a Methods section expects a fraction to be set as a fraction. Writing "the square root
of n times the mean of the residual product divided by its standard deviation" is a description
of an equation, not an equation.

THE SPEC LANGUAGE is a small LaTeX-flavoured subset, chosen because it is what a scientist
writes by hand and because a total parser over a closed set of constructs is auditable. Anything
unrecognised passes through as literal text, so a typo renders visibly instead of vanishing.

    a_{i}          subscript          a^{2}          superscript
    \\frac{a}{b}    fraction           \\sqrt{a}       radical
    \\hat{a}        hat accent         \\bar{a}        bar accent
    \\sum_{a}^{b}{body}               \\int_{a}^{b}{body}
    \\text{words}   upright text       \\,            thin space

NUMBERS INSIDE MATH. `checks.check_math_numbers` holds equations to a narrower rule than prose:
a bare single digit is notation (an index, an exponent, an integration limit) and anything else
has to trace to the ledger. A reported constant therefore cannot hide inside an equation, and
the convention that follows is that equations carry symbols while the prose carries the values.
"""
from __future__ import annotations

import re

from lxml import etree

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

# Upright by convention in mathematical typesetting: multi-letter function and operator names
# set italic read as a product of single-letter variables.
_UPRIGHT = {"log", "exp", "min", "max", "mean", "sd", "var", "cov", "diag"}


def _el(tag, parent=None):
    return etree.SubElement(parent, M + tag) if parent is not None else etree.Element(M + tag)


def _run(text: str, parent, upright: bool = False):
    r = _el("r", parent)
    if upright:
        rpr = _el("rPr", r)
        _el("nor", rpr)                       # normal (non-italic) math text
    t = _el("t", r)
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r


def _group(spec: str, parent):
    """Render `spec` into `parent`, which is any OMML element that holds math content."""
    for kind, payload in _tokenise(spec):
        if kind == "text":
            for word, is_fn in _split_functions(payload):
                if word:
                    _run(word, parent, upright=is_fn)
        elif kind == "sub":
            base, sub = payload
            node = _el("sSub", parent)
            _el("sSubPr", node)
            _group(base, _el("e", node))
            _group(sub, _el("sub", node))
        elif kind == "sup":
            base, sup = payload
            node = _el("sSup", parent)
            _el("sSupPr", node)
            _group(base, _el("e", node))
            _group(sup, _el("sup", node))
        elif kind == "subsup":
            base, sub, sup = payload
            node = _el("sSubSup", parent)
            _el("sSubSupPr", node)
            _group(base, _el("e", node))
            _group(sub, _el("sub", node))
            _group(sup, _el("sup", node))
        elif kind == "frac":
            num, den = payload
            node = _el("f", parent)
            _el("fPr", node)
            _group(num, _el("num", node))
            _group(den, _el("den", node))
        elif kind == "sqrt":
            node = _el("rad", parent)
            pr = _el("radPr", node)
            _el("degHide", pr).set(M + "val", "1")
            _el("deg", node)
            _group(payload, _el("e", node))
        elif kind in ("hat", "bar"):
            node = _el("acc", parent)
            pr = _el("accPr", node)
            _el("chr", pr).set(M + "val", "̂" if kind == "hat" else "̄")
            _group(payload, _el("e", node))
        elif kind == "nary":
            char, lo, hi, body = payload
            node = _el("nary", parent)
            pr = _el("naryPr", node)
            _el("chr", pr).set(M + "val", char)
            _el("limLoc", pr).set(M + "val", "undOvr" if char == "∑" else "subSup")
            if not lo:
                _el("subHide", pr).set(M + "val", "1")
            if not hi:
                _el("supHide", pr).set(M + "val", "1")
            _group(lo, _el("sub", node))
            _group(hi, _el("sup", node))
            _group(body, _el("e", node))
        elif kind == "upright":
            _run(payload, parent, upright=True)
    return parent


def _split_functions(text: str):
    """Split literal text so a function name is emitted upright and the rest italic."""
    if not text:
        return []
    out, pos = [], 0
    for m in re.finditer(r"\b(" + "|".join(sorted(_UPRIGHT, key=len, reverse=True)) + r")\b", text):
        if m.start() > pos:
            out.append((text[pos:m.start()], False))
        out.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


# Named symbols. A command with no entry here renders as its own literal text, so a typo is
# visible in the document instead of silently dropping the symbol it meant.
_SYMBOL = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "sigma": "σ", "tau": "τ", "phi": "φ", "rho": "ρ", "theta": "θ",
    "Delta": "Δ", "Sigma": "Σ", "Phi": "Φ", "Lambda": "Λ",
    "partial": "∂", "cdot": "·", "times": "×", "in": "∈", "to": "→", "infty": "∞",
    "leq": "≤", "geq": "≥", "neq": "≠", "approx": "≈", "hatvar": "̂",
}
_CMD = re.compile(r"\\(frac|sqrt|hat|bar|text|sum|int|prod|,|"
                  + "|".join(sorted(_SYMBOL, key=len, reverse=True)) + r")")


def _brace(s: str, i: int) -> tuple[str, int]:
    """Content of the brace group starting at `i`, and the index just past its close."""
    if i >= len(s) or s[i] != "{":
        return "", i
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError(f"unbalanced brace in {s!r} at {i}")


def _tokenise(spec: str):
    """(kind, payload) tokens. Total: anything unmatched becomes literal text."""
    out, buf, i = [], "", 0

    def flush():
        nonlocal buf
        if buf:
            out.append(("text", buf))
            buf = ""

    def last_atom() -> str:
        """The atom a following _ or ^ attaches to, pulled back out of the text buffer."""
        nonlocal buf
        if not buf:
            return ""
        m = re.search(r"(\\?[A-Za-zͰ-Ͽ]+|\S)$", buf)
        if not m:
            return ""
        atom = m.group(0)
        buf = buf[:m.start()]
        return atom

    while i < len(spec):
        c = spec[i]
        if c == "\\":
            m = _CMD.match(spec, i)
            if not m:
                buf += c
                i += 1
                continue
            cmd = m.group(1)
            i = m.end()
            if cmd == ",":
                buf += " "
                continue
            if cmd in _SYMBOL:
                buf += _SYMBOL[cmd]
                continue
            if cmd == "frac":
                a, i = _brace(spec, i)
                b, i = _brace(spec, i)
                flush(); out.append(("frac", (a, b)))
            elif cmd in ("sqrt", "hat", "bar"):
                a, i = _brace(spec, i)
                flush(); out.append((cmd, a))
            elif cmd == "text":
                a, i = _brace(spec, i)
                flush(); out.append(("upright", a))
            else:
                char = {"sum": "∑", "int": "∫", "prod": "∏"}[cmd]
                lo = hi = ""
                while i < len(spec) and spec[i] in "_^":
                    mark, i = spec[i], i + 1
                    grp, i = _brace(spec, i)
                    if mark == "_":
                        lo = grp
                    else:
                        hi = grp
                body, i = _brace(spec, i)
                flush(); out.append(("nary", (char, lo, hi, body)))
            continue
        if c in "_^":
            base = last_atom()
            flush()
            grp, j = _brace(spec, i + 1)
            marks = {c: grp}
            i = j
            if i < len(spec) and spec[i] in "_^" and spec[i] != c:
                grp2, i = _brace(spec, i + 1)
                marks[spec[j]] = grp2
            if len(marks) == 2:
                out.append(("subsup", (base, marks["_"], marks["^"])))
            else:
                out.append(("sub" if c == "_" else "sup", (base, grp)))
            continue
        # A hyphen inside an equation is a minus sign, and Word sets the two at different
        # widths, so the ASCII character would render as a hyphenation dash.
        buf += "−" if c == "-" else c
        i += 1
    flush()
    return out


def display_equation(spec: str):
    """An `m:oMathPara` holding `spec`, ready to append to a `w:p`."""
    para = etree.Element(M + "oMathPara")
    pr = _el("oMathParaPr", para)
    _el("jc", pr).set(M + "val", "center")
    _group(spec, _el("oMath", para))
    return para


def plain_text(spec: str) -> str:
    """What the equation reads as, for the checks and for `docx_show`."""
    node = display_equation(spec)
    # One space between runs: a run boundary is a token boundary, and joining without it
    # merged an integral's limits into the constant "01".
    return " ".join(t.text or "" for t in node.iter(M + "t"))
