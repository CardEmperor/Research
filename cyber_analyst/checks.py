"""The checks that make the agent safe to rely on.

- Input: personal data in a question is found and masked before anything
  leaves the machine.
- Output: every figure in an answer is traced to a tool output or to the
  user's own words; figures that cannot be traced are listed for review,
  because an untraced figure is one the model worked out or recalled itself.
- Process: the warnings each tool raised (failed reconciliations,
  simulation error, defaults standing in for data) are gathered in one place.
"""

import re

# --- personal data ---------------------------------------------------------

_PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")),
    ("PHONE", re.compile(r"(?<![\w$€£])(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")),
]
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _luhn(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def scan_pii(text):
    """Personal data found in text: [(kind, matched text)]."""
    found = []
    for m in _CARD.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append(("CARD", m.group()))
    for kind, rx in _PII:
        found.extend((kind, m.group()) for m in rx.finditer(text or ""))
    return found


def redact_pii(text):
    """Text with personal data replaced by [KIND], and what was replaced."""
    found = scan_pii(text)
    out = text or ""
    for kind, s in sorted(found, key=lambda f: -len(f[1])):
        out = out.replace(s, "[{}]".format(kind))
    return out, found


# --- figure tracing --------------------------------------------------------

_SUFFIX = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6,
           "bn": 1e9, "billion": 1e9}
_NUM = re.compile(
    r"(?<![\w.])(?P<cur>[$€£])?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<suf>%|percent|bn|billion|mn|million|m|k|thousand))?(?![\w])",
    re.I)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_KEYNUM = re.compile(r"\d+(?:\.\d+)?")


def _figures(text):
    """(shown text, candidate values, tolerance, position) for each figure."""
    clean = _DATE.sub(lambda m: " " * len(m.group()), text or "")
    for m in _NUM.finditer(clean):
        raw = m.group("num").replace(",", "")
        val = float(raw)
        suf = (m.group("suf") or "").lower()
        dec = len(raw.split(".")[1]) if "." in raw else 0
        unit = 10.0 ** -dec
        if not suf and not m.group("cur") and dec == 0 and (
                val < 10 or 1900 <= val <= 2100):
            continue
        if suf in ("%", "percent"):
            cands = [(val, 0.5 * unit), (val / 100, 0.5 * unit / 100)]
        elif suf:
            mult = _SUFFIX[suf]
            cands = [(val * mult, 0.5 * unit * mult)]
        else:
            cands = [(val, 0.5 * unit)]
        yield m.group().strip(), cands, m.start()


def _harvest(obj, out):
    """Every number in a JSON-like object, including numbers inside keys."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(float(x) for x in _KEYNUM.findall(str(k)))
            _harvest(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _harvest(v, out)
    elif isinstance(obj, str):
        for _, cands, _ in _figures(obj):
            out.extend(c[0] for c in cands)


def audit_figures(answer, sources, rel_tol=0.005):
    """Figures in the answer that no source accounts for."""
    known = []
    for s in sources:
        _harvest(s, known)
    known_sorted = sorted(set(known))
    checked = traced = 0
    unverified = []
    for shown, cands, pos in _figures(answer):
        checked += 1
        ok = False
        for val, tol in cands:
            for k in known_sorted:
                if abs(k - val) <= max(tol + 1e-9, rel_tol * max(abs(k), abs(val))):
                    ok = True
                    break
            if ok:
                break
        if ok:
            traced += 1
        else:
            ctx = answer[max(0, pos - 50):pos + len(shown) + 30].replace("\n", " ")
            unverified.append({"figure": shown, "context": ctx.strip()})
    return {"figures_checked": checked, "traced_to_tools_or_user": traced,
            "unverified": unverified,
            "status": "pass" if not unverified else "review"}


# --- gathering what the tools reported ------------------------------------

def collect_tool_checks(tool_log):
    """Warnings and assumptions raised by every tool call in a session."""
    warnings, assumptions = [], []
    for call in tool_log:
        out = call.get("output") or {}
        if not isinstance(out, dict):
            continue
        if "error" in out:
            warnings.append("{}: error - {}".format(call["tool"], out["error"]))
        for c in out.get("checks") or []:
            if not str(c).upper().startswith("PASS"):
                warnings.append("{}: {}".format(call["tool"], c))
        for a in out.get("assumptions") or []:
            assumptions.append(dict(a, tool=call["tool"]))
    return {"warnings": warnings, "assumptions": assumptions,
            "defaults_used": len(assumptions)}


def verification_report(answer, tool_log, user_texts, turn_log=None):
    """The footer the agent appends to every answer.

    Figures are traced against the whole session (tool_log and everything the
    user wrote); warnings and assumptions come from this turn's calls only.
    """
    turn = tool_log if turn_log is None else turn_log
    sources = [c.get("output") for c in tool_log] + \
        [c.get("input") for c in tool_log] + list(user_texts)
    figs = audit_figures(answer, sources)
    proc = collect_tool_checks(turn)
    return {"figures": figs, "tool_warnings": proc["warnings"],
            "assumptions": proc["assumptions"],
            "defaults_used": proc["defaults_used"],
            "tools_called": [c["tool"] for c in turn],
            "human_review_required": True}


def format_report(rep):
    """Plain-text verification footer."""
    lines = ["", "-" * 60, "Verification (computed by the program, not the "
                           "model)"]
    f = rep["figures"]
    lines.append("  Figures: {} checked, {} traced to tool outputs or your "
                 "input.".format(f["figures_checked"],
                                 f["traced_to_tools_or_user"]))
    for u in f["unverified"]:
        lines.append("  ! Not traced: {}  ...{}...".format(u["figure"],
                                                        u["context"]))
    if rep["tools_called"]:
        lines.append("  Tools used: " + ", ".join(rep["tools_called"]))
    else:
        lines.append("  No tools were used; any figure above is the model's "
                     "own and unverified.")
    if rep["defaults_used"]:
        lines.append("  {} default assumption(s) stood in for missing data:"
                     .format(rep["defaults_used"]))
        for a in rep["assumptions"][:12]:
            lines.append("    - {} = {} ({})".format(a["name"], a["value"],
                                                     a["tool"]))
    for w in rep["tool_warnings"]:
        lines.append("  ! " + w)
    lines.append("  Indicative analysis for review by an underwriter or "
                 "actuary; not a quote or coverage determination.")
    return "\n".join(lines)
