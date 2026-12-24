"""Cyber rate filings: rate an account, review a draft filing, indicate a change.

The rating plan follows the usual shape of a filed commercial cyber plan:

    premium = base premium(revenue)
              x industry factor
              x increased-limit factor (ILF)
              x retention factor
              x optional coverage factors
              x (1 + schedule rating modification, capped)
    then the minimum premium, then rounding.

The base premium is piecewise linear in revenue: each band has a premium at
its lower bound and a rate per million of revenue above it. Factors for
limits and retentions between filed values are interpolated linearly, and
the worksheet says so.

A filing is reviewed the way a state reviewer or peer actuary would start:
are the required sections there, do the factors move the right way, and do
the filed rating examples come out of the filed plan.
"""

import math

FILING_SECTIONS = [
    ("general_information", "transmittal: company, line and sub-line, filing "
                            "type, states, effective dates, overall effect"),
    ("explanatory_memorandum", "what is filed or changed, and why"),
    ("rate_manual", "rules, eligibility and the rating algorithm with every "
                    "base rate and factor"),
    ("actuarial_memorandum", "data, development, trend, credibility, "
                             "expenses, profit, indicated and selected "
                             "change, support for each factor"),
    ("rating_examples", "worked premiums a reviewer can reproduce"),
    ("dislocation", "distribution of premium changes across policyholders"),
]
FULL_CREDIBILITY_CLAIMS = 1082   # (1.645 / 0.05)^2: 90% probability, +/-5%


def _factor(table, key, what):
    """Exact or linearly interpolated factor from a {value: factor} table."""
    pts = sorted((float(k), float(v)) for k, v in (table or {}).items())
    if not pts:
        raise ValueError("no {} factors in the plan".format(what))
    x = float(key)
    for k, v in pts:
        if k == x:
            return v, "filed"
    if x < pts[0][0] or x > pts[-1][0]:
        raise ValueError("{} {:,.0f} is outside the filed range {:,.0f}-{:,.0f}"
                         .format(what, x, pts[0][0], pts[-1][0]))
    for (k0, v0), (k1, v1) in zip(pts, pts[1:]):
        if k0 < x < k1:
            return v0 + (v1 - v0) * (x - k0) / (k1 - k0), "interpolated"
    raise ValueError("cannot place {} {}".format(what, key))


def base_premium(plan, revenue):
    revenue = float(revenue)
    for band in plan["base_premium_bands"]:
        lo = float(band.get("revenue_from", 0))
        hi = band.get("revenue_to")
        if revenue >= lo and (hi is None or revenue < float(hi)):
            return (float(band["base_premium"]) + float(band.get(
                "rate_per_million", 0)) * (revenue - lo) / 1e6, band)
    raise ValueError("revenue {:,.0f} is outside the filed bands".format(revenue))


def rate_account(plan, account):
    """Premium for one account, with the rating worksheet."""
    try:
        steps = []
        prem, band = base_premium(plan, account["revenue"])
        steps.append({"step": "base premium", "factor": None,
                      "detail": "{:,.0f} + {:,.2f} per million above {:,.0f}"
                      .format(float(band["base_premium"]),
                              float(band.get("rate_per_million", 0)),
                              float(band.get("revenue_from", 0))),
                      "premium": round(prem, 2)})

        def apply(name, f, detail):
            nonlocal prem
            prem *= f
            steps.append({"step": name, "factor": round(f, 4), "detail": detail,
                          "premium": round(prem, 2)})

        ind = account.get("industry")
        f = float((plan.get("industry_factors") or {}).get(ind, float("nan")))
        if math.isnan(f):
            raise ValueError("industry {!r} has no filed factor".format(ind))
        apply("industry", f, ind)
        f, how = _factor(plan["limit_factors"], account["limit"], "limit")
        apply("increased limit factor", f, "{:,.0f} ({})".format(
            float(account["limit"]), how))
        f, how = _factor(plan["retention_factors"], account["retention"],
                         "retention")
        apply("retention factor", f, "{:,.0f} ({})".format(
            float(account["retention"]), how))
        for cov in account.get("optional_coverages") or []:
            f = (plan.get("optional_coverage_factors") or {}).get(cov)
            if f is None:
                raise ValueError("optional coverage {!r} is not filed".format(cov))
            apply("optional coverage", float(f), cov)

        sched = plan.get("schedule_rating") or {}
        items, raw = [], 0.0
        for name, val in (account.get("controls") or {}).items():
            fac = (sched.get("factors") or {}).get(name)
            if fac is None:
                raise ValueError("schedule rating item {!r} is not filed".format(name))
            if val:
                raw += float(fac)
                items.append({"item": name, "modification": float(fac)})
        lo = -float(sched.get("max_credit", 0.25))
        hi = float(sched.get("max_debit", 0.25))
        mod = min(hi, max(lo, raw))
        apply("schedule rating", 1 + mod, "items total {:+.0%}, applied {:+.0%} "
              "(cap {:+.0%} / {:+.0%})".format(raw, mod, lo, hi))

        floor = float(plan.get("minimum_premium") or 0.0)
        if prem < floor:
            prem = floor
            steps.append({"step": "minimum premium", "factor": None,
                          "detail": "raised to minimum", "premium": floor})
        unit = float(plan.get("rounding") or 1.0)
        final = round(prem / unit) * unit
        return {"premium": round(final, 2), "worksheet": steps,
                "schedule_items": items, "schedule_modification": mod,
                "schedule_capped": mod != raw, "checks": []}
    except (KeyError, ValueError, TypeError) as e:
        return {"error": str(e)}


def review_rate_filing(filing):
    """Findings on a draft filing, most serious first."""
    found = []

    def add(sev, area, text):
        found.append({"severity": sev, "area": area, "finding": text})

    sections = filing.get("sections") or {}
    for key, desc in FILING_SECTIONS:
        if not sections.get(key):
            add("error", "structure", "missing {} ({})".format(key, desc))

    plan = filing.get("rating_plan")
    if not plan:
        add("error", "rating plan", "no rating plan to review")
    else:
        _review_plan(plan, add)
        for i, ex in enumerate(filing.get("rating_examples") or [], 1):
            res = rate_account(plan, ex.get("account") or {})
            if "error" in res:
                add("error", "rating examples",
                    "example {} cannot be rated: {}".format(i, res["error"]))
            elif abs(res["premium"] - float(ex.get("premium", 0))) > 1.0:
                add("error", "rating examples",
                    "example {}: filed premium {:,.0f}, plan gives {:,.0f}"
                    .format(i, float(ex.get("premium", 0)), res["premium"]))
        if not filing.get("rating_examples"):
            add("warning", "rating examples", "no rating examples to test")

    act = filing.get("actuarial") or {}
    if act:
        if not act.get("data_sources"):
            add("error", "actuarial", "data sources not stated")
        for k in ("trend", "loss_development", "credibility"):
            if not act.get(k):
                add("warning", "actuarial", "{} not described".format(
                    k.replace("_", " ")))
        ind, sel = act.get("indicated_change"), act.get("selected_change")
        if ind is not None and sel is not None and float(sel) > float(ind):
            add("warning", "actuarial", "selected change {:+.1%} exceeds the "
                "indicated {:+.1%}: needs justification".format(
                    float(sel), float(ind)))
        exp = act.get("expense_provisions") or {}
        load = sum(float(v) for k, v in exp.items() if k != "fixed_ratio")
        if load >= 1:
            add("error", "actuarial", "variable expenses plus profit are "
                "{:.0%} of premium".format(load))
        z = act.get("credibility_weight")
        if z is not None and not 0 <= float(z) <= 1:
            add("error", "actuarial", "credibility weight must lie in [0, 1]")
    else:
        add("error", "actuarial", "no actuarial support")

    order = {"error": 0, "warning": 1, "info": 2}
    found.sort(key=lambda f: order[f["severity"]])
    counts = dict((s, sum(1 for f in found if f["severity"] == s))
                  for s in order)
    return {"findings": found, "counts": counts,
            "ready_to_file": counts["error"] == 0,
            "required_sections": [k for k, _ in FILING_SECTIONS]}


def _review_plan(plan, add):
    bands = plan.get("base_premium_bands") or []
    if not bands:
        add("error", "base rates", "no base premium bands")
    for b0, b1 in zip(bands, bands[1:]):
        if b0.get("revenue_to") is None:
            continue
        end = float(b0["base_premium"]) + float(b0.get("rate_per_million", 0)) \
            * (float(b0["revenue_to"]) - float(b0.get("revenue_from", 0))) / 1e6
        start = float(b1["base_premium"])
        if start < end - 0.5:
            add("warning", "base rates", "premium falls from {:,.0f} to {:,.0f} "
                "crossing revenue {:,.0f}".format(end, start,
                                                  float(b0["revenue_to"])))
    ref = plan.get("reference") or {}
    for table, name, reference in (
            ("limit_factors", "limit", ref.get("limit")),
            ("retention_factors", "retention", ref.get("retention"))):
        pts = sorted((float(k), float(v)) for k, v in
                     (plan.get(table) or {}).items())
        if not pts:
            add("error", name + " factors", "missing")
            continue
        if reference is not None and \
                dict(pts).get(float(reference)) not in (None, 1.0):
            add("warning", name + " factors", "factor at the reference {} "
                "{:,.0f} is {} rather than 1.0".format(
                    name, float(reference), dict(pts)[float(reference)]))
        for (k0, v0), (k1, v1) in zip(pts, pts[1:]):
            if name == "limit":
                if v1 <= v0:
                    add("error", "limit factors", "ILF does not rise from "
                        "{:,.0f} to {:,.0f}".format(k0, k1))
                elif v1 / k1 > v0 / k0:
                    add("warning", "limit factors", "cost per unit of limit "
                        "rises from {:,.0f} to {:,.0f}".format(k0, k1))
            elif v1 > v0:
                add("error", "retention factors", "a larger retention "
                    "({:,.0f}) costs more than {:,.0f}".format(k1, k0))
        if name == "limit":
            incr = [(v1 - v0) / (k1 - k0) for (k0, v0), (k1, v1)
                    in zip(pts, pts[1:])]
            for i, (a, b) in enumerate(zip(incr, incr[1:])):
                if b > a * 1.0001:
                    add("warning", "limit factors", "marginal ILF per unit "
                        "of limit increases above {:,.0f}".format(pts[i + 1][0]))
    for ind, f in (plan.get("industry_factors") or {}).items():
        if float(f) <= 0:
            add("error", "industry factors", "{} factor is not positive"
                .format(ind))
    sched = plan.get("schedule_rating") or {}
    if sched:
        mc, md = sched.get("max_credit"), sched.get("max_debit")
        if mc is None or md is None:
            add("error", "schedule rating", "no cap on total credits or debits")
        crit = sched.get("criteria") or {}
        for item in (sched.get("factors") or {}):
            if item not in crit:
                add("warning", "schedule rating", "no criteria for {!r}"
                    .format(item))
    if not plan.get("minimum_premium"):
        add("warning", "rules", "no minimum premium")


def indicate_rate_change(premium_at_current_rates, ultimate_loss_and_lae,
                         trend_rate=0.0, trend_years=0.0,
                         variable_expense_ratio=0.25, fixed_expense_ratio=0.05,
                         profit_margin=0.05, claim_count=None,
                         full_credibility_claims=FULL_CREDIBILITY_CLAIMS,
                         complement_change=0.0):
    """Loss ratio method, credibility-weighted against a complement."""
    prem = float(premium_at_current_rates)
    if prem <= 0:
        return {"error": "premium_at_current_rates must be positive"}
    trended = float(ultimate_loss_and_lae) * (1 + float(trend_rate)) ** \
        float(trend_years)
    lr = trended / prem
    permissible = 1 - float(variable_expense_ratio) - float(profit_margin)
    if permissible <= 0:
        return {"error": "variable expense ratio plus profit must be below 100%"}
    indicated = (lr + float(fixed_expense_ratio)) / permissible - 1
    z = 1.0 if claim_count is None else min(1.0, math.sqrt(
        float(claim_count) / float(full_credibility_claims)))
    weighted = z * indicated + (1 - z) * float(complement_change)
    return {
        "projected_loss_and_lae": round(trended, 2),
        "projected_loss_ratio": round(lr, 4),
        "permissible_loss_ratio": round(permissible - float(fixed_expense_ratio),
                                        4),
        "indicated_change": round(indicated, 4),
        "credibility": round(z, 4),
        "complement_change": float(complement_change),
        "credibility_weighted_change": round(weighted, 4),
        "steps": [
            "trended losses = {:,.0f} x (1 + {:.1%})^{:g} = {:,.0f}".format(
                float(ultimate_loss_and_lae), float(trend_rate),
                float(trend_years), trended),
            "projected loss & LAE ratio = {:,.0f} / {:,.0f} = {:.1%}".format(
                trended, prem, lr),
            "indicated change = ({:.1%} + fixed {:.1%}) / (1 - {:.1%} - {:.1%})"
            " - 1 = {:+.1%}".format(lr, float(fixed_expense_ratio),
                                    float(variable_expense_ratio),
                                    float(profit_margin), indicated),
            "credibility Z = min(1, sqrt({} / {:,})) = {:.3f}".format(
                "n/a" if claim_count is None else "{:,.0f}".format(
                    float(claim_count)), full_credibility_claims, z),
            "weighted change = {:.3f} x {:+.1%} + {:.3f} x {:+.1%} = {:+.1%}"
            .format(z, indicated, 1 - z, float(complement_change), weighted)],
        "checks": [] if claim_count is not None else [
            "No claim count given, so full credibility was assumed."],
    }
