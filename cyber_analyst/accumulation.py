"""Accumulation risk from technology that many insureds share.

A portfolio lists each insured's limit, retention, BI terms and the providers
it depends on, by category (cloud, email, endpoint security, managed service
provider, file transfer ...), with the share of revenue that stops when that
provider fails.

Three views:

- concentration_report: who depends on each provider, with how much limit
  and how much BI exposure per hour.
- run_scenario: one deterministic event against the portfolio, insured by
  insured, applying waiting periods, dependent-BI and system-failure cover.
- simulate_portfolio: a common-shock simulation - a systemic event at a
  provider hits many of its dependants in the same year - next to a baseline
  where each insured is hit independently with the same probability. The
  expected losses match; the tails do not, and the gap is the accumulation.

Event probabilities and severities in the examples are illustrative
assumptions for teaching, not estimates for any real provider.
"""

import math
from collections import defaultdict

import numpy as np

RETURN_PERIODS = (10, 50, 100, 200, 250)


def _hourly(ins):
    return float(ins["revenue"]) / float(ins.get("operating_hours_per_year",
                                                 8760))


def _dependants(portfolio, vendor):
    for ins in portfolio["insureds"]:
        for cat, dep in (ins.get("dependencies") or {}).items():
            if dep and dep.get("vendor") == vendor:
                yield ins, cat, dep
                break


def concentration_report(portfolio, threshold=0.25):
    """Exposure by provider within each technology category."""
    ins_list = portfolio.get("insureds") or []
    if not ins_list:
        return {"error": "portfolio has no insureds"}
    total_limit = sum(float(i["limit"]) for i in ins_list)
    cats = defaultdict(lambda: defaultdict(lambda: {"insureds": 0, "limit": 0.0,
                                                    "bi_per_hour": 0.0}))
    for ins in ins_list:
        for cat, dep in (ins.get("dependencies") or {}).items():
            if not dep or not dep.get("vendor"):
                continue
            row = cats[cat][dep["vendor"]]
            row["insureds"] += 1
            row["limit"] += float(ins["limit"])
            row["bi_per_hour"] += _hourly(ins) * float(dep.get(
                "revenue_dependency", 0.5)) * float(ins.get(
                    "contribution_margin", 0.4))
    out, flags = [], []
    for cat, vendors in sorted(cats.items()):
        rows = []
        for v, r in vendors.items():
            share = r["limit"] / total_limit
            rows.append({"vendor": v, "insureds": r["insureds"],
                         "share_of_insureds": round(r["insureds"] / len(ins_list), 4),
                         "limit": round(r["limit"], 2),
                         "share_of_limit": round(share, 4),
                         "bi_exposure_per_hour": round(r["bi_per_hour"], 2)})
            if share >= threshold:
                flags.append("{} / {}: {:.0%} of portfolio limit".format(
                    cat, v, share))
        rows.sort(key=lambda r: -r["limit"])
        hhi = sum((r["limit"] / sum(x["limit"] for x in rows)) ** 2
                  for r in rows)
        out.append({"category": cat, "vendors": rows,
                    "hhi_by_limit": round(hhi, 4),
                    "insureds_mapped": sum(r["insureds"] for r in rows)})
    return {"insureds": len(ins_list), "total_limit": round(total_limit, 2),
            "categories": out, "concentrations_over_threshold": flags,
            "threshold": threshold,
            "note": "HHI is 1 when one provider holds all the limit in a "
                    "category; above 0.25 is usually read as concentrated."}


def _insured_loss(ins, gross, coverage, malicious):
    """Policy response to one insured's gross loss from a systemic event."""
    if coverage == "dependent_bi" and not ins.get("dbi_covered"):
        return 0.0, "no dependent BI cover"
    if not malicious and not ins.get("system_failure_covered"):
        return 0.0, "no system failure cover"
    cap = float(ins["limit"])
    if coverage == "dependent_bi" and ins.get("dbi_sublimit"):
        cap = min(cap, float(ins["dbi_sublimit"]))
    return min(cap, max(0.0, gross - float(ins.get("retention", 0)))), "covered"


def run_scenario(portfolio, scenario):
    """One event against every dependant of the provider it hits."""
    vendor = scenario.get("vendor")
    stype = scenario.get("type", "provider_outage")
    if not vendor:
        return {"error": "scenario.vendor is required"}
    malicious = bool(scenario.get("malicious", stype != "provider_outage"))
    rate = float(scenario.get("compromise_rate", 1.0 if stype ==
                              "provider_outage" else 0.3))
    hours = float(scenario.get("outage_hours", 24 if stype ==
                               "provider_outage" else 72))
    coverage = "dependent_bi" if stype == "provider_outage" else "direct"
    rows = []
    for ins, cat, dep in _dependants(portfolio, vendor):
        wp_key = "dbi_waiting_period_hours" if coverage == "dependent_bi" \
            else "bi_waiting_period_hours"
        wp = float(ins.get(wp_key, ins.get("bi_waiting_period_hours", 8)))
        per_hour = _hourly(ins) * float(dep.get("revenue_dependency", 0.5)) \
            * float(ins.get("contribution_margin", 0.4))
        gross_bi = per_hour * hours
        covered_hours_bi = per_hour * max(0.0, hours - wp)
        extra = float(scenario.get("incident_cost_per_affected", 0.0)) \
            if stype != "provider_outage" else 0.0
        gross = gross_bi + extra
        insured, why = _insured_loss(ins, covered_hours_bi + extra, coverage,
                                     malicious)
        if insured == 0.0 and why == "covered":
            why = ("outage shorter than waiting period"
                   if covered_hours_bi + extra == 0 else "loss within retention")
        rows.append({"id": ins["id"], "category": cat,
                     "gross_loss_if_hit": round(gross, 2),
                     "insured_loss_if_hit": round(insured, 2),
                     "expected_insured_loss": round(insured * rate, 2),
                     "reason": why})
    if not rows:
        return {"error": "no insured depends on {!r}".format(vendor)}
    total_limit = sum(float(i["limit"]) for i in portfolio["insureds"])
    exp_ins = sum(r["expected_insured_loss"] for r in rows)
    all_hit = sum(r["insured_loss_if_hit"] for r in rows)
    reasons = defaultdict(int)
    for r in rows:
        reasons[r["reason"]] += 1
    rows.sort(key=lambda r: -r["insured_loss_if_hit"])
    return {
        "scenario": dict(scenario, type=stype, malicious=malicious,
                         compromise_rate=rate, outage_hours=hours),
        "dependants": len(rows),
        "expected_affected": round(len(rows) * rate, 2),
        "gross_loss_if_all_hit": round(sum(r["gross_loss_if_hit"] for r in rows), 2),
        "insured_loss_if_all_hit": round(all_hit, 2),
        "expected_insured_loss": round(exp_ins, 2),
        "insured_loss_if_all_hit_share_of_portfolio_limit":
            round(all_hit / total_limit, 4),
        "outcome_counts": dict(reasons),
        "largest": rows[:10],
        "checks": [] if rate <= 1 else ["compromise_rate above 1"],
    }


def simulate_portfolio(portfolio, systemic_events, idiosyncratic=None,
                       n_sims=20000, seed=2024):
    """Correlated (common-shock) portfolio losses against an independent baseline."""
    ins_list = portfolio.get("insureds") or []
    n = len(ins_list)
    if not n:
        return {"error": "portfolio has no insureds"}
    if not 1000 <= int(n_sims) <= 500000:
        return {"error": "n_sims must be between 1,000 and 500,000"}
    n_sims = int(n_sims)
    rev = np.array([float(i["revenue"]) for i in ins_list])
    lim = np.array([float(i["limit"]) for i in ins_list])
    ret = np.array([float(i.get("retention", 0)) for i in ins_list])
    idio = dict(idiosyncratic or {})

    events = []
    for ev in systemic_events:
        dep_mask = np.zeros(n, bool)
        depshare = np.zeros(n)
        for k, ins in enumerate(ins_list):
            for dep in (ins.get("dependencies") or {}).values():
                if dep and dep.get("vendor") == ev["vendor"]:
                    dep_mask[k] = True
                    depshare[k] = float(dep.get("revenue_dependency", 0.5))
        cover = np.ones(n, bool)
        sub = lim.copy()
        for k, ins in enumerate(ins_list):
            if ev.get("coverage") == "dependent_bi":
                cover[k] = bool(ins.get("dbi_covered"))
                if ins.get("dbi_sublimit"):
                    sub[k] = min(lim[k], float(ins["dbi_sublimit"]))
            if not ev.get("malicious", True):
                cover[k] = cover[k] and bool(ins.get("system_failure_covered"))
        sev = ev.get("severity") or {}
        events.append({"name": ev.get("name", ev["vendor"]), "mask": dep_mask,
                       "dep": depshare, "cover": cover, "cap": sub,
                       "p": float(ev["annual_probability"]),
                       "q": float(ev.get("hit_probability", 1.0)),
                       "med": float(sev.get("median_share_of_revenue", 0.002)),
                       "sigma": float(sev.get("sigma", 1.0))})

    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_sims, int(2e6 // max(n, 1))))
    corr, indep = [], []
    contrib = np.zeros((n_sims, len(events)))
    done = 0
    while done < n_sims:
        m = min(chunk, n_sims - done)
        base = np.zeros((m, n))
        lam = float(idio.get("frequency_per_insured", 0.0))
        if lam > 0:
            # Independent claims: one draw per claim, placed back in its
            # (simulation, insured) cell. Cells are numbered row by row, so
            # cell % n is the insured.
            cnt = rng.poisson(lam, m * n)
            if cnt.any():
                cell = np.repeat(np.arange(m * n), cnt)
                who = cell % n
                gross = rev[who] * rng.lognormal(math.log(float(idio.get(
                    "median_share_of_revenue", 0.001))), float(idio.get(
                        "sigma", 1.5)), cell.size)
                own = np.minimum(np.maximum(gross - ret[who], 0), lim[who])
                base += np.bincount(cell, weights=own,
                                    minlength=m * n).reshape(m, n)
        c_loss, i_loss = base.copy(), base.copy()
        for j, ev in enumerate(events):
            idx = np.where(ev["mask"])[0]
            if not idx.size:
                continue
            gross = rev[idx] * ev["dep"][idx] * rng.lognormal(
                math.log(ev["med"]), ev["sigma"], (m, idx.size))
            ins_loss = np.where(ev["cover"][idx], np.minimum(
                np.maximum(gross - ret[idx], 0), ev["cap"][idx]), 0.0)
            occurs = rng.random(m) < ev["p"]
            hit = (rng.random((m, idx.size)) < ev["q"]) & occurs[:, None]
            add = ins_loss * hit
            c_loss[:, idx] += add
            contrib[done:done + m, j] = add.sum(axis=1)
            # Same marginal chance per insured, no common event.
            hit_ind = rng.random((m, idx.size)) < ev["p"] * ev["q"]
            i_loss[:, idx] += ins_loss * hit_ind
        corr.append(np.minimum(c_loss, lim).sum(axis=1))
        indep.append(np.minimum(i_loss, lim).sum(axis=1))
        done += m
    corr = np.concatenate(corr)
    indep = np.concatenate(indep)

    def summary(x):
        srt = np.sort(x)
        cut = int(0.99 * len(srt))
        return {"mean": round(float(x.mean()), 2),
                "std_dev": round(float(x.std(ddof=1)), 2),
                **dict(("1_in_{}".format(rp), round(float(np.quantile(
                    x, 1 - 1.0 / rp)), 2)) for rp in RETURN_PERIODS),
                "tvar_99": round(float(srt[cut:].mean()), 2)}

    sc, si = summary(corr), summary(indep)
    thr = np.quantile(corr, 1 - 1 / 200.0)
    tail = corr >= thr
    tail_contrib = []
    for j, ev in enumerate(events):
        tail_contrib.append({
            "event": ev["name"],
            "mean_annual_loss": round(float(contrib[:, j].mean()), 2),
            "average_loss_in_worst_0_5pct_years": round(float(
                contrib[tail, j].mean()), 2) if tail.any() else 0.0})
    tail_contrib.sort(key=lambda r: -r["average_loss_in_worst_0_5pct_years"])
    total_limit = float(lim.sum())
    out = {
        "insureds": n, "total_limit": round(total_limit, 2), "n_sims": n_sims,
        "correlated": sc, "independent_baseline": si,
        "tail_ratio_1_in_200": round(sc["1_in_200"] / si["1_in_200"], 3)
        if si["1_in_200"] else None,
        "1_in_200_share_of_portfolio_limit": round(sc["1_in_200"] /
                                                   total_limit, 4),
        "event_contributions": tail_contrib,
        "checks": [],
    }
    se = max(sc["std_dev"], si["std_dev"]) / math.sqrt(n_sims)
    if abs(sc["mean"] - si["mean"]) > 4 * se * math.sqrt(2):
        out["checks"].append(
            "Correlated and independent means differ by more than simulation "
            "noise ({:,.0f} vs {:,.0f}); per-insured limits capping more often "
            "in correlated years can cause a small gap.".format(
                sc["mean"], si["mean"]))
    else:
        out["checks"].append(
            "PASS: correlated and independent expected losses agree within "
            "simulation error, so the tail difference is accumulation, not a "
            "different average.")
    return out


def example_portfolio(n=60, seed=7):
    """A synthetic portfolio with fictional providers, for teaching and tests."""
    rng = np.random.default_rng(seed)
    industries = ["retail", "healthcare", "manufacturing",
                  "professional_services", "financial_services", "education",
                  "technology"]
    choices = {
        "cloud": [("CloudA:region-1", .40), ("CloudA:region-2", .15),
                  ("CloudB:region-1", .25), ("CloudC", .10), (None, .10)],
        "email": [("EmailSuite-X", .70), ("EmailSuite-Y", .30)],
        "endpoint_security": [("EDR-1", .45), ("EDR-2", .35), (None, .20)],
        "managed_service_provider": [("MSP-1", .20), ("MSP-2", .15),
                                     (None, .65)],
        "file_transfer": [("FileTransfer-Z", .25), (None, .75)],
    }
    dep_share = {"cloud": (0.3, 0.9), "email": (0.05, 0.2),
                 "endpoint_security": (0.5, 1.0),
                 "managed_service_provider": (0.3, 0.8),
                 "file_transfer": (0.05, 0.3)}
    out = []
    for k in range(n):
        revenue = float(round(np.exp(rng.normal(math.log(60e6), 1.0)), -5))
        limit = 1e6 if revenue < 25e6 else 2e6 if revenue < 100e6 else \
            5e6 if revenue < 500e6 else 10e6
        deps = {}
        for cat, opts in choices.items():
            names = [o[0] for o in opts]
            vendor = names[rng.choice(len(opts), p=[o[1] for o in opts])]
            if vendor:
                lo, hi = dep_share[cat]
                deps[cat] = {"vendor": vendor,
                             "revenue_dependency": round(float(
                                 rng.uniform(lo, hi)), 2)}
        out.append({
            "id": "INS-{:03d}".format(k + 1),
            "industry": industries[rng.integers(len(industries))],
            "revenue": revenue, "limit": limit,
            "retention": 25000.0 if limit <= 2e6 else 100000.0,
            "bi_waiting_period_hours": 8, "dbi_waiting_period_hours": 12,
            "dbi_covered": bool(rng.random() < 0.7),
            "dbi_sublimit": limit * 0.5,
            "system_failure_covered": bool(rng.random() < 0.4),
            "contribution_margin": 0.4,
            "dependencies": deps})
    return {"description": "Synthetic portfolio with fictional providers, for "
                           "teaching. Not real exposures.",
            "insureds": out}
