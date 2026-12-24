"""Frequency-severity loss model for a single cyber risk or a homogeneous book.

Frequency is Poisson, or negative binomial when the claim rate itself is
uncertain. Severity is lognormal (fitted from a median and a high percentile,
or a mean and coefficient of variation) or single-parameter Pareto for a
heavier tail. The policy layer is applied per claim - retention, then
occurrence limit, then the insurer's share - and the year's total is capped
by the aggregate limit.

The simulated expected loss is checked against the closed-form value,
E[N] x (LEV(retention + limit) - LEV(retention)) x share, whenever no
aggregate limit applies, and the simulation's standard error is reported, so
the result can be trusted to the precision it actually has.
"""

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
RETURN_PERIODS = (5, 10, 20, 50, 100, 200, 250)
PERCENTILES = (50, 75, 90, 95, 99, 99.5)


def fit_lognormal(median=None, mean=None, cv=None, p90=None, p95=None,
                  p99=None):
    """Lognormal parameters from two facts about the severity distribution.

    Accepted pairs: median with p90, p95 or p99; median with mean; mean with
    cv (coefficient of variation).
    """
    if median is not None and median <= 0 or mean is not None and mean <= 0:
        return {"error": "median and mean must be positive"}
    quant = [(q, v) for q, v in ((0.90, p90), (0.95, p95), (0.99, p99))
             if v is not None]
    if median is not None and quant:
        q, v = quant[-1]
        if v <= median:
            return {"error": "the percentile must exceed the median"}
        mu = math.log(median)
        sigma = (math.log(v) - mu) / _N.inv_cdf(q)
        basis = "median and p{:g}".format(q * 100)
    elif median is not None and mean is not None:
        if mean <= median:
            return {"error": "a lognormal's mean must exceed its median"}
        mu = math.log(median)
        sigma = math.sqrt(2 * (math.log(mean) - mu))
        basis = "median and mean"
    elif mean is not None and cv is not None:
        sigma = math.sqrt(math.log(1 + cv * cv))
        mu = math.log(mean) - sigma * sigma / 2
        basis = "mean and coefficient of variation"
    else:
        return {"error": "give median with p90/p95/p99, median with mean, or "
                         "mean with cv"}
    implied = {"median": math.exp(mu),
               "mean": math.exp(mu + sigma * sigma / 2)}
    for q in (0.90, 0.95, 0.99, 0.995):
        implied["p{:g}".format(q * 100)] = math.exp(mu + sigma * _N.inv_cdf(q))
    return {"dist": "lognormal", "mu": mu, "sigma": sigma, "fitted_from": basis,
            "implied": dict((k, round(v, 2)) for k, v in implied.items())}


def _severity(spec):
    """(sampler(rng, n), lev(u), mean) for a severity spec."""
    spec = dict(spec or {})
    dist = (spec.get("dist") or "lognormal").lower()
    if dist == "lognormal":
        if "mu" not in spec or "sigma" not in spec:
            fit = fit_lognormal(**dict((k, spec[k]) for k in (
                "median", "mean", "cv", "p90", "p95", "p99") if k in spec))
            if "error" in fit:
                raise ValueError(fit["error"])
            spec.update(mu=fit["mu"], sigma=fit["sigma"])
        mu, s = float(spec["mu"]), float(spec["sigma"])
        if s <= 0:
            raise ValueError("lognormal sigma must be positive")

        def lev(u):
            if u <= 0:
                return 0.0
            if math.isinf(u):
                return math.exp(mu + s * s / 2)
            lu = math.log(u)
            return (math.exp(mu + s * s / 2) * _N.cdf((lu - mu - s * s) / s)
                    + u * (1 - _N.cdf((lu - mu) / s)))
        return (lambda rng, n: rng.lognormal(mu, s, n), lev,
                math.exp(mu + s * s / 2), {"dist": "lognormal", "mu": mu,
                                           "sigma": s})
    if dist == "pareto":
        xm, a = float(spec["scale"]), float(spec["alpha"])
        if xm <= 0 or a <= 0:
            raise ValueError("pareto scale and alpha must be positive")

        def lev(u):
            if u <= xm:
                return max(u, 0.0)
            if math.isinf(u):
                return a * xm / (a - 1) if a > 1 else math.inf
            if a == 1:
                return xm + xm * math.log(u / xm)
            return xm + xm ** a * (u ** (1 - a) - xm ** (1 - a)) / (1 - a)
        mean = a * xm / (a - 1) if a > 1 else math.inf
        return (lambda rng, n: xm * (1 - rng.random(n)) ** (-1 / a), lev,
                mean, {"dist": "pareto", "scale": xm, "alpha": a})
    raise ValueError("severity dist must be lognormal or pareto")


def run_loss_model(frequency, severity, terms=None, n_sims=50000, seed=12345):
    """Simulate annual insured losses and summarise them."""
    terms = dict(terms or {})
    freq = dict(frequency or {})
    lam = float(freq.get("mean", 0.0))
    fdist = (freq.get("dist") or "poisson").lower()
    if lam < 0:
        return {"error": "frequency mean must be non-negative"}
    n_sims = int(n_sims)
    if not 1000 <= n_sims <= 2000000:
        return {"error": "n_sims must be between 1,000 and 2,000,000"}
    try:
        sample, lev, sev_mean, sev_params = _severity(severity)
    except (ValueError, KeyError, TypeError) as e:
        return {"error": "severity: {}".format(e)}

    d = float(terms.get("retention") or 0.0)
    occ = terms.get("occurrence_limit")
    occ = math.inf if occ in (None, 0) else float(occ)
    agg = terms.get("aggregate_limit")
    agg = math.inf if agg in (None, 0) else float(agg)
    share = float(terms.get("share", 1.0))

    rng = np.random.default_rng(seed)
    if fdist == "poisson":
        counts = rng.poisson(lam, n_sims)
        var_n = lam
    elif fdist in ("negbin", "negative_binomial"):
        k = float(freq.get("dispersion") or 0.0)
        if k <= 0:
            return {"error": "negative binomial needs dispersion > 0 "
                             "(variance = mean + mean^2 / dispersion)"}
        counts = rng.poisson(rng.gamma(k, lam / k, n_sims))
        var_n = lam + lam * lam / k
    else:
        return {"error": "frequency dist must be poisson or negbin"}

    total = int(counts.sum())
    sev = sample(rng, total) if total else np.zeros(0)
    idx = np.repeat(np.arange(n_sims), counts)
    gross = np.bincount(idx, weights=sev, minlength=n_sims)
    per_claim = np.minimum(np.maximum(sev - d, 0.0), occ) * share
    annual = np.minimum(np.bincount(idx, weights=per_claim, minlength=n_sims),
                        agg)
    max_occ = np.zeros(n_sims)
    if total:
        np.maximum.at(max_occ, idx, per_claim)

    mean = float(annual.mean())
    std = float(annual.std(ddof=1))
    se = std / math.sqrt(n_sims)
    srt = np.sort(annual)

    def tvar(q):
        cut = int(math.floor(q * n_sims))
        tail = srt[cut:]
        return float(tail.mean()) if tail.size else float(srt[-1])

    out = {
        "inputs": {"frequency": {"dist": fdist, "mean": lam,
                                 **({"dispersion": freq.get("dispersion")}
                                    if fdist != "poisson" else {})},
                   "severity": sev_params,
                   "terms": {"retention": d,
                             "occurrence_limit": None if math.isinf(occ) else occ,
                             "aggregate_limit": None if math.isinf(agg) else agg,
                             "share": share},
                   "n_sims": n_sims, "seed": seed},
        "expected_ground_up_loss": round(float(gross.mean()), 2),
        "expected_insured_loss": round(mean, 2),
        "std_dev": round(std, 2),
        "simulation_standard_error": round(se, 2),
        "probability_of_a_claim": round(float((counts > 0).mean()), 4),
        "probability_of_an_insured_payment": round(float((annual > 0).mean()), 4),
        "percentiles": dict(("p{:g}".format(p), round(float(np.percentile(
            annual, p)), 2)) for p in PERCENTILES),
        "tvar": {"tvar_95": round(tvar(0.95), 2), "tvar_99": round(tvar(0.99), 2),
                 "tvar_99_5": round(tvar(0.995), 2)},
        "aggregate_exceedance": dict(("1_in_{}".format(rp), round(float(
            np.quantile(annual, 1 - 1.0 / rp)), 2)) for rp in RETURN_PERIODS),
        "occurrence_exceedance": dict(("1_in_{}".format(rp), round(float(
            np.quantile(max_occ, 1 - 1.0 / rp)), 2)) for rp in RETURN_PERIODS),
        "claim_count_variance": round(var_n, 6),
        "checks": [],
    }
    layer = lev(d + occ) - lev(d)
    if math.isinf(agg):
        analytic = lam * layer * share
        out["analytic_expected_insured_loss"] = round(analytic, 2)
        gap = abs(mean - analytic)
        status = "pass" if gap <= max(3 * se, 1e-9 * analytic) else "fail"
        out["checks"].append(
            "{}: simulated {:,.0f} vs closed-form {:,.0f} (difference {:,.0f}, "
            "3 standard errors = {:,.0f})".format(
                status.upper(), mean, analytic, gap, 3 * se))
    else:
        out["analytic_expected_insured_loss"] = None
        cap = lam * layer * share
        out["expected_insured_loss_without_aggregate_limit"] = round(cap, 2)
        status = "pass" if mean <= cap + 3 * se else "fail"
        out["checks"].append(
            "{}: the aggregate limit rules out an exact closed-form check. "
            "Without it the expected loss would be {:,.0f}; the simulated "
            "{:,.0f} should not exceed that by more than simulation error "
            "(3 standard errors = {:,.0f}).".format(status.upper(), cap, mean,
                                                     3 * se))
    if mean > 0 and se / mean > 0.02:
        out["checks"].append(
            "Simulation error is {:.1%} of the mean: rerun with more "
            "simulations before quoting it closely.".format(se / mean))
    if not math.isinf(sev_mean) and sev_mean > 0:
        out["mean_severity_ground_up"] = round(sev_mean, 2)
    else:
        out["checks"].append("Severity has an infinite mean (Pareto alpha <= "
                             "1): only a limited layer is meaningful.")
    return out
