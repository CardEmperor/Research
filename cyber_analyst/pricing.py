"""From expected loss to an indicative technical premium.

    premium = (expected loss x (1 + claims expense ratio)
               + risk load + fixed expense)
              / (1 - variable expense ratio - profit margin)

Two risk loads are always computed so the choice is visible:

- standard deviation: factor x standard deviation of annual loss;
- capital: cost of capital x (TVaR - expected loss), the tail capital held
  against the risk on its own.

The capital load on a single risk ignores diversification, so it overstates
what a portfolio needs; the standard deviation load is the default. Every
default expense and margin is listed as an assumption: they are illustrative
and stand in for the insurer's own expense and profit targets.
"""

DEFAULTS = {
    "claims_expense_ratio": (0.10, "claims handling expense as a share of "
                                   "loss"),
    "variable_expense_ratio": (0.25, "commission, premium tax and other "
                                     "costs that scale with premium"),
    "fixed_expense": (0.0, "per-policy fixed expense"),
    "profit_margin": (0.05, "profit and contingency as a share of premium"),
    "risk_load_factor": (0.15, "multiple of the standard deviation"),
    "cost_of_capital": (0.10, "annual cost of holding capital"),
}


def indicative_price(expected_loss, std_dev=None, tvar=None, limit=None,
                     risk_load_method="std", minimum_premium=None, **kw):
    """Technical premium, its build-up and the checks on it."""
    assumptions, p = [], {}
    for key, (val, note) in DEFAULTS.items():
        if kw.get(key) is None:
            assumptions.append({"name": key, "value": val,
                                "note": "default (illustrative): " + note})
            p[key] = val
        else:
            p[key] = float(kw[key])
    el = float(expected_loss)
    if el < 0:
        return {"error": "expected_loss must be non-negative"}
    denom = 1 - p["variable_expense_ratio"] - p["profit_margin"]
    if denom <= 0:
        return {"error": "variable expense ratio plus profit margin must be "
                         "below 100%"}

    loads = {"none": 0.0}
    if std_dev is not None:
        loads["std"] = p["risk_load_factor"] * float(std_dev)
    if tvar is not None:
        loads["capital"] = p["cost_of_capital"] * max(0.0, float(tvar) - el)
    method = risk_load_method if risk_load_method in loads else "none"
    loss_lae = el * (1 + p["claims_expense_ratio"])

    def premium(load):
        return (loss_lae + load + p["fixed_expense"]) / denom

    prem = premium(loads[method])
    floored = False
    if minimum_premium is not None and prem < float(minimum_premium):
        prem, floored = float(minimum_premium), True
    out = {
        "technical_premium": round(prem, 2),
        "risk_load_method": method,
        "build_up": {
            "expected_loss": round(el, 2),
            "claims_expense": round(el * p["claims_expense_ratio"], 2),
            "risk_load": round(loads[method], 2),
            "fixed_expense": round(p["fixed_expense"], 2),
            "variable_expense": round(prem * p["variable_expense_ratio"], 2),
            "profit": round(prem * p["profit_margin"], 2),
        },
        "premium_by_risk_load": dict((k, round(premium(v), 2))
                                     for k, v in loads.items()),
        "expected_loss_ratio": round(el / prem, 4) if prem else None,
        "minimum_premium_applied": floored,
        "assumptions": assumptions,
        "checks": [],
    }
    if limit:
        out["rate_on_line"] = round(prem / float(limit), 6)
    if method == "none":
        out["checks"].append("No risk load: on a heavy-tailed line the price "
                             "covers only the average year.")
    if prem <= el:
        out["checks"].append("FAIL: premium does not exceed expected loss")
    lr = out["expected_loss_ratio"]
    if lr is not None and not 0.15 <= lr <= 0.85:
        out["checks"].append("Expected loss ratio {:.0%} is outside 15-85%: "
                             "check the loads and the loss estimate."
                             .format(lr))
    if "capital" in loads and method != "capital":
        out["checks"].append("The capital load is shown for comparison; on a "
                             "single risk it ignores diversification.")
    return out
