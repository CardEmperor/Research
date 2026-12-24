"""Bottom-up financial impact of a single cyber event.

Each cost component carries its formula, the inputs it used and the policy
section that would respond to it, so apply_policy_terms can split the total
into what an insurer pays and what the insured keeps.

Every value the caller does not supply falls back to a default, and every
default used is listed in the result's `assumptions`. The defaults are
illustrative placeholders chosen to give a first-cut order of magnitude; they
are not market statistics and should be replaced with the insured's own
figures or vendor quotes before the result is relied on.
"""

EVENT_TYPES = ("ransomware", "data_breach", "funds_transfer_fraud",
               "cloud_outage", "custom")

# (default value, what it stands in for). Callable defaults depend on the
# event; they are resolved in _default().
DEFAULTS = {
    "operating_hours_per_year": (8760, "hours of trading per year; 8760 = "
                                       "around the clock"),
    "contribution_margin": (0.40, "share of lost revenue that is lost profit "
                                  "plus continuing costs"),
    "recovered_revenue_share": (0.0, "share of lost revenue recovered later"),
    "extra_expense_share_of_bi": (0.10, "extra expense as a share of the "
                                        "income loss"),
    "notification_cost_per_record": (2.0, "notification and call centre cost "
                                          "per affected person"),
    "credit_monitoring_cost_per_enrollee": (10.0, "monitoring cost per person "
                                                  "who enrols"),
    "credit_monitoring_take_up": (0.10, "share of notified people who enrol"),
    "crisis_communications": (25000.0, "PR and crisis communications"),
}

MALICIOUS = {"ransomware": True, "data_breach": True,
             "funds_transfer_fraud": True, "cloud_outage": False,
             "custom": True}


def _default(name, event_type, revenue, records):
    """Event-dependent defaults: (value, note)."""
    if name == "outage_hours":
        return ({"ransomware": 96.0, "cloud_outage": 12.0}.get(event_type, 0.0),
                "hours the business is disrupted")
    if name == "revenue_dependency":
        return ({"cloud_outage": 0.5}.get(event_type, 1.0),
                "share of revenue that stops while systems are down")
    if name == "forensics_and_response":
        if event_type in ("ransomware", "data_breach", "custom"):
            return (min(2000000.0, 75000.0 + 0.0005 * revenue),
                    "forensics and incident response: 75k + 0.05% of revenue, "
                    "capped at 2m")
        if event_type == "funds_transfer_fraud":
            return (25000.0, "investigation of the fraudulent transfer")
        return (0.0, "no forensic investigation for a provider outage")
    if name == "breach_counsel":
        if event_type in ("ransomware", "data_breach", "custom"):
            return (50000.0 + 0.5 * records,
                    "breach counsel: 50k + 0.50 per affected person")
        return (0.0, "no breach counsel")
    if name == "data_restoration":
        if event_type == "ransomware":
            return (100000.0 + 0.0002 * revenue,
                    "rebuilding and restoring systems and data: 100k + 0.02% "
                    "of revenue")
        return (0.0, "no restoration")
    raise KeyError(name)


def _num(event, key, fallback, assumptions, note):
    val = event.get(key)
    if val is None:
        assumptions.append({"name": key, "value": fallback,
                            "note": "default (illustrative): " + note})
        return float(fallback)
    return float(val)


def estimate_event_impact(event, sensitivity=True):
    """Cost components, totals and the assumptions behind them."""
    event = dict(event or {})
    etype = (event.get("event_type") or "custom").lower()
    if etype not in EVENT_TYPES:
        return {"error": "event_type must be one of " + ", ".join(EVENT_TYPES)}
    revenue = float(event.get("annual_revenue") or 0.0)
    if revenue <= 0 and etype in ("ransomware", "cloud_outage"):
        return {"error": "annual_revenue is needed to size business "
                         "interruption for a {} event".format(etype)}
    records = float(event.get("records_compromised") or 0.0)
    malicious = event.get("malicious")
    malicious = MALICIOUS[etype] if malicious is None else bool(malicious)
    source = event.get("outage_source") or (
        "provider" if etype == "cloud_outage" else "own_systems")

    assumptions, comps = [], []

    def add(component, section, category, amount, formula, **extra):
        if amount:
            row = {"component": component, "section": section,
                   "category": category, "amount": round(float(amount), 2),
                   "formula": formula}
            row.update(extra)
            comps.append(row)

    def ev(key):
        if key in DEFAULTS:
            v, note = DEFAULTS[key]
        else:
            v, note = _default(key, etype, revenue, records)
        return _num(event, key, v, assumptions, note)

    # Business interruption: lost income per hour of disruption.
    hours = ev("outage_hours") if etype in ("ransomware", "cloud_outage") \
        or event.get("outage_hours") else 0.0
    if hours > 0 and revenue > 0:
        op_hours = ev("operating_hours_per_year")
        dep = ev("revenue_dependency")
        margin = ev("contribution_margin")
        recovered = ev("recovered_revenue_share")
        hourly = revenue / op_hours * dep * margin * (1 - recovered)
        section = ("dependent_business_interruption" if source == "provider"
                   else "business_interruption")
        add("business_interruption", section, "first_party", hourly * hours,
            "revenue {:,.0f} / {:,.0f} h x dependency {:.2f} x margin {:.2f} x "
            "(1 - recovered {:.2f}) x {:,.1f} h".format(
                revenue, op_hours, dep, margin, recovered, hours),
            hourly_loss=round(hourly, 2), hours=hours,
            trigger="security_failure" if malicious else "system_failure")
        extra = ev("extra_expense_share_of_bi") * hourly * hours
        add("extra_expense", section, "first_party", extra,
            "extra expense share x income loss",
            trigger="security_failure" if malicious else "system_failure")

    if malicious:
        add("forensics_and_response", "incident_response", "first_party",
            ev("forensics_and_response"), "see assumptions")
        add("breach_counsel", "incident_response", "first_party",
            ev("breach_counsel"), "see assumptions")
    if records > 0:
        add("crisis_communications", "incident_response", "first_party",
            ev("crisis_communications"), "flat cost")
        if event.get("notification_required", True):
            per = ev("notification_cost_per_record")
            add("notification", "notification_costs", "first_party",
                per * records, "{:,.0f} people x {:.2f}".format(records, per))
        if event.get("credit_monitoring_offered", True):
            cost = ev("credit_monitoring_cost_per_enrollee")
            take = ev("credit_monitoring_take_up")
            add("credit_monitoring", "notification_costs", "first_party",
                cost * take * records,
                "{:,.0f} people x take-up {:.2f} x {:.2f}".format(
                    records, take, cost))
    if etype == "ransomware":
        add("data_restoration", "data_restoration", "first_party",
            ev("data_restoration"), "see assumptions")
        demand = float(event.get("ransom_demand") or 0.0)
        if demand and event.get("pay_ransom"):
            add("ransom_payment", "cyber_extortion", "first_party", demand,
                "ransom paid")

    # Amounts that only the caller can know: no default is invented.
    for key, comp, section, category in (
            ("funds_transfer_loss", "funds_transfer_loss",
             "funds_transfer_fraud", "first_party"),
            ("regulatory_defense", "regulatory_defense", "regulatory",
             "third_party"),
            ("regulatory_fines", "regulatory_fines", "regulatory",
             "third_party"),
            ("pci_assessments", "pci_assessments", "pci", "third_party"),
            ("third_party_claims", "third_party_claims", "privacy_liability",
             "third_party")):
        add(comp, section, category, float(event.get(key) or 0.0),
            "supplied")
    churn = float(event.get("customer_churn_share") or 0.0)
    if churn and revenue:
        margin = float(event.get("contribution_margin") or
                       DEFAULTS["contribution_margin"][0])
        add("lost_future_customers", None, "indirect",
            churn * revenue * margin,
            "churn {:.3f} x revenue x margin {:.2f}".format(churn, margin))

    totals = {"first_party": 0.0, "third_party": 0.0, "indirect": 0.0}
    for c in comps:
        totals[c["category"]] += c["amount"]
    totals = dict((k, round(v, 2)) for k, v in totals.items())
    totals["total"] = round(sum(totals.values()), 2)

    notes = []
    if etype in ("data_breach", "ransomware") and not event.get(
            "regulatory_fines"):
        notes.append("No regulatory fine included: supply regulatory_fines if "
                     "one is expected. Statutory maxima such as GDPR's are "
                     "caps, not estimates.")
    if event.get("gdpr_applies") and revenue:
        notes.append("GDPR maximum fine for this revenue: {:,.0f} (higher of "
                     "4% of worldwide turnover or EUR 20m; a cap, not an "
                     "estimate).".format(max(0.04 * revenue, 20000000.0)))
    if etype == "ransomware" and event.get("ransom_demand") and \
            not event.get("pay_ransom"):
        notes.append("Ransom not paid, so not included. Payment can be "
                     "prohibited where the recipient is sanctioned.")

    out = {"event_type": etype, "malicious": malicious,
           "outage_source": source if hours else None,
           "components": sorted(comps, key=lambda c: -c["amount"]),
           "totals": totals, "assumptions": assumptions,
           "defaults_used": len(assumptions), "notes": notes,
           "checks": []}
    if len(assumptions) >= 5:
        out["checks"].append("{} defaults stand in for insured-specific data: "
                             "treat the total as an order of magnitude."
                             .format(len(assumptions)))
    if sensitivity and totals["total"] > 0:
        out["sensitivity"] = _sensitivity(event, totals["total"])
    return out


def _sensitivity(event, base_total):
    """Total when each main driver is halved and doubled, largest swing first."""
    drivers = ["outage_hours", "records_compromised", "contribution_margin",
               "revenue_dependency", "forensics_and_response"]
    probe = estimate_event_impact(event, sensitivity=False)
    used = dict((a["name"], a["value"]) for a in probe["assumptions"])
    rows = []
    for d in drivers:
        base = event.get(d, used.get(d))
        if not base:
            continue
        lo = dict(event, **{d: float(base) * 0.5})
        hi = dict(event, **{d: float(base) * 2.0})
        if d in ("contribution_margin", "revenue_dependency"):
            hi[d] = min(1.0, float(base) * 2.0)
        t_lo = estimate_event_impact(lo, sensitivity=False)["totals"]["total"]
        t_hi = estimate_event_impact(hi, sensitivity=False)["totals"]["total"]
        rows.append({"driver": d, "base_value": float(base),
                     "total_at_half": t_lo, "total_at_double": t_hi,
                     "swing": round(t_hi - t_lo, 2)})
    return sorted(rows, key=lambda r: -r["swing"])
