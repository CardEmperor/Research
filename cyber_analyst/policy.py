"""Apply a cyber policy's terms to an event's cost components.

The order of operations, which real wordings vary on, is fixed here and
reported with the result so it can be compared with the actual policy:

1. Exclusions that remove the whole event (state-backed attack,
   infrastructure failure) when the event carries that flag.
2. Per component: is there a section for it, does the section's trigger
   (security failure, system failure) match, are fines insurable.
3. Business interruption pays only the hours beyond the waiting period.
4. One retention per claim, shared across sections pro rata.
5. Per section, on the amount above its share of the retention: the
   insured's coinsurance share, then the sublimit.
6. The aggregate limit caps the total.

Every dollar of the gross loss is accounted for: what the insurer pays plus
each reason the insured keeps the rest adds back to the gross.
"""

SECTION_NAMES = (
    "incident_response", "notification_costs", "business_interruption",
    "dependent_business_interruption", "data_restoration", "cyber_extortion",
    "funds_transfer_fraud", "regulatory", "pci", "privacy_liability",
    "media_liability")


def apply_policy_terms(components, policy, event_flags=None):
    """Insurer recovery and insured retention for each component and section."""
    policy = policy or {}
    flags = event_flags or {}
    sections = policy.get("sections") or {}
    exclusions = policy.get("exclusions") or {}
    agg = float(policy.get("aggregate_limit") or 0.0)
    retention = float(policy.get("retention") or 0.0)
    if agg <= 0:
        return {"error": "policy.aggregate_limit must be positive"}
    unknown = [s for s in sections if s not in SECTION_NAMES]

    gross = round(sum(float(c.get("amount") or 0.0) for c in components), 2)
    kept = {"not_covered": 0.0, "waiting_period": 0.0, "retention": 0.0,
            "coinsurance": 0.0, "above_sublimit": 0.0,
            "above_aggregate_limit": 0.0}
    rows, notes = [], []

    whole_event = None
    if flags.get("state_backed") and exclusions.get("state_backed_attack"):
        whole_event = "state-backed attack exclusion applies to the event"
    elif flags.get("infrastructure_failure") and exclusions.get(
            "infrastructure_failure"):
        whole_event = "infrastructure failure exclusion applies to the event"

    covered_by_section = {}
    for c in components:
        amount = float(c.get("amount") or 0.0)
        sec_name = c.get("section")
        sec = sections.get(sec_name) if sec_name else None
        row = {"component": c.get("component"), "section": sec_name,
               "gross": round(amount, 2)}
        if whole_event:
            row.update(covered=0.0, reason=whole_event)
        elif sec is None:
            row.update(covered=0.0, reason="no section of the policy responds"
                       if sec_name else "not insurable (indirect loss)")
        elif sec.get("triggers") and c.get("trigger") and \
                c["trigger"] not in sec["triggers"]:
            row.update(covered=0.0, reason="{} cover is triggered only by {}"
                       .format(sec_name, " or ".join(sec["triggers"])))
        elif c.get("component") == "regulatory_fines" and \
                not sec.get("fines_insurable", True):
            row.update(covered=0.0, reason="fines not insurable under this "
                                           "policy or law")
        else:
            covered = amount
            wp = float(sec.get("waiting_period_hours") or 0.0)
            hours = c.get("hours")
            if wp and hours is None and c.get("component") == "extra_expense":
                hours = _bi_hours(components, sec_name)
            if wp and hours:
                frac = max(0.0, float(hours) - wp) / float(hours)
                covered = amount * frac
                kept["waiting_period"] += amount - covered
                row["waiting_period_hours"] = wp
            row.update(covered=round(covered, 2), reason="covered")
            covered_by_section[sec_name] = \
                covered_by_section.get(sec_name, 0.0) + covered
        if row["reason"] != "covered":
            kept["not_covered"] += amount
        rows.append(row)

    total_covered = sum(covered_by_section.values())
    ret_used = min(retention, total_covered)
    kept["retention"] = ret_used
    section_rows, paid_total = [], 0.0
    for name, cov in sorted(covered_by_section.items(), key=lambda kv: -kv[1]):
        sec = sections[name]
        ret_share = ret_used * cov / total_covered if total_covered else 0.0
        above = cov - ret_share
        coins = float(sec.get("coinsurance") or 0.0)
        coins_kept = above * coins
        after_coins = above - coins_kept
        sub = sec.get("sublimit")
        paid = min(float(sub), after_coins) if sub is not None else after_coins
        kept["coinsurance"] += coins_kept
        kept["above_sublimit"] += after_coins - paid
        section_rows.append({
            "section": name, "covered_loss": round(cov, 2),
            "retention_share": round(ret_share, 2),
            "coinsurance_kept": round(coins_kept, 2),
            "sublimit": sub, "paid_before_aggregate": round(paid, 2)})
        paid_total += paid

    paid_final = min(agg, paid_total)
    kept["above_aggregate_limit"] = paid_total - paid_final
    if paid_total > agg:
        notes.append("Aggregate limit of {:,.0f} exhausted; sections are cut "
                     "back pro rata in this summary.".format(agg))
        for r in section_rows:
            r["paid"] = round(r["paid_before_aggregate"] * agg / paid_total, 2)
    else:
        for r in section_rows:
            r["paid"] = r["paid_before_aggregate"]

    kept = dict((k, round(v, 2)) for k, v in kept.items())
    retained = round(sum(kept.values()), 2)
    checks = []
    if abs(round(paid_final, 2) + retained - gross) > 0.05:
        checks.append("Reconciliation failed: paid + retained != gross")
    if unknown:
        checks.append("Unknown policy sections ignored: " + ", ".join(unknown))
    return {
        "gross_loss": gross,
        "insurer_pays": round(paid_final, 2),
        "insured_retains": retained,
        "retained_breakdown": kept,
        "share_insured": round(paid_final / gross, 4) if gross else 0.0,
        "components": rows,
        "sections": section_rows,
        "notes": notes,
        "checks": checks,
        "order_of_operations": [
            "whole-event exclusions", "section, trigger and insurability per "
            "component", "BI waiting period", "one retention per claim, pro "
            "rata across sections", "coinsurance, then sublimit, per section",
            "aggregate limit"],
    }


def _bi_hours(components, section):
    for c in components:
        if c.get("component") == "business_interruption" and \
                c.get("section") == section:
            return c.get("hours")
    return None
