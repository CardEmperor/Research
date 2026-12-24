"""The agent's tools: JSON schemas for Claude and the functions behind them.

Every tool returns a JSON object. Inputs that are large documents
(portfolios, rating plans, filings, policies) may be given inline, as
"example:<name>" for a bundled example file, or as "attached:<name>" for a
file the user attached on the command line. The model can name only those
files: it cannot read arbitrary paths.

Two tools can take their numbers from the previous step instead of having
the model copy them: indicative_price(use_last_model=true) and
apply_policy_terms(use_last_impact=true). Copying figures between steps is
where an assistant most easily slips, so the agent is told to use these.
"""

import json
import os

from . import accumulation, ai_risk, checks, impact, knowledge, loss_model
from . import policy as policy_mod
from . import pricing, rate_filing

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "examples")


class ToolContext(object):
    """State shared by the tools across one agent session."""

    def __init__(self, attachments=None):
        self.attachments = dict(attachments or {})
        self.last = {}
        self.log = []
        self.user_texts = []

    def resolve(self, value, what):
        if isinstance(value, str):
            if value.startswith("example:"):
                name = os.path.basename(value.split(":", 1)[1])
                path = os.path.join(EXAMPLES_DIR, name if name.endswith(
                    ".json") else name + ".json")
                if not os.path.isfile(path):
                    raise ValueError("no example named {!r}; examples: {}".format(
                        name, ", ".join(sorted(f[:-5] for f in os.listdir(
                            EXAMPLES_DIR) if f.endswith(".json")))))
                with open(path) as fh:
                    return json.load(fh)
            if value.startswith("attached:"):
                name = value.split(":", 1)[1]
                if name not in self.attachments:
                    raise ValueError("nothing attached as {!r}; attached: {}"
                                     .format(name, ", ".join(self.attachments)
                                             or "none"))
                return self.attachments[name]
            raise ValueError("{} must be an object, 'example:<name>' or "
                             "'attached:<name>'".format(what))
        if value is None:
            raise ValueError("{} is required".format(what))
        return value


def _obj(desc, props=None, required=None, extra=True):
    s = {"type": "object", "description": desc}
    if props:
        s["properties"] = props
    if required:
        s["required"] = required
    if not extra:
        s["additionalProperties"] = False
    return s


_DOC = {"description": "An object, 'example:<name>' (bundled example) or "
                       "'attached:<name>' (file the user attached)."}

_EVENT = _obj(
    "The cyber event. Omitted values fall back to listed illustrative "
    "defaults.",
    {"event_type": {"type": "string", "enum": list(impact.EVENT_TYPES)},
     "annual_revenue": {"type": "number"},
     "records_compromised": {"type": "number"},
     "outage_hours": {"type": "number"},
     "revenue_dependency": {"type": "number", "description":
                            "share of revenue that stops, 0-1"},
     "contribution_margin": {"type": "number"},
     "operating_hours_per_year": {"type": "number"},
     "recovered_revenue_share": {"type": "number"},
     "outage_source": {"type": "string", "enum": ["own_systems", "provider"]},
     "malicious": {"type": "boolean"},
     "forensics_and_response": {"type": "number"},
     "breach_counsel": {"type": "number"},
     "data_restoration": {"type": "number"},
     "ransom_demand": {"type": "number"},
     "pay_ransom": {"type": "boolean"},
     "funds_transfer_loss": {"type": "number"},
     "regulatory_defense": {"type": "number"},
     "regulatory_fines": {"type": "number"},
     "pci_assessments": {"type": "number"},
     "third_party_claims": {"type": "number"},
     "customer_churn_share": {"type": "number"},
     "gdpr_applies": {"type": "boolean"}},
    ["event_type"])


def _doc_or(schema, example):
    """A schema that also accepts 'example:<name>' or 'attached:<name>'."""
    s = dict(schema)
    s.pop("type", None)
    s.pop("required", None)
    s["description"] = (s.get("description", "") + " Or the string "
                        "'example:{}' or 'attached:<name>'.".format(example)
                        ).strip()
    return s


TOOLS = []


def tool(name, description, schema):
    def deco(fn):
        TOOLS.append({"name": name, "description": description,
                      "input_schema": schema, "fn": fn})
        return fn
    return deco


@tool("explain_topic",
      "Curriculum brief on a cyber insurance topic: key points and common "
      "pitfalls. Call with no topic to list topics. Use it when teaching or "
      "before explaining a concept, so explanations stay consistent.",
      _obj("", {"topic": {"type": "string", "enum": knowledge.ORDER}}))
def _explain(args, ctx):
    return knowledge.explain_topic(args.get("topic"))


@tool("estimate_event_impact",
      "Bottom-up financial impact of one cyber event: cost components with "
      "formulas, totals by first party / third party / indirect, the "
      "defaults used for missing inputs, and a sensitivity table showing "
      "which drivers move the total most.",
      _obj("", {"event": _doc_or(_EVENT, "event_ransomware")}, ["event"]))
def _impact(args, ctx):
    ev = ctx.resolve(args.get("event"), "event")
    return impact.estimate_event_impact(ev)


@tool("apply_policy_terms",
      "Split an event's cost into what the policy pays and what the insured "
      "keeps, applying section triggers, BI waiting periods, exclusions, the "
      "retention, coinsurance, sublimits and the aggregate limit. Set "
      "use_last_impact=true to use the components from the last "
      "estimate_event_impact call.",
      _obj("", {"policy": _DOC, "use_last_impact": {"type": "boolean"},
                "components": {"type": "array", "items": {"type": "object"}},
                "event_flags": _obj("Facts that trigger whole-event "
                                    "exclusions", {
                                        "state_backed": {"type": "boolean"},
                                        "infrastructure_failure":
                                            {"type": "boolean"}})},
           ["policy"]))
def _policy(args, ctx):
    pol = ctx.resolve(args.get("policy"), "policy")
    comps = args.get("components")
    if args.get("use_last_impact") or not comps:
        last = ctx.last.get("estimate_event_impact")
        if not last:
            return {"error": "no earlier estimate_event_impact result to use"}
        comps = last["components"]
    return policy_mod.apply_policy_terms(comps, pol, args.get("event_flags"))


@tool("fit_severity",
      "Fit a lognormal claim severity from two facts: median with p90, p95 or "
      "p99; median with mean; or mean with cv. Returns mu, sigma and the "
      "implied mean and percentiles to sanity-check the fit.",
      _obj("", dict((k, {"type": "number"}) for k in
                    ("median", "mean", "cv", "p90", "p95", "p99"))))
def _fit(args, ctx):
    return loss_model.fit_lognormal(**dict(
        (k, float(v)) for k, v in args.items() if v is not None))


@tool("run_loss_model",
      "Monte Carlo frequency-severity model of annual insured loss for a "
      "policy layer. Returns expected ground-up and insured loss, standard "
      "deviation, simulation error, percentiles, TVaR, aggregate and "
      "occurrence exceedance by return period, and a check against the "
      "closed-form expected loss.",
      _obj("", {
          "frequency": _obj("Claims per year", {
              "dist": {"type": "string", "enum": ["poisson", "negbin"]},
              "mean": {"type": "number"},
              "dispersion": {"type": "number", "description":
                             "negbin only: variance = mean + mean^2/dispersion"}},
              ["mean"]),
          "severity": _obj("Ground-up loss per claim. lognormal: mu and sigma, "
                           "or median with p90/p95/p99, or mean with cv. "
                           "pareto: scale and alpha.", {
                               "dist": {"type": "string",
                                        "enum": ["lognormal", "pareto"]},
                               **dict((k, {"type": "number"}) for k in (
                                   "mu", "sigma", "median", "mean", "cv",
                                   "p90", "p95", "p99", "scale", "alpha"))}),
          "terms": _obj("Policy layer", dict((k, {"type": "number"}) for k in (
              "retention", "occurrence_limit", "aggregate_limit", "share"))),
          "n_sims": {"type": "integer", "minimum": 1000, "maximum": 2000000},
          "seed": {"type": "integer"}},
          ["frequency", "severity"]))
def _model(args, ctx):
    return loss_model.run_loss_model(
        args["frequency"], args["severity"], args.get("terms"),
        n_sims=args.get("n_sims", 50000), seed=args.get("seed", 12345))


@tool("indicative_price",
      "Indicative technical premium from expected loss: claims expense, risk "
      "load (standard deviation or capital), fixed and variable expense and "
      "profit, with the premium under each risk load, expected loss ratio "
      "and rate on line. Set use_last_model=true to take expected loss, "
      "standard deviation, TVaR 99 and limit from the last run_loss_model "
      "call instead of copying them.",
      _obj("", {"use_last_model": {"type": "boolean"},
                **dict((k, {"type": "number"}) for k in (
                    "expected_loss", "std_dev", "tvar", "limit",
                    "claims_expense_ratio", "variable_expense_ratio",
                    "fixed_expense", "profit_margin", "risk_load_factor",
                    "cost_of_capital", "minimum_premium")),
                "risk_load_method": {"type": "string",
                                     "enum": ["std", "capital", "none"]}}))
def _price(args, ctx):
    a = dict(args)
    if a.pop("use_last_model", False):
        m = ctx.last.get("run_loss_model")
        if not m:
            return {"error": "no earlier run_loss_model result to use"}
        a.setdefault("expected_loss", m["expected_insured_loss"])
        a.setdefault("std_dev", m["std_dev"])
        a.setdefault("tvar", m["tvar"]["tvar_99"])
        t = m["inputs"]["terms"]
        a.setdefault("limit", t.get("aggregate_limit") or
                     t.get("occurrence_limit"))
    if a.get("expected_loss") is None:
        return {"error": "expected_loss is required (or use_last_model)"}
    return pricing.indicative_price(**a)


@tool("rate_account",
      "Rate one account under a filed-style rating plan and return the "
      "premium with a step-by-step rating worksheet (base premium by "
      "revenue, industry, ILF, retention, optional coverages, capped "
      "schedule rating, minimum premium).",
      _obj("", {"plan": _DOC, "account": _doc_or(_obj(
          "revenue, industry, limit, retention, optional_coverages (list), "
          "controls (item -> true/false)"), "account")},
           ["plan", "account"]))
def _rate(args, ctx):
    return rate_filing.rate_account(ctx.resolve(args["plan"], "plan"),
                                    ctx.resolve(args["account"], "account"))


@tool("review_rate_filing",
      "Review a draft cyber rate filing: required sections, factors that move "
      "the wrong way, uncapped or undocumented schedule rating, rating "
      "examples the plan does not reproduce, and gaps in actuarial support.",
      _obj("", {"filing": _DOC}, ["filing"]))
def _review(args, ctx):
    return rate_filing.review_rate_filing(ctx.resolve(args["filing"], "filing"))


@tool("indicate_rate_change",
      "Loss ratio method rate indication: trended losses over premium at "
      "current rates, with expense and profit provisions, credibility "
      "weighted (square-root rule, 1,082 claims for full credibility) "
      "against a complement.",
      _obj("", dict((k, {"type": "number"}) for k in (
          "premium_at_current_rates", "ultimate_loss_and_lae", "trend_rate",
          "trend_years", "variable_expense_ratio", "fixed_expense_ratio",
          "profit_margin", "claim_count", "full_credibility_claims",
          "complement_change")),
          ["premium_at_current_rates", "ultimate_loss_and_lae"]))
def _indicate(args, ctx):
    return rate_filing.indicate_rate_change(**args)


@tool("portfolio_concentration",
      "How much of a portfolio's insureds, limit and hourly BI exposure "
      "depend on each technology provider, by category, with HHI and the "
      "concentrations above a threshold share of limit.",
      _obj("", {"portfolio": _DOC, "threshold": {"type": "number"}},
           ["portfolio"]))
def _conc(args, ctx):
    return accumulation.concentration_report(
        ctx.resolve(args["portfolio"], "portfolio"),
        float(args.get("threshold", 0.25)))


@tool("accumulation_scenario",
      "One deterministic event at a provider against every insured that "
      "depends on it: provider_outage (dependent BI, waiting periods, "
      "system-failure cover) or software_compromise / msp_compromise (share "
      "of dependants hit). Returns loss if all are hit, expected loss, share "
      "of portfolio limit and why insureds are or are not covered.",
      _obj("", {"portfolio": _DOC, "scenario": _doc_or(_obj("", {
          "type": {"type": "string", "enum": ["provider_outage",
                                              "software_compromise",
                                              "msp_compromise"]},
          "vendor": {"type": "string"},
          "outage_hours": {"type": "number"},
          "compromise_rate": {"type": "number"},
          "incident_cost_per_affected": {"type": "number"},
          "malicious": {"type": "boolean"}}), "scenario_cloud_outage")},
          ["portfolio", "scenario"]))
def _scen(args, ctx):
    return accumulation.run_scenario(
        ctx.resolve(args["portfolio"], "portfolio"),
        ctx.resolve(args["scenario"], "scenario"))


@tool("simulate_portfolio_accumulation",
      "Common-shock simulation of annual portfolio loss from systemic "
      "provider events plus independent claims, next to a baseline with the "
      "same expected loss but no shared events. Returns return-period "
      "losses for both, the tail ratio at 1-in-200 and each event's "
      "contribution to the worst years.",
      _obj("", {"portfolio": _DOC,
                "systemic_events": {"description": "A list of events or "
                                    "'example:systemic_events'"},
                "idiosyncratic": _obj("Independent claims per insured", {
                    "frequency_per_insured": {"type": "number"},
                    "median_share_of_revenue": {"type": "number"},
                    "sigma": {"type": "number"}}),
                "n_sims": {"type": "integer", "minimum": 1000,
                           "maximum": 500000},
                "seed": {"type": "integer"}},
           ["portfolio", "systemic_events"]))
def _sim(args, ctx):
    events = args["systemic_events"]
    idio = args.get("idiosyncratic")
    if isinstance(events, str):
        doc = ctx.resolve(events, "systemic_events")
        events = doc.get("systemic_events", doc) if isinstance(doc, dict) \
            else doc
        if idio is None and isinstance(doc, dict):
            idio = doc.get("idiosyncratic")
    return accumulation.simulate_portfolio(
        ctx.resolve(args["portfolio"], "portfolio"), events, idio,
        n_sims=args.get("n_sims", 20000), seed=args.get("seed", 2024))


@tool("ai_risk_review",
      "Qualitative screen of how AI changes an insured's cyber exposure: "
      "deepfake payment fraud, prompt injection and agent actions, sensitive "
      "data in AI services, faster exploitation, AI-generated content. "
      "Returns attention levels, affected sections, underwriting questions "
      "and wording to check. Leave unknown answers out.",
      _obj("", {"profile": {"description": "Answers (true/false; "
                            "patch_sla_critical_days a number) or "
                            "'example:ai_profile'"}}, ["profile"]))
def _ai(args, ctx):
    return ai_risk.ai_risk_review(ctx.resolve(args["profile"], "profile"))


@tool("verify_answer_figures",
      "Check a draft answer before sending it: lists every figure that does "
      "not trace to an earlier tool output or to the user's message. Fix or "
      "remove untraced figures, or compute them with a tool.",
      _obj("", {"draft": {"type": "string"}}, ["draft"]))
def _verify(args, ctx):
    sources = [c.get("output") for c in ctx.log] + \
        [c.get("input") for c in ctx.log] + list(ctx.user_texts)
    return checks.audit_figures(args.get("draft", ""), sources)


_BY_NAME = dict((t["name"], t) for t in TOOLS)


def tool_schemas():
    """Tool definitions in the form the Messages API takes."""
    return [{"name": t["name"], "description": t["description"],
             "input_schema": t["input_schema"]} for t in TOOLS]


def run_tool(name, args, ctx, max_chars=60000):
    """Run a tool; returns (JSON text for the model, is_error)."""
    t = _BY_NAME.get(name)
    if t is None:
        out = {"error": "unknown tool {!r}".format(name)}
    else:
        try:
            out = t["fn"](dict(args or {}), ctx)
        except Exception as e:  # report to the model; it can correct its input
            out = {"error": "{}: {}".format(type(e).__name__, e)}
    is_error = isinstance(out, dict) and "error" in out
    if name != "verify_answer_figures":
        ctx.log.append({"tool": name, "input": args, "output": out})
        if not is_error:
            ctx.last[name] = out
    text = json.dumps(out, default=float)
    if len(text) > max_chars:
        text = text[:max_chars] + '..." [output truncated]'
    return text, is_error
