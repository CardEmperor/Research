"""Tests: hand-calculated expectations for every module, and the agent loop
driven by a scripted stand-in for the Claude API."""

import json
import math
import os
from types import SimpleNamespace

import pytest

from cyber_analyst import (accumulation, ai_risk, checks, impact, knowledge,
                           loss_model, pricing, rate_filing)
from cyber_analyst.agent import CyberAnalystAgent
from cyber_analyst.policy import apply_policy_terms
from cyber_analyst.tools import EXAMPLES_DIR, TOOLS, ToolContext, run_tool


def example(name):
    with open(os.path.join(EXAMPLES_DIR, name + ".json")) as fh:
        return json.load(fh)


# --- financial impact -----------------------------------------------------

def test_bi_formula_by_hand():
    ev = {"event_type": "ransomware", "annual_revenue": 87600000,
          "outage_hours": 50, "revenue_dependency": 0.5,
          "contribution_margin": 0.4, "operating_hours_per_year": 8760,
          "recovered_revenue_share": 0.0, "extra_expense_share_of_bi": 0.0}
    out = impact.estimate_event_impact(ev)
    bi = next(c for c in out["components"] if c["component"] ==
              "business_interruption")
    # 87.6m / 8760 = 10,000 per hour x 0.5 x 0.4 = 2,000 per hour x 50 h
    assert bi["hourly_loss"] == 2000 and bi["amount"] == 100000
    assert bi["trigger"] == "security_failure"
    total = sum(c["amount"] for c in out["components"])
    assert out["totals"]["total"] == pytest.approx(total)


def test_defaults_are_listed_and_counted():
    out = impact.estimate_event_impact({"event_type": "data_breach",
                                        "annual_revenue": 50e6,
                                        "records_compromised": 10000})
    names = [a["name"] for a in out["assumptions"]]
    assert "notification_cost_per_record" in names
    assert out["defaults_used"] == len(names)
    notif = next(c for c in out["components"] if c["component"] == "notification")
    assert notif["amount"] == 2.0 * 10000


def test_missing_revenue_is_an_error_not_a_guess():
    assert "error" in impact.estimate_event_impact({"event_type": "ransomware"})


def test_cloud_outage_is_dependent_bi_and_non_malicious():
    out = impact.estimate_event_impact({"event_type": "cloud_outage",
                                        "annual_revenue": 10e6})
    bi = next(c for c in out["components"] if c["component"] ==
              "business_interruption")
    assert bi["section"] == "dependent_business_interruption"
    assert bi["trigger"] == "system_failure"


# --- policy terms ---------------------------------------------------------

def test_policy_terms_by_hand():
    comps = [
        {"component": "forensics", "section": "incident_response",
         "amount": 100000},
        {"component": "business_interruption", "section":
         "business_interruption", "amount": 20000, "hourly_loss": 1000,
         "hours": 20, "trigger": "security_failure"},
        {"component": "ransom", "section": "cyber_extortion", "amount": 500000},
        {"component": "regulatory_fines", "section": "regulatory",
         "amount": 80000},
        {"component": "lost_future_customers", "section": None,
         "amount": 40000},
    ]
    pol = {"aggregate_limit": 10e6, "retention": 50000, "sections": {
        "incident_response": {},
        "business_interruption": {"waiting_period_hours": 8},
        "cyber_extortion": {"sublimit": 300000, "coinsurance": 0.2},
        "regulatory": {"fines_insurable": False}}}
    out = apply_policy_terms(comps, pol)
    # Covered before retention: IR 100,000 + BI 12h x 1,000 = 12,000 + ransom
    # 500,000 = 612,000. Retention 50,000 pro rata. Ransom share of retention
    # 50,000 x 500/612 = 40,849.67; above it 459,150.33; insured keeps 20% =
    # 91,830.07; 367,320.26 left, cut to the 300,000 sublimit.
    secs = dict((s["section"], s) for s in out["sections"])
    assert secs["cyber_extortion"]["paid"] == 300000
    ir_paid = 100000 - 50000 * 100000 / 612000
    bi_paid = 12000 - 50000 * 12000 / 612000
    assert out["insurer_pays"] == pytest.approx(300000 + ir_paid + bi_paid,
                                                abs=0.02)
    k = out["retained_breakdown"]
    assert k["waiting_period"] == 8000
    assert k["not_covered"] == 80000 + 40000
    assert k["retention"] == 50000
    assert out["insurer_pays"] + out["insured_retains"] == pytest.approx(
        out["gross_loss"], abs=0.05)
    assert out["checks"] == []


def test_aggregate_limit_caps_the_total():
    comps = [{"component": "x", "section": "incident_response",
              "amount": 3e6}, {"component": "y", "section": "privacy_liability",
                               "amount": 3e6}]
    out = apply_policy_terms(comps, {"aggregate_limit": 5e6, "sections": {
        "incident_response": {}, "privacy_liability": {}}})
    assert out["insurer_pays"] == 5e6
    assert out["retained_breakdown"]["above_aggregate_limit"] == 1e6


def test_trigger_and_whole_event_exclusions():
    comps = [{"component": "business_interruption", "section":
              "dependent_business_interruption", "amount": 1e5, "hours": 30,
              "trigger": "system_failure"}]
    pol = {"aggregate_limit": 1e6, "sections": {
        "dependent_business_interruption": {"triggers": ["security_failure"]}},
        "exclusions": {"state_backed_attack": True}}
    assert apply_policy_terms(comps, pol)["insurer_pays"] == 0
    ok = [dict(comps[0], trigger="security_failure")]
    assert apply_policy_terms(ok, pol)["insurer_pays"] == 1e5
    assert apply_policy_terms(ok, pol, {"state_backed": True})[
        "insurer_pays"] == 0


def test_example_event_reconciles():
    imp = impact.estimate_event_impact(example("event_ransomware"))
    out = apply_policy_terms(imp["components"], example("policy"))
    assert out["checks"] == []
    assert 0 < out["insurer_pays"] < out["gross_loss"]


# --- loss model -----------------------------------------------------------

@pytest.mark.parametrize("sev", [{"median": 150000, "p95": 2e6},
                                 {"dist": "pareto", "scale": 50000,
                                  "alpha": 1.6}])
def test_simulation_matches_closed_form(sev):
    r = loss_model.run_loss_model({"mean": 0.3}, sev,
                                  {"retention": 50000, "occurrence_limit": 2e6},
                                  n_sims=200000, seed=7)
    gap = abs(r["expected_insured_loss"] - r["analytic_expected_insured_loss"])
    assert gap <= 3 * r["simulation_standard_error"]
    assert r["checks"][0].startswith("PASS")


def test_pareto_layer_by_hand():
    # Every claim is at least 1 and the limit is 1, so each pays exactly 1.
    r = loss_model.run_loss_model({"mean": 0.5}, {"dist": "pareto", "scale": 1,
                                                  "alpha": 2},
                                  {"occurrence_limit": 1}, n_sims=100000)
    assert r["analytic_expected_insured_loss"] == 0.5
    assert abs(r["expected_insured_loss"] - 0.5) < 0.01


def test_aggregate_limit_and_zero_frequency():
    r = loss_model.run_loss_model({"mean": 2.0}, {"median": 1e6, "p95": 5e6},
                                  {"aggregate_limit": 1e6}, n_sims=20000)
    assert r["percentiles"]["p99.5"] <= 1e6
    assert r["checks"][0].startswith("PASS")
    z = loss_model.run_loss_model({"mean": 0.0}, {"median": 1e5, "p95": 1e6},
                                  n_sims=5000)
    assert z["expected_insured_loss"] == 0 and z["std_dev"] == 0


def test_negbin_variance_and_lognormal_fit():
    r = loss_model.run_loss_model({"dist": "negbin", "mean": 2.0,
                                   "dispersion": 4}, {"median": 1e5,
                                                      "p95": 1e6},
                                  n_sims=5000)
    assert r["claim_count_variance"] == pytest.approx(2 + 4 / 4)
    f = loss_model.fit_lognormal(median=150000, p95=2e6)
    assert f["implied"]["p95"] == pytest.approx(2e6, rel=1e-6)
    assert f["implied"]["median"] == pytest.approx(150000, rel=1e-6)
    assert "error" in loss_model.fit_lognormal(median=1e6, p95=5e5)


# --- pricing --------------------------------------------------------------

def test_price_by_hand():
    p = pricing.indicative_price(10000, std_dev=50000, tvar=400000, limit=1e6,
                                 claims_expense_ratio=0.1,
                                 variable_expense_ratio=0.25,
                                 profit_margin=0.05, risk_load_factor=0.1,
                                 cost_of_capital=0.1, fixed_expense=0)
    # (10,000 x 1.1 + 0.1 x 50,000) / 0.70 = 22,857.14
    assert p["technical_premium"] == pytest.approx(22857.14, abs=0.01)
    assert p["premium_by_risk_load"]["capital"] == pytest.approx(
        (11000 + 0.1 * 390000) / 0.7, abs=0.01)
    assert p["rate_on_line"] == pytest.approx(0.022857, abs=1e-6)
    assert p["assumptions"] == []
    assert "error" in pricing.indicative_price(1, variable_expense_ratio=0.9,
                                               profit_margin=0.2)


# --- rate filing ----------------------------------------------------------

def test_rate_account_example_by_hand():
    r = rate_filing.rate_account(example("rating_plan"), example("account"))
    # (15,350 + 80 x 20) x 1.10 x 2.95 x 0.86 x 1.07 x (1 - 0.23)
    expect = 16950 * 1.10 * 2.95 * 0.86 * 1.07 * 0.77
    assert r["premium"] == round(expect)
    assert r["schedule_modification"] == pytest.approx(-0.23)


def test_interpolation_and_schedule_cap():
    plan = example("rating_plan")
    acct = dict(example("account"), limit=4000000,
                controls={k: True for k, v in plan["schedule_rating"][
                    "factors"].items() if v < 0})
    r = rate_filing.rate_account(plan, acct)
    ilf = next(s for s in r["worksheet"] if s["step"] ==
               "increased limit factor")
    assert ilf["factor"] == pytest.approx(2.55)
    assert "interpolated" in ilf["detail"]
    assert r["schedule_modification"] == -0.25 and r["schedule_capped"]
    bad = dict(acct, industry="space_mining")
    assert "error" in rate_filing.rate_account(plan, bad)


def test_filing_review_clean_and_flawed():
    plan = example("rating_plan")
    acct = example("account")
    clean = {"sections": dict((k, True) for k, _ in rate_filing.FILING_SECTIONS),
             "rating_plan": plan,
             "rating_examples": [{"account": acct, "premium":
                                  rate_filing.rate_account(plan, acct)["premium"]}],
             "actuarial": {"data_sources": ["x"], "trend": "y",
                           "loss_development": "z", "credibility": "w",
                           "indicated_change": 0.05, "selected_change": 0.04,
                           "expense_provisions": {"commission": 0.15}}}
    r = rate_filing.review_rate_filing(clean)
    assert r["counts"]["error"] == 0 and r["counts"]["warning"] == 0
    assert r["ready_to_file"]
    flawed = rate_filing.review_rate_filing(example("filing_draft_with_issues"))
    text = " ".join(f["finding"] for f in flawed["findings"])
    assert not flawed["ready_to_file"]
    for expect in ("missing dislocation", "larger retention",
                   "filed premium 41,250", "no criteria", "exceeds the indicated"):
        assert expect in text


def test_rate_indication_by_hand():
    r = rate_filing.indicate_rate_change(10e6, 6.2e6, trend_rate=0.07,
                                         trend_years=2, claim_count=300,
                                         complement_change=0.05)
    lr = 6.2e6 * 1.07 ** 2 / 10e6
    ind = (lr + 0.05) / 0.70 - 1
    z = math.sqrt(300 / 1082.0)
    assert r["indicated_change"] == pytest.approx(ind, abs=1e-4)
    assert r["credibility"] == pytest.approx(z, abs=1e-4)
    assert r["credibility_weighted_change"] == pytest.approx(
        z * ind + (1 - z) * 0.05, abs=1e-4)


# --- accumulation ---------------------------------------------------------

TINY = {"insureds": [
    {"id": "A", "revenue": 8760000, "limit": 1e6, "retention": 10000,
     "bi_waiting_period_hours": 8, "dbi_waiting_period_hours": 12,
     "dbi_covered": True, "system_failure_covered": True,
     "contribution_margin": 0.5,
     "dependencies": {"cloud": {"vendor": "C1", "revenue_dependency": 1.0}}},
    {"id": "B", "revenue": 8760000, "limit": 2e6, "retention": 10000,
     "dbi_covered": False, "contribution_margin": 0.5,
     "dependencies": {"cloud": {"vendor": "C1", "revenue_dependency": 1.0}}},
    {"id": "C", "revenue": 8760000, "limit": 1e6, "retention": 10000,
     "contribution_margin": 0.5,
     "dependencies": {"cloud": {"vendor": "C2", "revenue_dependency": 1.0}}}]}


def test_concentration_by_hand():
    r = accumulation.concentration_report(TINY)
    cloud = r["categories"][0]["vendors"]
    c1 = next(v for v in cloud if v["vendor"] == "C1")
    assert c1["insureds"] == 2 and c1["share_of_limit"] == 0.75
    # 1,000 per hour of revenue x dependency 1 x margin 0.5, two insureds
    assert c1["bi_exposure_per_hour"] == 1000
    assert r["categories"][0]["hhi_by_limit"] == pytest.approx(0.75 ** 2 + 0.25 ** 2)


def test_outage_scenario_by_hand():
    r = accumulation.run_scenario(TINY, {"type": "provider_outage",
                                         "vendor": "C1", "outage_hours": 32})
    rows = dict((x["id"], x) for x in r["largest"])
    # A: 500 per hour x (32 - 12) h = 10,000, all inside the 10,000 retention
    assert rows["A"]["insured_loss_if_hit"] == 0
    assert rows["A"]["reason"] == "loss within retention"
    assert rows["B"]["reason"] == "no dependent BI cover"
    r = accumulation.run_scenario(TINY, {"type": "provider_outage",
                                         "vendor": "C1", "outage_hours": 52})
    rows = dict((x["id"], x) for x in r["largest"])
    assert rows["A"]["insured_loss_if_hit"] == 500 * 40 - 10000
    assert r["dependants"] == 2


def test_shared_events_fatten_the_tail_not_the_mean():
    ev = example("systemic_events")
    r = accumulation.simulate_portfolio(example("portfolio"),
                                        ev["systemic_events"],
                                        ev["idiosyncratic"], n_sims=20000)
    assert r["checks"][0].startswith("PASS")
    assert r["tail_ratio_1_in_200"] > 1.3


# --- AI risk --------------------------------------------------------------

def test_ai_review_levels():
    r = ai_risk.ai_risk_review(example("ai_profile"))
    assert r["overall_attention"] == "high"
    unknown = ai_risk.ai_risk_review({})
    assert all(e["level"] == "unknown" for e in unknown["exposures"])
    good = ai_risk.ai_risk_review({
        "payment_out_of_band_verification": True,
        "deepfake_awareness_training": True, "customer_facing_genai": True,
        "ai_agents_with_system_access": False, "llm_app_security_testing": True,
        "genai_with_sensitive_data": False, "patch_sla_critical_days": 7,
        "ai_inventory": True})
    assert good["overall_attention"] == "low"


# --- checks ---------------------------------------------------------------

def test_pii_masking():
    text = ("Claimant jane.doe@example.com, SSN 123-45-6789, card 4111 1111 "
            "1111 1111, phone (212) 555-0147; premium 4,111,111,111,111,112.")
    masked, found = checks.redact_pii(text)
    kinds = sorted(k for k, _ in found)
    assert kinds == ["CARD", "EMAIL", "PHONE", "SSN"]
    assert "jane.doe" not in masked and "123-45-6789" not in masked
    assert "[CARD]" in masked
    assert "4,111,111,111,111,112" in masked   # fails Luhn: not a card


def test_figure_audit_traces_rounding_and_flags_inventions():
    tool_out = {"expected_insured_loss": 1234567.0, "ratio": 0.1234,
                "aggregate_exceedance": {"1_in_200": 5e6}}
    answer = ("Expected loss is about $1.2m (12.3% of limit); the 1-in-200 is "
              "5,000,000 in 2024. Three steps. Invented: 7.7m.")
    a = checks.audit_figures(answer, [tool_out])
    assert [u["figure"] for u in a["unverified"]] == ["7.7m"]
    assert a["status"] == "review"


# --- tools and agent loop -------------------------------------------------

def test_every_tool_has_a_schema_and_runs_on_examples():
    ctx = ToolContext()
    inputs = {
        "explain_topic": {"topic": "accumulation"},
        "estimate_event_impact": {"event": "example:event_ransomware"},
        "apply_policy_terms": {"policy": "example:policy",
                               "use_last_impact": True},
        "fit_severity": {"median": 1e5, "p99": 5e6},
        "run_loss_model": {"frequency": {"mean": 0.1},
                           "severity": {"median": 1e5, "p95": 1e6},
                           "n_sims": 5000},
        "indicative_price": {"use_last_model": True},
        "rate_account": {"plan": "example:rating_plan",
                         "account": "example:account"},
        "review_rate_filing": {"filing": "example:filing_draft_with_issues"},
        "indicate_rate_change": {"premium_at_current_rates": 1e6,
                                 "ultimate_loss_and_lae": 6e5},
        "portfolio_concentration": {"portfolio": "example:portfolio"},
        "accumulation_scenario": {"portfolio": "example:portfolio",
                                  "scenario": "example:scenario_cloud_outage"},
        "simulate_portfolio_accumulation": {
            "portfolio": "example:portfolio",
            "systemic_events": "example:systemic_events", "n_sims": 2000},
        "ai_risk_review": {"profile": "example:ai_profile"},
        "verify_answer_figures": {"draft": "nothing to check"},
    }
    assert set(inputs) == set(t["name"] for t in TOOLS)
    for t in TOOLS:
        assert t["input_schema"]["type"] == "object"
        text, err = run_tool(t["name"], inputs[t["name"]], ctx)
        assert not err, (t["name"], text[:300])
        json.loads(text)


def test_example_names_cannot_escape_the_examples_folder():
    text, err = run_tool("review_rate_filing",
                         {"filing": "example:../../../etc/passwd"}, ToolContext())
    assert err and "no example named" in text


class FakeClient(object):
    """Replays scripted responses and records what it was sent.

    A script entry is a response, or a function returning one - used when the
    response depends on what the tools produced.
    """

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.messages = self

    def create(self, **kw):
        self.sent.append(json.loads(json.dumps(kw["messages"], default=lambda o:
                                                o.__dict__)))
        assert kw["tools"] and kw["system"]
        step = self.script.pop(0)
        return step() if callable(step) else step


def _use(i, name, inp):
    return SimpleNamespace(type="tool_use", id="tu_%d" % i, name=name,
                           input=inp)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def test_agent_loop_runs_tools_and_audits_the_answer(tmp_path):
    script = [
        SimpleNamespace(stop_reason="tool_use", content=[
            _text("Modelling the layer."),
            _use(1, "run_loss_model", {"frequency": {"mean": 0.2},
                                       "severity": {"median": 1e5,
                                                    "p95": 1e6},
                                       "terms": {"occurrence_limit": 1e6},
                                       "n_sims": 20000})]),
        SimpleNamespace(stop_reason="tool_use", content=[
            _use(2, "indicative_price", {"use_last_model": True}),
            _use(3, "no_such_tool", {})]),
    ]

    # The final answer quotes the premium the tool produced, plus one
    # figure no tool produced - which the audit must catch.
    def final():
        price = agent.ctx.last["indicative_price"]["technical_premium"]
        return SimpleNamespace(stop_reason="end_turn", content=[_text(
            "Indicative premium {:,.0f}; market average 31,415.".format(price))])
    script.append(final)
    client = FakeClient(script)
    agent = CyberAnalystAgent(client=client, model="test-model",
                              log_dir=str(tmp_path))

    res = agent.ask("Price a 1m limit for jane@example.com's firm")
    assert res.stop_reason == "end_turn"
    assert [c["tool"] for c in res.tool_calls] == ["run_loss_model",
                                                   "indicative_price",
                                                   "no_such_tool"]
    assert "jane@example.com" not in json.dumps(client.sent[0])
    assert res.pii_masked
    # Tool results went back with the right ids, the bad tool as an error.
    results = agent.messages[4]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_2", "tu_3"]
    assert results[1].get("is_error") is True
    unverified = [u["figure"] for u in res.verification["figures"]["unverified"]]
    assert unverified == ["31,415"]
    assert res.log_path and os.path.exists(res.log_path)
    assert "Not traced: 31,415" in res.text()


def test_knowledge_topics_complete():
    listing = knowledge.explain_topic()
    assert [t["topic"] for t in listing["topics"]] == knowledge.ORDER
    for k in knowledge.ORDER:
        t = knowledge.explain_topic(k)
        assert t["key_points"] and t["pitfalls"] and t["related_tools"]
        for name in t["related_tools"]:
            assert name in [x["name"] for x in TOOLS]
    assert knowledge.explain_topic("rate filing")["topic"] == "rate_filing"


def test_real_sdk_round_trip_through_a_mock_transport():
    """The real anthropic SDK accepts what the agent sends back to it."""
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        usage = {"input_tokens": 1, "output_tokens": 1}
        if len(sent) == 1:
            content = [{"type": "tool_use", "id": "toolu_01",
                        "name": "fit_severity",
                        "input": {"median": 100000, "p95": 1000000}}]
            stop = "tool_use"
        else:
            content, stop = [{"type": "text", "text": "Done."}], "end_turn"
        return httpx2.Response(200, json={
            "id": "msg", "type": "message", "role": "assistant",
            "model": body["model"], "content": content, "stop_reason": stop,
            "stop_sequence": None, "usage": usage})

    client = anthropic.Anthropic(api_key="sk-test-not-real", http_client=
                                 httpx2.Client(transport=httpx2.MockTransport(
                                     handler)))
    res = CyberAnalystAgent(client=client).ask("fit a severity")
    assert res.answer == "Done." and len(sent) == 2
    back = sent[1]["messages"]
    assert back[1]["content"][0]["type"] == "tool_use"
    assert back[2]["content"][0]["tool_use_id"] == "toolu_01"
    assert len(sent[0]["tools"]) == len(TOOLS)


def test_tool_schemas_are_valid_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    for t in TOOLS:
        jsonschema.Draft202012Validator.check_schema(t["input_schema"])
