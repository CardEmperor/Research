"""Command line for the cyber insurance analyst.

    python -m cyber_analyst demo                  # every topic, no API key
    python -m cyber_analyst learn [topic]
    python -m cyber_analyst tools                 # list the tools
    python -m cyber_analyst tool run_loss_model --input '{"frequency": ...}'
    python -m cyber_analyst verify --draft-file answer.md --log calls.jsonl
    python -m cyber_analyst ask "question" [--attach portfolio=my.json]
    python -m cyber_analyst chat

ask and chat need the anthropic package and ANTHROPIC_API_KEY; everything
else runs offline.
"""

import argparse
import json
import os
import sys

from . import checks, knowledge
from .tools import EXAMPLES_DIR, TOOLS, ToolContext, run_tool


def money(x):
    return "{:,.0f}".format(float(x))


def _load_attachments(pairs):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            sys.exit("--attach takes name=path, got {!r}".format(p))
        name, path = p.split("=", 1)
        with open(path) as fh:
            out[name] = json.load(fh)
    return out


def _agent(args):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. The agent needs it to call "
                 "Claude.\nWithout a key you can still run every tool: try "
                 "`python -m cyber_analyst demo` or `... tool <name>`.")
    try:
        import anthropic  # noqa: F401
    except ImportError:
        sys.exit("The agent needs the anthropic package: pip install anthropic")
    from .agent import CyberAnalystAgent
    thinking = {"type": "adaptive"} if args.thinking == "adaptive" else None
    return CyberAnalystAgent(model=args.model, max_turns=args.max_turns,
                             thinking=thinking,
                             attachments=_load_attachments(args.attach),
                             mask_pii=not args.no_mask,
                             log_dir=args.log_dir)


def cmd_ask(args):
    agent = _agent(args)
    res = agent.ask(args.question)
    print(res.text())
    if res.log_path:
        print("\nAudit log: " + res.log_path)


def cmd_chat(args):
    agent = _agent(args)
    print("Cyber insurance analyst. Type 'exit' to finish.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("exit", "quit"):
            break
        if q:
            res = agent.ask(q)
            print("\n" + res.text())


def cmd_tools(args):
    if args.schema:
        t = next((t for t in TOOLS if t["name"] == args.schema), None)
        if t is None:
            sys.exit("no tool named {!r}".format(args.schema))
        print(t["description"] + "\n")
        print(json.dumps(t["input_schema"], indent=2))
        return
    for t in TOOLS:
        print("{:<34} {}".format(t["name"], t["description"].split(". ")[0]))
    print("\n`tools --schema NAME` shows a tool's full description and input.")


def cmd_tool(args):
    if args.input_file:
        with open(args.input_file) as fh:
            payload = json.load(fh)
    else:
        payload = json.loads(args.input or "{}")
    ctx = ToolContext(_load_attachments(args.attach))
    if args.log and os.path.exists(args.log):
        # Earlier calls in the same session, so use_last_* links still work.
        with open(args.log) as fh:
            for line in fh:
                call = json.loads(line)
                ctx.log.append(call)
                if isinstance(call.get("output"), dict) and \
                        "error" not in call["output"]:
                    ctx.last[call["tool"]] = call["output"]
    text, is_error = run_tool(args.name, payload, ctx)
    if args.log:
        with open(args.log, "a") as fh:
            fh.write(json.dumps(ctx.log[-1], default=float) + "\n")
    out = json.loads(text) if not text.endswith("[output truncated]") else text
    print(json.dumps(out, indent=2) if isinstance(out, dict) else out)
    sys.exit(1 if is_error else 0)


def cmd_verify(args):
    with open(args.draft_file) as fh:
        draft = fh.read()
    log = []
    if args.log:
        with open(args.log) as fh:
            log = [json.loads(line) for line in fh if line.strip()]
    rep = checks.verification_report(draft, log, [args.question or ""])
    print(checks.format_report(rep))
    sys.exit(0 if rep["figures"]["status"] == "pass" else 2)


def cmd_learn(args):
    res = knowledge.explain_topic(args.topic)
    if "topics" in res and "title" not in res:
        print("Topics:")
        for t in res["topics"]:
            print("  {:<20} {}".format(t["topic"], t["title"])
                  if isinstance(t, dict) else "  " + t)
        return
    print(res["title"].upper())
    print("\n" + res["summary"] + "\n")
    for p in res["key_points"]:
        print("  - " + p)
    print("\nCommon mistakes:")
    for p in res["pitfalls"]:
        print("  - " + p)
    print("\nTools: " + ", ".join(res["related_tools"]))


def cmd_examples(args):
    print(EXAMPLES_DIR)
    for f in sorted(os.listdir(EXAMPLES_DIR)):
        if f.endswith(".json"):
            print("  example:" + f[:-5])


def cmd_demo(args):
    ctx = ToolContext()

    def call(name, payload):
        text, err = run_tool(name, payload, ctx)
        out = json.loads(text)
        if err:
            sys.exit("{} failed: {}".format(name, out.get("error")))
        return out

    def head(n, title):
        print("\n" + "=" * 72 + "\n{}. {}\n".format(n, title) + "=" * 72)

    head(1, "Financial impact of a ransomware event (example:event_ransomware)")
    imp = call("estimate_event_impact", {"event": "example:event_ransomware"})
    for c in imp["components"]:
        print("  {:<26} {:>14}  {}".format(c["component"], money(c["amount"]),
                                           c["section"] or "not insurable"))
    t = imp["totals"]
    print("  {:<26} {:>14}".format("TOTAL", money(t["total"])))
    print("  Biggest drivers (total if halved / doubled):")
    for s in imp["sensitivity"][:3]:
        print("    {:<24} {:>14} / {:>14}".format(
            s["driver"], money(s["total_at_half"]), money(s["total_at_double"])))
    print("  Defaults standing in for data: {}".format(imp["defaults_used"]))

    head(2, "What the policy pays (example:policy)")
    pol = call("apply_policy_terms", {"policy": "example:policy",
                                      "use_last_impact": True})
    print("  Gross loss       {:>14}".format(money(pol["gross_loss"])))
    print("  Insurer pays     {:>14}  ({:.0%})".format(
        money(pol["insurer_pays"]), pol["share_insured"]))
    print("  Insured keeps    {:>14}".format(money(pol["insured_retains"])))
    for k, v in pol["retained_breakdown"].items():
        if v:
            print("    {:<22} {:>14}".format(k.replace("_", " "), money(v)))
    sf = call("apply_policy_terms", {"policy": "example:policy",
                                     "use_last_impact": True,
                                     "event_flags": {"state_backed": True}})
    print("  Same event attributed to a state actor: insurer pays {}".format(
        money(sf["insurer_pays"])))

    head(3, "Loss model for the policy layer")
    fit = call("fit_severity", {"median": 150000, "p95": 2000000})
    print("  Severity: lognormal fitted to median 150,000 and p95 2,000,000 "
          "-> mean {}".format(money(fit["implied"]["mean"])))
    mod = call("run_loss_model", {
        "frequency": {"dist": "negbin", "mean": 0.06, "dispersion": 3},
        "severity": {"median": 150000, "p95": 2000000},
        "terms": {"retention": 100000, "occurrence_limit": 5000000,
                  "aggregate_limit": 5000000},
        "n_sims": args.sims})
    print("  Expected insured loss {:>12}   std dev {:>12}".format(
        money(mod["expected_insured_loss"]), money(mod["std_dev"])))
    print("  1-in-100 annual loss  {:>12}   TVaR 99 {:>12}".format(
        money(mod["aggregate_exceedance"]["1_in_100"]),
        money(mod["tvar"]["tvar_99"])))
    for c in mod["checks"]:
        print("  check: " + c)

    head(4, "From expected loss to an indicative price")
    pr = call("indicative_price", {"use_last_model": True})
    b = pr["build_up"]
    for k in ("expected_loss", "claims_expense", "risk_load",
              "variable_expense", "profit"):
        print("  {:<18} {:>12}".format(k.replace("_", " "), money(b[k])))
    print("  {:<18} {:>12}   expected loss ratio {:.0%}, rate on line {:.2%}"
          .format("technical premium", money(pr["technical_premium"]),
                  pr["expected_loss_ratio"], pr["rate_on_line"]))
    print("  Premium by risk load: " + ", ".join(
        "{} {}".format(k, money(v)) for k, v in pr["premium_by_risk_load"].items()))

    head(5, "Rating plan, rate filing review and rate indication")
    ra = call("rate_account", {"plan": "example:rating_plan",
                               "account": "example:account"})
    for s in ra["worksheet"]:
        print("  {:<24} {:>8} {:>12}  {}".format(
            s["step"], "" if s["factor"] is None else "x{:.3f}".format(
                s["factor"]), money(s["premium"]), s["detail"]))
    print("  Filed-plan premium {} for this account, against the model's "
          "technical premium {} (section 4).".format(
              money(ra["premium"]), money(pr["technical_premium"])))
    print("  At the filed premium the modelled expected loss ratio is {:.0%}: "
          "supporting the plan's factors\n  with a loss model like this one is "
          "the job of the actuarial memorandum.".format(
              mod["expected_insured_loss"] / ra["premium"]))
    rv = call("review_rate_filing", {"filing": "example:filing_draft_with_issues"})
    print("\n  Draft filing review: {} errors, {} warnings".format(
        rv["counts"]["error"], rv["counts"]["warning"]))
    for f in rv["findings"]:
        print("    [{}] {}: {}".format(f["severity"], f["area"], f["finding"]))
    ind = call("indicate_rate_change", {
        "premium_at_current_rates": 10000000, "ultimate_loss_and_lae": 6200000,
        "trend_rate": 0.07, "trend_years": 2, "claim_count": 300,
        "complement_change": 0.05})
    print("\n  Rate indication:")
    for s in ind["steps"]:
        print("    " + s)

    head(6, "Accumulation from shared technology (example:portfolio)")
    cr = call("portfolio_concentration", {"portfolio": "example:portfolio"})
    print("  {} insureds, total limit {}".format(cr["insureds"],
                                                 money(cr["total_limit"])))
    for flag in cr["concentrations_over_threshold"]:
        print("  concentration: " + flag)
    sc = call("accumulation_scenario", {"portfolio": "example:portfolio",
                                        "scenario": "example:scenario_cloud_outage"})
    print("  Scenario: CloudA region-1 down 24h -> {} dependants, insured "
          "loss {} ({:.1%} of portfolio limit)".format(
              sc["dependants"], money(sc["insured_loss_if_all_hit"]),
              sc["insured_loss_if_all_hit_share_of_portfolio_limit"]))
    print("    outcomes: " + ", ".join("{} {}".format(v, k) for k, v in
                                       sc["outcome_counts"].items()))
    sc72 = call("accumulation_scenario", {"portfolio": "example:portfolio",
                                          "scenario": dict(json.load(open(
                                              os.path.join(EXAMPLES_DIR,
                                                           "scenario_cloud_outage.json"))),
                                              outage_hours=72)})
    print("  Same outage for 72h -> insured loss {} ({:.1%} of portfolio "
          "limit)".format(money(sc72["insured_loss_if_all_hit"]),
                          sc72["insured_loss_if_all_hit_share_of_portfolio_limit"]))
    print("    outcomes: " + ", ".join("{} {}".format(v, k) for k, v in
                                       sc72["outcome_counts"].items()))
    sim = call("simulate_portfolio_accumulation", {
        "portfolio": "example:portfolio",
        "systemic_events": "example:systemic_events",
        "n_sims": max(5000, args.sims // 5)})
    c, i = sim["correlated"], sim["independent_baseline"]
    print("  {:<16} {:>14} {:>14}".format("", "shared events", "independent"))
    for k in ("mean", "1_in_100", "1_in_200", "tvar_99"):
        print("  {:<16} {:>14} {:>14}".format(k, money(c[k]), money(i[k])))
    print("  Tail ratio at 1-in-200: {}x".format(sim["tail_ratio_1_in_200"]))
    print("  " + sim["checks"][0])

    head(7, "How AI changes this insured's exposure (example:ai_profile)")
    ai = call("ai_risk_review", {"profile": "example:ai_profile"})
    for e in ai["exposures"]:
        print("  {:<8} {}".format(e["level"], e["exposure"]))

    head(8, "Using AI with checks: auditing a draft answer")
    draft = ("The technical premium is {} and the expected loss is {}; the "
             "1-in-200 portfolio loss is 9.9m.".format(
                 money(pr["technical_premium"]),
                 money(mod["expected_insured_loss"])))
    print("  Draft: " + draft)
    aud = call("verify_answer_figures", {"draft": draft})
    print("  Traced {} of {} figures; not traced: {}".format(
        aud["traced_to_tools_or_user"], aud["figures_checked"],
        ", ".join(u["figure"] for u in aud["unverified"]) or "none"))
    print("\nAll figures above are computed by the tools from illustrative "
          "inputs. `python -m cyber_analyst learn` lists the topic briefs.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cyber_analyst",
                                 description="Cyber insurance analyst agent "
                                             "and tools.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def agent_opts(p):
        p.add_argument("--model", default=None)
        p.add_argument("--max-turns", type=int, default=20)
        p.add_argument("--thinking", choices=["off", "adaptive"], default="off")
        p.add_argument("--attach", action="append", metavar="NAME=PATH",
                       help="JSON file the agent can use as 'attached:NAME'")
        p.add_argument("--no-mask", action="store_true",
                       help="send personal data unmasked")
        p.add_argument("--log-dir", default="cyber_analyst_runs",
                       help="where the audit log of each answer is written")

    p = sub.add_parser("ask", help="ask the agent one question")
    p.add_argument("question")
    agent_opts(p)
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("chat", help="interactive session with the agent")
    agent_opts(p)
    p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("tools", help="list the tools")
    p.add_argument("--schema", metavar="NAME", help="show one tool's input")
    p.set_defaults(fn=cmd_tools)
    p = sub.add_parser("tool", help="run one tool on JSON input")
    p.add_argument("name")
    p.add_argument("--input", help="JSON object")
    p.add_argument("--input-file")
    p.add_argument("--attach", action="append", metavar="NAME=PATH")
    p.add_argument("--log", help="JSONL file of calls, for use_last_* and verify")
    p.set_defaults(fn=cmd_tool)
    p = sub.add_parser("verify", help="trace a draft's figures to tool outputs")
    p.add_argument("--draft-file", required=True)
    p.add_argument("--log", help="JSONL tool log written by `tool --log`")
    p.add_argument("--question", help="the question asked, as a source")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("learn", help="topic briefs")
    p.add_argument("topic", nargs="?")
    p.set_defaults(fn=cmd_learn)
    sub.add_parser("examples", help="list bundled examples").set_defaults(
        fn=cmd_examples)
    p = sub.add_parser("demo", help="walk through every topic offline")
    p.add_argument("--sims", type=int, default=400000)
    p.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    if getattr(args, "model", "unset") is None:
        from .agent import DEFAULT_MODEL
        args.model = DEFAULT_MODEL
    try:
        args.fn(args)
    except BrokenPipeError:   # output piped into head or similar
        sys.stderr.close()


if __name__ == "__main__":
    main()
