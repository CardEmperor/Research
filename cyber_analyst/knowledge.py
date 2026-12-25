"""Curriculum notes the agent teaches from.

Each topic is a short, structured brief: what it is, the points an analyst
must know, and the mistakes that are easy to make. The agent retrieves these
through the explain_topic tool so its explanations stay consistent, and the
CLI's `learn` command prints them for reading without the agent.

Figures are deliberately absent. Cyber loss statistics move quickly and vary
by source; an analyst should quote them from a named, dated source, not from
a teaching note.
"""

TOPICS = {
    "coverage": {
        "title": "What a cyber policy covers",
        "summary": (
            "A standalone cyber policy bundles first-party covers (the "
            "insured's own costs and lost income) with third-party covers "
            "(claims and regulatory actions against the insured), usually "
            "under one aggregate limit with sublimits for particular "
            "sections."
        ),
        "key_points": [
            "First party - incident response: breach counsel, forensics, "
            "crisis communications, notification and call centres, credit or "
            "identity monitoring. Often provided through a panel of "
            "pre-approved vendors.",
            "First party - business interruption (BI): lost net profit plus "
            "continuing operating expenses while systems are down, after a "
            "waiting period measured in hours. 'Security failure' BI is "
            "triggered by an attack; 'system failure' BI, where offered, by a "
            "non-malicious outage such as a bad update.",
            "First party - dependent (contingent) BI: the same loss when a "
            "supplier's or service provider's systems fail. Often narrower, "
            "sublimited, or limited to named providers - and the main channel "
            "for cloud and software accumulation.",
            "First party - data restoration, cyber extortion (ransom, "
            "negotiators) and, often sublimited, funds transfer fraud or "
            "social engineering. Betterment (upgrading systems beyond their "
            "pre-loss state) is usually excluded or offered as an option.",
            "Third party - network security and privacy liability: claims "
            "from customers, partners or employees whose data was exposed or "
            "who were harmed by malware passed on from the insured.",
            "Third party - regulatory defence and penalties (fines only where "
            "insurable by law), payment card (PCI) fines and assessments, and "
            "media liability for content the insured publishes.",
            "Silent versus affirmative cyber: cyber losses can also hit "
            "property, liability or crime policies that neither cover nor "
            "exclude cyber explicitly. Markets such as Lloyd's have required "
            "policies to state clearly whether cyber is covered.",
        ],
        "pitfalls": [
            "Assuming every cost of an incident is insured - reputational "
            "damage, lost future customers and security upgrades usually are "
            "not.",
            "Reading BI cover without its waiting period, period of "
            "restoration and income definition - together they decide most "
            "BI claims.",
            "Treating a cloud outage as covered BI when the wording only "
            "triggers on a security failure of the insured's own systems.",
        ],
        "related_tools": ["apply_policy_terms", "estimate_event_impact"],
    },
    "policy_terms": {
        "title": "Policy terms that change the answer",
        "summary": (
            "Limits, retentions, waiting periods, coinsurance, exclusions and "
            "the claims trigger decide how much of a loss the insurer pays. "
            "Two policies with the same headline limit can pay very "
            "different amounts on the same event."
        ),
        "key_points": [
            "Aggregate limit: the most paid in the policy period across all "
            "sections. Sublimits cap individual sections inside it and do not "
            "add to it.",
            "Retention (deductible): the insured pays the first part of each "
            "claim. Many cyber policies apply one retention per claim across "
            "sections; BI usually adds a time retention (the waiting period).",
            "Waiting period: BI is paid only for the hours beyond it. An 8- or "
            "12-hour waiting period removes short outages entirely.",
            "Coinsurance: the insured keeps a share of a section's loss - some "
            "markets introduced it for ransomware to keep the insured's "
            "incentives aligned.",
            "Claims-made and reported: cover responds to claims first made, "
            "and reported, in the policy period; a retroactive date limits how "
            "far back the underlying incident may lie.",
            "War and state-backed attack exclusions (for example the LMA "
            "5564-5567 model clauses), infrastructure exclusions (power, "
            "telecoms, internet backbone) and the definition of 'computer "
            "system' (whether it includes cloud or outsourced systems) are "
            "where coverage disputes concentrate.",
            "Panel vendor, consent and notice conditions: using off-panel "
            "vendors or settling without consent can reduce what is paid.",
        ],
        "pitfalls": [
            "Applying the retention to each section separately when the "
            "wording applies it once per claim, or the reverse.",
            "Forgetting that sublimits erode the aggregate limit.",
            "Treating attribution as settled: whether an attack was "
            "state-backed may be disputed for years (the NotPetya war "
            "exclusion litigation is the standard example).",
        ],
        "related_tools": ["apply_policy_terms"],
    },
    "pricing_challenges": {
        "title": "Why cyber risk is hard to price",
        "summary": (
            "Cyber pricing combines a short, fast-changing loss history with "
            "heavy tails, an adversary who adapts, and correlation across "
            "insureds that ordinary diversification does not remove."
        ),
        "key_points": [
            "Thin and non-stationary data: a few years of claims, gathered "
            "while attack methods, ransom economics, regulation and controls "
            "all changed. Old experience needs heavy adjustment before it "
            "says anything about next year.",
            "Heavy tails: a few very large losses dominate the mean, so "
            "average costs from small samples are unstable and percentiles "
            "matter more than averages.",
            "An adaptive adversary: attackers respond to defences and to "
            "insurance itself (for example by researching victims' cover), so "
            "risk is not a fixed natural process.",
            "Accumulation: shared technology (cloud, software, managed service "
            "providers) means one event can hit many insureds at once, so "
            "portfolio risk is far above the sum of independent risks.",
            "Underwriting information is uneven: questionnaires, outside-in "
            "scans and control attestations (MFA, EDR, backups, patching) "
            "measure different things, and none is a loss history.",
            "Wording divergence and silent cyber make the same event pay "
            "differently across policies and lines.",
            "Model disagreement: vendor catastrophe models and scenarios can "
            "differ widely for the same portfolio; the spread is information "
            "about uncertainty.",
        ],
        "pitfalls": [
            "Pricing from a market average loss cost without adjusting for "
            "size, industry, controls and terms.",
            "Pricing each risk in isolation and ignoring its contribution to "
            "portfolio accumulation.",
            "Reading a quiet year as evidence that risk fell.",
        ],
        "related_tools": ["run_loss_model", "indicative_price",
                          "simulate_portfolio_accumulation"],
    },
    "financial_impact": {
        "title": "Estimating the financial impact of a cyber event",
        "summary": (
            "Build the cost bottom-up from its components, keep each "
            "component's formula and assumptions visible, then separate what "
            "the policy would pay from what the insured keeps."
        ),
        "key_points": [
            "Response costs: forensics, breach counsel, crisis "
            "communications - largely fixed per incident, rising with "
            "complexity.",
            "Records-driven costs: notification, call centre, credit "
            "monitoring (cost x enrolment rate) and third-party claims scale "
            "with the number of affected people.",
            "Business interruption: lost revenue per hour x share of revenue "
            "affected x hours down x contribution margin, less revenue "
            "recovered later, plus extra expense to keep operating.",
            "Extortion and restoration: ransom (if paid and legal - "
            "sanctions rules can prohibit payment), negotiators, rebuilding "
            "and restoring data.",
            "Regulatory: defence costs plus fines where applicable. Statutory "
            "maxima (for example GDPR's higher of 4% of worldwide turnover or "
            "EUR 20m) are caps, not estimates.",
            "Indirect and usually uninsured: lost customers, reputational "
            "harm, higher future financing or insurance costs, security "
            "upgrades.",
            "Show a range: the drivers (hours down, records, margin) are "
            "uncertain, so report which ones move the total most.",
        ],
        "pitfalls": [
            "Using revenue rather than lost profit for BI.",
            "Counting a regulatory maximum as an expected fine.",
            "Presenting one number without the assumptions behind it.",
        ],
        "related_tools": ["estimate_event_impact", "apply_policy_terms"],
    },
    "loss_modelling": {
        "title": "From a loss model to an indicative price",
        "summary": (
            "Model how often claims happen (frequency) and how big they are "
            "(severity), apply the policy layer, simulate many years, and "
            "price from the expected insured loss plus loads for expenses, "
            "profit and risk."
        ),
        "key_points": [
            "Frequency: claims per year, Poisson for a single risk or "
            "negative binomial when the rate itself is uncertain.",
            "Severity: heavy-tailed - lognormal for the body, Pareto for the "
            "tail. Fit it to a median and a high percentile you can defend, "
            "not to a mean alone.",
            "Layer: the insurer pays min(max(loss - retention, 0), limit) per "
            "claim, and the year's total is capped by the aggregate limit.",
            "Outputs: expected annual insured loss (the pure premium), its "
            "standard deviation, percentiles, tail value at risk (TVaR) and "
            "exceedance probabilities by return period.",
            "Price: technical premium = (expected loss x (1 + claims expense "
            "ratio) + risk load + fixed expense) / (1 - variable expense ratio "
            "- profit margin). The risk load is either a multiple of the "
            "standard deviation or the cost of holding capital against the "
            "tail.",
            "Check the simulation against the closed-form layer expectation "
            "where one exists, and report the simulation error.",
        ],
        "pitfalls": [
            "Pricing at expected loss with no risk load on a heavy-tailed "
            "line.",
            "Fitting severity to a mean that a few large losses dominate.",
            "Forgetting parameter uncertainty: the inputs are estimates too - "
            "run the model across plausible values.",
        ],
        "related_tools": ["fit_severity", "run_loss_model",
                          "indicative_price"],
    },
    "rate_filing": {
        "title": "How a cyber rate filing is structured",
        "summary": (
            "In the US, admitted insurers file rates, rules and forms with "
            "each state's insurance department, usually through SERFF. A rate "
            "filing explains the rating plan and the actuarial support for "
            "it; policy wording goes in a separate form filing. Requirements "
            "differ by state and regime (prior approval, file-and-use, "
            "use-and-file), and some large commercial risks are exempt. "
            "Markets such as Lloyd's and the UK do not file rates with a "
            "regulator in this way."
        ),
        "key_points": [
            "General information and transmittal: company, line and "
            "sub-line, filing type (new programme or revision), effective "
            "dates, states, overall rate effect.",
            "Explanatory memorandum: what changes and why, and its effect on "
            "policyholders.",
            "Rate and rule manual: eligibility, the rating algorithm, base "
            "rates (often by revenue band), industry or hazard factors, "
            "increased-limit factors, retention credits, optional coverage "
            "factors, schedule rating (bounded credits and debits for "
            "controls such as MFA, EDR and tested backups) and minimum "
            "premium.",
            "Actuarial memorandum: data sources (own experience, advisory "
            "loss costs, reinsurer or vendor data and models where own data "
            "is thin), loss development, trend, credibility and the "
            "complement used, catastrophe or systemic load, expense "
            "provisions, profit and contingencies, indicated versus selected "
            "change. US actuaries work to Actuarial Standards of Practice "
            "such as No. 53 (future costs), 25 (credibility), 29 (expenses) "
            "and 12 (risk classification).",
            "Support for every factor: why the ILFs, retention credits and "
            "schedule rating ranges are what they are.",
            "Rating examples and a distribution of premium changes "
            "(dislocation) so the reviewer can reproduce premiums and see "
            "who is affected.",
        ],
        "pitfalls": [
            "Rating examples that the filed algorithm does not reproduce.",
            "Factors that move the wrong way - a higher limit that costs less "
            "per unit than a lower one would be expected to, or a larger "
            "retention that raises premium.",
            "Schedule rating without a cap or without criteria for each "
            "credit.",
            "Thin own experience used at full weight instead of credibility-"
            "weighted against a stated complement.",
        ],
        "related_tools": ["rate_account", "review_rate_filing",
                          "indicate_rate_change"],
    },
    "accumulation": {
        "title": "Accumulation risk from shared technology",
        "summary": (
            "Insureds that rely on the same cloud region, software, security "
            "product or managed service provider can all suffer losses from "
            "one event. Accumulation analysis maps those dependencies, runs "
            "scenarios against them and measures how much the portfolio "
            "could lose at once."
        ),
        "key_points": [
            "Single points of failure: cloud providers and regions, DNS and "
            "CDN, operating systems, widely deployed software and file-"
            "transfer tools, security agents, managed service providers, "
            "payment and industry platforms.",
            "Malicious and non-malicious events both accumulate: mass "
            "exploitation of a software flaw (MOVEit, 2023), supply-chain "
            "compromise (SolarWinds, 2020; Kaseya, 2021), self-spreading "
            "malware (WannaCry and NotPetya, 2017), a faulty security update "
            "(CrowdStrike, July 2024), or a platform outage that stops "
            "dependent businesses (Change Healthcare and CDK Global, 2024).",
            "Map the footprint: which insureds depend on which providers, "
            "with how much limit, BI exposure and dependent-BI cover.",
            "Deterministic scenarios ('region X is down for 24 hours') give a "
            "clear loss per scenario; stochastic common-shock models give "
            "return-period losses for the whole portfolio.",
            "Compare against an independence assumption: the same expected "
            "loss with no shared events has a much thinner tail. The gap is "
            "the accumulation.",
            "Management levers: aggregate limits per provider or scenario, "
            "waiting periods and sublimits on dependent BI, event definitions "
            "and hours clauses, catastrophe reinsurance, and infrastructure "
            "and war exclusions.",
        ],
        "pitfalls": [
            "Counting insureds instead of limit and BI exposure.",
            "Mapping only the insured's own vendors, not their vendors' "
            "vendors.",
            "Assuming non-malicious outages are excluded everywhere - system "
            "failure and dependent BI covers can respond.",
        ],
        "related_tools": ["portfolio_concentration", "accumulation_scenario",
                          "simulate_portfolio_accumulation"],
    },
    "ai_risk": {
        "title": "How AI is changing cyber risk",
        "summary": (
            "AI changes attacks, defences and the attack surface itself, and "
            "it changes how insurers underwrite and handle claims."
        ),
        "key_points": [
            "Attackers: more convincing phishing at scale, voice and video "
            "deepfakes for payment fraud (a widely reported 2024 case at the "
            "engineering firm Arup involved a deepfake video call), faster "
            "reconnaissance and exploit development, so the time between "
            "disclosure and exploitation shrinks.",
            "Defenders: faster detection and triage, but also over-reliance "
            "on tools that can be wrong or manipulated.",
            "New attack surface: applications built on large language models "
            "can be steered by prompt injection (first in OWASP's Top 10 for "
            "LLM applications), leak data through their tools, or take "
            "harmful actions when given system access; models and training "
            "data have supply chains of their own.",
            "Coverage questions: whether 'computer system' includes AI "
            "models and third-party AI services, how social engineering "
            "sublimits apply to deepfake fraud, and whether AI-generated "
            "content falls under media liability or an IP exclusion.",
            "Insurers' own use of AI: underwriting and claims models bring "
            "model risk, bias and explainability duties - for example the "
            "NAIC's 2023 model bulletin on insurers' use of AI systems, and "
            "the EU AI Act.",
        ],
        "pitfalls": [
            "Treating AI as a new peril rather than a change in the "
            "frequency and severity of existing ones.",
            "Scoring an insured's AI exposure without asking how payments are "
            "verified and what AI systems can act on.",
        ],
        "related_tools": ["ai_risk_review"],
    },
    "ai_checks": {
        "title": "Using AI tools with appropriate checks",
        "summary": (
            "An AI assistant speeds up analysis but can state wrong figures "
            "fluently. Use it to orchestrate and explain, keep the "
            "calculations in deterministic tools, and verify before anything "
            "is relied on."
        ),
        "key_points": [
            "Ground every figure in a calculation you can rerun - this agent "
            "may only quote numbers that came from its tools or from you, "
            "and it audits its own answer for figures it cannot trace.",
            "Keep an audit trail: inputs, tool calls, outputs and the model "
            "version, so a reviewer can reproduce the work.",
            "Check results independently: closed-form against simulation, "
            "price above expected loss, factors moving the right way.",
            "List the assumptions, and say which defaults are standing in for "
            "real data.",
            "Protect data: keep personal and confidential client data out of "
            "prompts unless approved; this agent masks obvious personal data "
            "before sending anything.",
            "Never accept citations or market statistics from a model without "
            "the source in hand.",
            "A human signs off: an indicative price or coverage view from the "
            "agent is input to an underwriter or actuary, not a decision.",
        ],
        "pitfalls": [
            "Pasting a model's arithmetic into a report without rerunning it.",
            "Letting the assistant fill data gaps silently with plausible "
            "defaults.",
        ],
        "related_tools": ["verify_answer_figures"],
    },
}

ORDER = ["coverage", "policy_terms", "pricing_challenges", "financial_impact",
         "loss_modelling", "rate_filing", "accumulation", "ai_risk",
         "ai_checks"]


def explain_topic(topic=None):
    """One topic's brief, or the list of topics when none is given."""
    if not topic:
        return {"topics": [{"topic": k, "title": TOPICS[k]["title"]}
                           for k in ORDER]}
    key = topic.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in TOPICS:
        matches = [k for k in ORDER if key in k or key in TOPICS[k]["title"].lower()]
        if len(matches) != 1:
            return {"error": "unknown topic {!r}".format(topic),
                    "topics": ORDER}
        key = matches[0]
    out = dict(TOPICS[key])
    out["topic"] = key
    return out
