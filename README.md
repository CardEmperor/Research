# Research

# Cyber insurance analyst agent

A Claude agent for the work of a cyber insurance analyst, built on a set of
deterministic, tested tools. The model plans, explains and teaches; the tools
do every calculation; and the program checks each answer before you see it.

## What it covers

| Learning objective | Module | Tools |
|---|---|---|
| Cyber coverage, policy terms, why pricing cyber is hard | `knowledge.py`, `policy.py` | `explain_topic`, `apply_policy_terms` |
| Estimate the financial impact of a cyber event | `impact.py` | `estimate_event_impact` |
| Build a loss model and connect expected loss to a price | `loss_model.py`, `pricing.py` | `fit_severity`, `run_loss_model`, `indicative_price` |
| How a cyber rate filing is structured | `rate_filing.py` | `rate_account`, `review_rate_filing`, `indicate_rate_change` |
| Accumulation from shared technology across a portfolio | `accumulation.py` | `portfolio_concentration`, `accumulation_scenario`, `simulate_portfolio_accumulation` |
| How AI changes cyber risk; using AI with checks | `ai_risk.py`, `checks.py` | `ai_risk_review`, `verify_answer_figures` |

## Start here - no API key needed

From the repository root:

```bash
python -m cyber_analyst demo            # every objective, worked on example data
python -m cyber_analyst learn           # list the topic briefs
python -m cyber_analyst learn accumulation
python -m cyber_analyst tools           # list the tools
python -m cyber_analyst tools --schema run_loss_model
python -m cyber_analyst tool run_loss_model --input '{"frequency": {"mean": 0.06}, "severity": {"median": 150000, "p95": 2000000}, "terms": {"retention": 100000, "occurrence_limit": 5000000}}'
```

Needs Python 3.9 or later and `numpy`. In Windows PowerShell, inline JSON
loses its quotes on the way to Python, so put the input in a file and pass
`--input-file input.json` instead of `--input '...'`.

## The agent

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...            # PowerShell: $env:ANTHROPIC_API_KEY="..."
python -m cyber_analyst ask "A 250m manufacturer is hit by ransomware. What does it cost, what does a 5m policy with a 100k retention pay, and what is an indicative price for that layer?"
python -m cyber_analyst chat
python -m cyber_analyst ask "Where is this portfolio concentrated?" --attach portfolio=my_portfolio.json
```

Options: `--model` (default `claude-opus-5-5`, or set `CYBER_ANALYST_MODEL`),
`--thinking adaptive`, `--max-turns`, `--log-dir` (default
`cyber_analyst_runs/`), `--no-mask`.

Inside Claude Code, the `cyber-insurance-analyst` subagent in
`.claude/agents/` does the same work through the command-line tools, so it
needs no API key of its own.

## How an answer is checked

Each check is done by the program, not the model:

1. **Personal data** in your question (emails, phone numbers, US SSNs,
   payment cards, IBANs) is masked before anything is sent.
2. **Every figure is grounded.** The model is told to state only numbers that
   came from a tool or from you, and to link steps (`use_last_model`,
   `use_last_impact`) rather than copy numbers between them.
3. **Every figure is traced.** After the model answers, each number in the
   answer is matched against the tool outputs and your own words, allowing
   for rounding ("$1.2m" matches 1,234,567). Anything else is flagged as
   *not traced*.
4. **The tools check themselves.** The loss model compares its simulation
   with the closed-form expected loss and reports its own error. The policy
   engine reconciles paid + retained to gross. The accumulation simulation
   confirms its correlated and independent means agree. The price checks it
   exceeds expected loss.
5. **Assumptions are listed.** Every default that stood in for missing data
   appears in the footer.
6. **There is an audit trail.** The question as sent, each tool call with its
   input and output, the answer and the checks go to a JSON log.

The same tracing is available on its own:
`python -m cyber_analyst verify --draft-file answer.md --log calls.jsonl`.

## What it is not

- **Defaults are illustrative placeholders, not market statistics.** That
  covers the impact estimator's cost rates, the pricing expense loads, the
  example rating plan's factors and the example portfolio's event
  probabilities. Replace them with your own data and assumptions.
- **No market data or loss statistics are built in,** and the agent is told
  not to supply any from memory.
- **An indicative price is not a quote, and a coverage view is not a coverage
  decision.** The actual policy wording decides coverage, and regulatory
  requirements for filings differ by jurisdiction.
- **The example portfolio and its providers are fictional.**

## Tests

```bash
python -m pytest cyber_analyst/tests -q
```

Each module is tested against hand-calculated values. The agent loop is
tested with a scripted stand-in for the Claude API, and again through the
real `anthropic` SDK with a mocked network layer.
