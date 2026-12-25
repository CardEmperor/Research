"""The cyber insurance analyst agent: Claude with the analysis tools.

The model plans, calls tools and explains; the tools do every calculation.
Around the model the program adds what it cannot be trusted to do itself:

- masking personal data before a question is sent;
- an audit log of every tool call;
- a verification footer, computed by the program after the model answers,
  that traces each figure to a tool output or the user's words and lists the
  assumptions and warnings the tools raised.

Requires the `anthropic` package and an ANTHROPIC_API_KEY. Without a key,
every tool is still available directly from the command line.
"""

import datetime
import json
import os

from . import checks
from .tools import ToolContext, run_tool, tool_schemas

DEFAULT_MODEL = os.environ.get("CYBER_ANALYST_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """\
You are a cyber insurance analyst and teacher. You help underwriters, \
actuaries, brokers and students to understand cyber coverage and policy \
terms, estimate the financial impact of cyber events, build loss models and \
connect expected loss to an indicative price, understand and review cyber \
rate filings, assess accumulation from shared technology across a portfolio, \
and understand how AI changes cyber risk.

Working rules - these are not optional:

1. Every number you state must come from a tool result or from the user. \
Never do arithmetic in your head, never recall statistics from memory, and \
never estimate a figure the tools did not produce. If you need a derived \
figure (a difference, a ratio, a total), get it from a tool or leave it out.
2. Pass results between steps with the tools' own links instead of copying \
numbers: indicative_price(use_last_model=true) after run_loss_model, and \
apply_policy_terms(use_last_impact=true) after estimate_event_impact.
3. Say what was assumed. The tools list the defaults that stood in for \
missing data; name the ones that matter and ask for the real values when \
they would change the answer materially.
4. Keep ground-up loss, insured loss and the insured's retained loss \
distinct, and say which one each figure is.
5. An indicative price is not a quote, and a coverage view is not a \
coverage determination: both need review by an underwriter, actuary or \
claims professional, and the actual policy wording decides coverage.
6. Do not give legal advice on disputes, sanctions or regulatory \
obligations; say what to check and with whom.
7. If asked for market statistics, loss trends or citations, say that you do \
not have a verified source in your tools unless the user supplied one. Never \
invent a source.
8. Before you give a final answer that contains figures, call \
verify_answer_figures on your draft and fix anything it reports.
9. When teaching, start from explain_topic so explanations are consistent, \
then work an example with the tools if that helps.

Inputs: large documents can be passed to tools as 'example:<name>' (bundled \
examples: event_ransomware, policy, rating_plan, account, \
filing_draft_with_issues, portfolio, scenario_cloud_outage, systemic_events, \
ai_profile) or 'attached:<name>' for files the user attached.

Write for a professional reader: lead with the answer, show the figures \
that matter with what they mean, then the assumptions and what would change \
the result. Use short sections and tables where they help.\
"""


class AgentResult(object):
    def __init__(self, answer, verification, tool_calls, log_path, stop_reason,
                 pii_masked):
        self.answer = answer
        self.verification = verification
        self.tool_calls = tool_calls
        self.log_path = log_path
        self.stop_reason = stop_reason
        self.pii_masked = pii_masked

    def text(self):
        out = self.answer
        if self.pii_masked:
            out = ("[Personal data was masked before sending: {}]\n\n".format(
                ", ".join(sorted(set(k for k, _ in self.pii_masked)))) + out)
        return out + "\n" + checks.format_report(self.verification)


class CyberAnalystAgent(object):
    def __init__(self, client=None, model=DEFAULT_MODEL, max_turns=20,
                 max_tokens=8000, thinking=None, attachments=None,
                 mask_pii=True, log_dir=None):
        if client is None:
            import anthropic  # imported here so the tools work without it
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.mask_pii = mask_pii
        self.log_dir = log_dir
        self.ctx = ToolContext(attachments)
        self.messages = []

    def ask(self, question):
        """One user turn: runs tools until the model answers."""
        masked = []
        if self.mask_pii:
            question, masked = checks.redact_pii(question)
        self.ctx.user_texts.append(question)
        self.messages.append({"role": "user", "content": question})
        start = len(self.ctx.log)
        answer, stop = "", None
        kwargs = {}
        if self.thinking:
            kwargs["thinking"] = self.thinking

        for _ in range(self.max_turns):
            resp = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT, tools=tool_schemas(),
                messages=self.messages, **kwargs)
            stop = resp.stop_reason
            self.messages.append({"role": "assistant", "content": resp.content})
            if stop != "tool_use":
                answer = "".join(getattr(b, "text", "") for b in resp.content
                                 if getattr(b, "type", None) == "text")
                break
            results = []
            for block in resp.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                out, is_error = run_tool(block.name, block.input, self.ctx)
                res = {"type": "tool_result", "tool_use_id": block.id,
                       "content": out}
                if is_error:
                    res["is_error"] = True
                results.append(res)
            self.messages.append({"role": "user", "content": results})
        else:
            answer = ("[Stopped after {} model turns without a final answer.]"
                      .format(self.max_turns))
            stop = "turn_limit"
        if stop == "max_tokens":
            answer += "\n\n[The answer was cut off at the token limit.]"

        calls = self.ctx.log[start:]
        rep = checks.verification_report(answer, self.ctx.log,
                                         self.ctx.user_texts, turn_log=calls)
        result = AgentResult(answer, rep, calls, None, stop, masked)
        if self.log_dir:
            result.log_path = self._write_log(question, result)
        return result

    def _write_log(self, question, result):
        os.makedirs(self.log_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = os.path.join(self.log_dir, "run-{}.json".format(stamp))
        with open(path, "w") as fh:
            json.dump({"time": stamp, "model": self.model,
                       "question_as_sent": question,
                       "tool_calls": result.tool_calls,
                       "answer": result.answer,
                       "verification": result.verification,
                       "stop_reason": result.stop_reason}, fh, indent=1,
                      default=str)
        return path
