"""
FAB v1.1 Public-Set Evaluation Wrapper
=======================================

Runs the vals-ai/finance-agent harness against the 50 public questions
in public.csv and grades the output using a local LLM-as-judge loop with
mode-of-three, producing both per-criterion and per-question pass/fail.

This is a starting scaffold. Expect to iterate on:
    - Judge prompt wording (especially rounding rules)
    - Error handling around agent timeouts and tool failures
    - Parallelism (the sequential version below is slow but simple)
    - Reporting (CSV output is minimal; add JSON/HTML as needed)

Requires (in addition to finance-agent's own deps):
    pip install anthropic pandas python-dotenv

Usage:
    # After cloning vals-ai/finance-agent and setting up its .env:
    python fab_eval_wrapper.py \\
        --csv public.csv \\
        --agent-model anthropic/claude-sonnet-4-6 \\
        --judge-model claude-opus-4-7 \\
        --output-dir runs/sonnet_run_01 \\
        --limit 5   # start small
"""

import argparse
import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from anthropic import Anthropic

# Requires the finance-agent package to be installed:
#   cd finance-agent && uv pip install -e .
try:
    from finance_agent import INSTRUCTIONS_PROMPT, Parameters, get_agent
    from model_library.base import LLMConfig
    from model_library.base.input import TextInput
except ImportError:
    print("ERROR: finance-agent and/or model-library not installed.")
    print("  cd finance-agent && uv pip install -e .")
    raise

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RubricCriterion:
    operator: str   # "correctness" or "contradiction"
    criteria: str

    @classmethod
    def from_dict(cls, d: dict) -> "RubricCriterion":
        return cls(operator=d["operator"], criteria=d["criteria"])


@dataclass
class QuestionRecord:
    question: str
    gold_answer: str
    question_type: str
    expert_minutes: int
    rubric: list[RubricCriterion]

    @classmethod
    def from_csv_row(cls, row: pd.Series) -> "QuestionRecord":
        rubric_raw = json.loads(row["Rubric"])
        return cls(
            question=row["Question"],
            gold_answer=row["Answer"],
            question_type=row["Question Type"],
            expert_minutes=int(row["Expert time (mins)"]),
            rubric=[RubricCriterion.from_dict(r) for r in rubric_raw],
        )


@dataclass
class CriterionResult:
    criterion: RubricCriterion
    votes: list[bool]           # the three mode-of-three votes
    passed: bool                # majority
    justifications: list[str]   # one per vote, for audit

    @property
    def vote_distribution(self) -> str:
        n_pass = sum(self.votes)
        return f"{n_pass}/3 pass"


@dataclass
class QuestionResult:
    question: QuestionRecord
    agent_answer: str
    agent_tool_calls: int
    agent_duration_sec: float
    agent_cost_usd: float | None
    criterion_results: list[CriterionResult]

    @property
    def passed(self) -> bool:
        """Conjunction: every criterion must pass."""
        return all(cr.passed for cr in self.criterion_results)

    @property
    def correctness_pass_rate(self) -> float:
        correctness = [cr for cr in self.criterion_results
                       if cr.criterion.operator == "correctness"]
        if not correctness:
            return 1.0
        return sum(cr.passed for cr in correctness) / len(correctness)


# ---------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are an expert financial analyst grading another \
analyst's answer against a single rubric criterion.

You will be given:
  - The original question
  - The analyst's submitted answer
  - One rubric criterion with an operator

OPERATORS:
  - "correctness": Does the answer contain (or clearly convey) this specific \
fact or claim? Accept paraphrases and reasonable rephrasings. Accept \
differences in rounding where the difference is within one significant figure \
of the precision implied by the criterion (e.g., 22.6% vs 22.64% should pass; \
22% vs 22.6% should fail because precision is lost).
  - "contradiction": Does anything in the answer CONTRADICT the reference text? \
Only flag genuine factual contradictions, not differences in emphasis, style, \
or omissions.

RESPONSE FORMAT:
Return exactly one JSON object with two keys:
  {"pass": true|false, "justification": "<one sentence>"}

Nothing else. No markdown, no code fences, no preamble."""


def grade_criterion_once(
    judge_client: Anthropic,
    judge_model: str,
    question: str,
    answer: str,
    criterion: RubricCriterion,
) -> tuple[bool, str]:
    """Single judge call. Returns (pass_bool, justification)."""
    user_prompt = f"""QUESTION:
{question}

SUBMITTED ANSWER:
{answer}

RUBRIC CRITERION:
Operator: {criterion.operator}
Criterion: {criterion.criteria}

Grade this criterion."""

    response = judge_client.messages.create(
        model=judge_model,
        max_tokens=300,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = response.content[0].text.strip()

    try:
        # Strip any accidental code fences
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        result = json.loads(text)
        return bool(result["pass"]), str(result.get("justification", ""))
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        # Fail closed: if the judge returns malformed output, treat as fail
        # and surface the raw text in the justification for debugging.
        return False, f"[JUDGE PARSE ERROR: {e}] Raw: {text[:200]}"


def grade_criterion_mode3(
    judge_client: Anthropic,
    judge_model: str,
    question: str,
    answer: str,
    criterion: RubricCriterion,
) -> CriterionResult:
    """Mode-of-three grading for a single criterion."""
    votes = []
    justifications = []
    for _ in range(3):
        passed, just = grade_criterion_once(
            judge_client, judge_model, question, answer, criterion
        )
        votes.append(passed)
        justifications.append(just)

    # Majority vote
    passed = Counter(votes).most_common(1)[0][0]

    return CriterionResult(
        criterion=criterion,
        votes=votes,
        passed=passed,
        justifications=justifications,
    )


# ---------------------------------------------------------------------------
# Running the agent
# ---------------------------------------------------------------------------

async def run_agent_on_question(
    agent_model: str,
    question: str,
    question_id: str,
    max_turns: int = 50,
    max_tokens: int = 32000,
    temperature: float = 0.0,
) -> tuple[str, int, float]:
    """
    Invoke the finance-agent harness on a single question.
    Returns (submitted_answer, total_turns, duration_seconds).

    Mirrors how finance_agent.run_agent.run_tests_parallel instantiates the
    agent: Parameters takes model_name + llm_config, the question is wrapped
    in INSTRUCTIONS_PROMPT, and agent.run is awaited with a TextInput.
    """
    start = time.time()

    params = Parameters(
        model_name=agent_model,
        max_turns=max_turns,
        llm_config=LLMConfig(max_tokens=max_tokens, temperature=temperature),
    )
    agent = get_agent(params)
    prompt = INSTRUCTIONS_PROMPT.format(question=question)
    result = await agent.run([TextInput(text=prompt)], question_id=question_id)

    duration = time.time() - start

    answer = result.final_answer or ""
    if not result.success and result.final_error:
        answer = answer or f"[AGENT ERROR: {result.final_error.type}] {result.final_error.message}"

    return answer, result.total_turns, duration


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

async def evaluate(
    csv_path: Path,
    agent_model: str,
    judge_model: str,
    output_dir: Path,
    limit: int | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)

    questions = [QuestionRecord.from_csv_row(row) for _, row in df.iterrows()]
    judge_client = Anthropic()

    results: list[QuestionResult] = []

    for i, q in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] {q.question_type}: {q.question[:80]}...")

        # ---- Run agent ----
        try:
            answer, turns, duration = await run_agent_on_question(
                agent_model, q.question, question_id=f"q{i:03d}"
            )
        except Exception as e:
            print(f"  Agent failed: {e}")
            answer, turns, duration = f"[AGENT ERROR: {e}]", 0, 0.0

        print(f"  Agent done: {turns} turns in {duration:.1f}s")

        # ---- Grade ----
        criterion_results = []
        for j, criterion in enumerate(q.rubric):
            print(f"  Grading criterion {j+1}/{len(q.rubric)} ({criterion.operator})...")
            cr = grade_criterion_mode3(
                judge_client, judge_model, q.question, answer, criterion
            )
            criterion_results.append(cr)

        qr = QuestionResult(
            question=q,
            agent_answer=answer,
            agent_tool_calls=turns,
            agent_duration_sec=duration,
            agent_cost_usd=None,  # wire up if the harness reports it
            criterion_results=criterion_results,
        )
        results.append(qr)

        # Incremental save so a crash doesn't cost you the whole run
        with open(output_dir / f"q{i:03d}.json", "w") as f:
            json.dump(_question_result_to_dict(qr), f, indent=2)

        print(f"  Question score: {'PASS' if qr.passed else 'FAIL'} "
              f"({qr.correctness_pass_rate:.0%} correctness criteria)")

    # ---- Summary ----
    print_summary(results, output_dir)


def _question_result_to_dict(qr: QuestionResult) -> dict:
    """Manually convert because dataclass asdict doesn't handle nested well here."""
    return {
        "question": asdict(qr.question),
        "agent_answer": qr.agent_answer,
        "agent_tool_calls": qr.agent_tool_calls,
        "agent_duration_sec": qr.agent_duration_sec,
        "agent_cost_usd": qr.agent_cost_usd,
        "passed": qr.passed,
        "correctness_pass_rate": qr.correctness_pass_rate,
        "criterion_results": [
            {
                "operator": cr.criterion.operator,
                "criteria": cr.criterion.criteria,
                "votes": cr.votes,
                "passed": cr.passed,
                "vote_distribution": cr.vote_distribution,
                "justifications": cr.justifications,
            }
            for cr in qr.criterion_results
        ],
    }


def print_summary(results: list[QuestionResult], output_dir: Path) -> None:
    total = len(results)
    passed = sum(r.passed for r in results)

    # Per-type breakdown
    by_type: dict[str, list[QuestionResult]] = {}
    for r in results:
        by_type.setdefault(r.question.question_type, []).append(r)

    print("\n" + "=" * 60)
    print(f"HEADLINE ACCURACY: {passed}/{total} = {passed/total:.1%}")
    print("=" * 60)
    print("\nBY QUESTION TYPE:")
    for qtype, rs in sorted(by_type.items()):
        p = sum(r.passed for r in rs)
        print(f"  {qtype:35s} {p}/{len(rs)} = {p/len(rs):.0%}")

    # Per-criterion pass rate (more granular than question-level)
    all_crits = [cr for r in results for cr in r.criterion_results]
    crit_pass = sum(cr.passed for cr in all_crits)
    print(f"\nCRITERION-LEVEL PASS RATE: "
          f"{crit_pass}/{len(all_crits)} = {crit_pass/len(all_crits):.1%}")

    # Save summary
    summary = {
        "total_questions": total,
        "passed": passed,
        "accuracy": passed / total,
        "by_type": {
            qtype: {"n": len(rs), "passed": sum(r.passed for r in rs)}
            for qtype, rs in by_type.items()
        },
        "criterion_pass_rate": crit_pass / len(all_crits),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {output_dir}/summary.json and per-question JSONs")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True,
                        help="Path to public.csv")
    parser.add_argument("--agent-model", required=True,
                        help="e.g. anthropic/claude-sonnet-4-6")
    parser.add_argument("--judge-model", default="claude-opus-4-7",
                        help="Anthropic model name for the judge")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the first N questions (for smoke testing)")
    args = parser.parse_args()

    asyncio.run(
        evaluate(
            csv_path=args.csv,
            agent_model=args.agent_model,
            judge_model=args.judge_model,
            output_dir=args.output_dir,
            limit=args.limit,
        )
    )
