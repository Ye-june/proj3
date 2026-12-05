"""Test Harbor's answers against known questions (story 9).

``data/eval_questions.json`` lists questions with what a correct answer looks
like. For each one, :func:`evaluate` asks Harbor through the same
``answer_question`` the chat uses, so it tests whatever is configured (keyword
retrieval, a language model, or the team's retrieval service), and checks:

* source   - the first source is the expected document ("gap" = Harbor said it has no live source)
* intent   - the detected question type (story 8)
* language - the answer language (custom story 2)
* includes - phrases the answer must contain
* excludes - phrases it must not contain (invented details, the wrong language)

Phrases are compared ignoring case, accents and punctuation. A question passes
only if every check it lists passes. Response time is recorded too.

Run it::

    python -m chat.evaluate              # table of results
    python -m chat.evaluate --min 0.8    # also exit 1 if accuracy is below 80%
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

from chat.policy import normalize_for_match
from chat.responder import answer_question

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"


def load_cases(path: Path = DEFAULT_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not all(isinstance(c, dict) and c.get("question") for c in cases):
        raise ValueError(f'{path}: expected {{"questions": [{{"question": ...}}, ...]}}')
    return cases


def check_case(case: dict) -> dict:
    """Ask one known question and report which expectations failed."""
    started = perf_counter()
    try:
        result = answer_question(case["question"])
    except Exception as exc:  # a crash is a failed case, not a crashed test run
        return _row(case, (perf_counter() - started) * 1000, None, [f"error: {exc}"])
    elapsed_ms = (perf_counter() - started) * 1000

    failures = []
    sources = result.get("sources") or [{}]
    got_source = str(sources[0].get("id", ""))
    want = case.get("source")
    if want and not (got_source == want or got_source.startswith(want + "-")):
        failures.append(f"source: expected {want}, got {got_source or 'none'}")
    for field in ("intent", "language"):
        if case.get(field) and result.get(field) != case[field]:
            failures.append(f"{field}: expected {case[field]}, got {result.get(field)}")
    reply = normalize_for_match(result.get("reply", ""))
    for phrase in case.get("includes", []):
        if normalize_for_match(phrase) not in reply:
            failures.append(f'missing "{phrase}"')
    for phrase in case.get("excludes", []):
        if normalize_for_match(phrase) in reply:
            failures.append(f'should not say "{phrase}"')
    return _row(case, elapsed_ms, result, failures)


def _row(case: dict, elapsed_ms: float, result: dict | None, failures: list[str]) -> dict:
    result = result or {}
    return {
        "question": case["question"],
        "passed": not failures,
        "failures": failures,
        "note": case.get("note", ""),
        "source": str(((result.get("sources") or [{}])[0]).get("id", "")),
        "intent": result.get("intent", ""),
        "mode": result.get("mode", ""),
        "ms": round(elapsed_ms, 1),
    }


def evaluate(cases: list[dict] | None = None) -> dict:
    """Run every known question. Returns totals and one row per question."""
    rows = [check_case(case) for case in (load_cases() if cases is None else cases)]
    passed = sum(row["passed"] for row in rows)
    return {
        "total": len(rows),
        "passed": passed,
        "accuracy": passed / len(rows) if rows else 0.0,
        "avg_ms": round(sum(row["ms"] for row in rows) / len(rows), 1) if rows else 0.0,
        "rows": rows,
    }


def _main(argv: list[str]) -> int:
    minimum = None
    if argv[:1] == ["--min"] and len(argv) == 2:
        minimum = float(argv[1])
    elif argv:
        print("Usage: python -m chat.evaluate [--min 0.8]")
        return 2
    report = evaluate()
    for row in report["rows"]:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"{mark}  {row['ms']:7.1f} ms  {row['question']}")
        for failure in row["failures"]:
            print(f"        - {failure}")
        if row["note"] and not row["passed"]:
            print(f"        note: {row['note']}")
    print(
        f"\n{report['passed']}/{report['total']} passed "
        f"({report['accuracy']:.0%} accuracy), average {report['avg_ms']} ms"
    )
    if minimum is not None and report["accuracy"] < minimum:
        print(f"Accuracy is below the required {minimum:.0%}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(_main(sys.argv[1:]))
