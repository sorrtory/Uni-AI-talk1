import argparse
import json
from decimal import Decimal
from itertools import product
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from openai import APIConnectionError, APIStatusError, APITimeoutError

from answer import ModelCallStopped, answer_question
from llm import AllTokens
from results import append_result
from scenarios.search_and_markdown import SCENARIO as SEARCH_AND_MARKDOWN
from scenarios.search_and_sql import SCENARIO as SEARCH_AND_SQL
from scenarios.sql_only import SCENARIO as SQL_ONLY


_DATA = Path(__file__).with_name("data")
_SCENARIOS = {scenario.id: scenario for scenario in (SEARCH_AND_SQL, SEARCH_AND_MARKDOWN, SQL_ONLY)}


class Budget:
    def __init__(self, client: AllTokens, limit: Decimal, *, retries: int = 0) -> None:
        self.client = client
        self.limit = limit
        self.spent = Decimal(0)
        self.stop_reason = None
        self.lock = Lock()
        self.retries = retries
        self.retry_after = 0.0

    def _wait_before_request(self):
        while True:
            with self.lock:
                reason = self.stop_reason
                delay = self.retry_after - monotonic()
            if reason:
                raise ModelCallStopped(reason)
            if delay <= 0:
                return
            sleep(min(delay, 30))

    def complete(self, messages, *, tools, max_tokens):
        for attempt in range(self.retries + 1):
            self._wait_before_request()
            try:
                response = self.client.complete(messages, tools=tools, max_tokens=max_tokens)
                break
            except (APIStatusError, APIConnectionError) as failure:
                status = failure.status_code if isinstance(failure, APIStatusError) else None
                retryable = status in (429, 500, 502, 503, 504) or isinstance(failure, APIConnectionError)
                if retryable and attempt < self.retries:
                    retry_after = failure.response.headers.get("retry-after", "") if status else ""
                    delay = max(10 * 2**attempt, int(retry_after) if retry_after.isdigit() else 0)
                    with self.lock:
                        self.retry_after = max(self.retry_after, monotonic() + min(delay, 120))
                    continue
                if status:
                    self.stop_reason = f"AllTokens HTTP {status}"
                elif isinstance(failure, APITimeoutError):
                    self.stop_reason = "AllTokens response timed out"
                else:
                    self.stop_reason = "AllTokens connection failed"
                raise ModelCallStopped(self.stop_reason) from None

        cost = getattr(response.usage, "cost", None) if response.usage else None
        if not isinstance(cost, (int, float, str)):
            self.stop_reason = "AllTokens did not report the request cost"
            return response
        try:
            charge = Decimal(str(cost))
        except ArithmeticError:
            self.stop_reason = "AllTokens returned an invalid request cost"
            return response
        if not charge.is_finite() or charge < 0:
            self.stop_reason = "AllTokens returned an invalid request cost"
            return response
        with self.lock:
            self.spent += charge
            if self.spent >= self.limit:
                self.stop_reason = f"Spending threshold reached ({self.spent:.6f} RUB)"
        return response


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one HybridQA split and save each response.")
    parser.add_argument("--split", choices=("pilot", "evaluation"), required=True)
    parser.add_argument("--budget-rub", type=Decimal, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question-id", action="append", help="Run only these IDs from the selected split")
    parser.add_argument("--scenario", choices=(*_SCENARIOS, "D"), action="append", help="Run only these scenarios (default: A, B, C)")
    parser.add_argument("--tablerag-db", type=Path, default=_DATA / "hybridqa.sqlite", help="SQLite index for scenario D")
    parser.add_argument("--max-tokens", type=int, help="Optional output token limit per API call")
    args = parser.parse_args()
    if not args.budget_rub.is_finite() or args.budget_rub <= 0:
        parser.error("--budget-rub must be a positive finite number")
    if args.output.exists():
        parser.error("--output must refer to a new file")
    if args.max_tokens is not None and args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")

    cases = json.loads((_DATA / "questions.json").read_text(encoding="utf-8"))[args.split]
    if args.question_id:
        requested = set(args.question_id)
        if not requested <= {case["question_id"] for case in cases}:
            parser.error("--question-id must belong to the selected split")
        cases = [case for case in cases if case["question_id"] in requested]
    selected = args.scenario or _SCENARIOS
    scenario_ids = [scenario for scenario in (*_SCENARIOS, "D") if scenario in selected]
    tablerag_index = None
    if "D" in scenario_ids:
        if not args.tablerag_db.is_file():
            parser.error("Build the TableRAG database with tablerag_data.py before running scenario D")
        try:
            from tablerag import answer_tablerag
            from tablerag_data import TableRagIndex
        except ModuleNotFoundError as failure:
            parser.error(f"Install the tablerag extra with uv sync --locked --extra tablerag ({failure})")
        tablerag_index = TableRagIndex.load(args.tablerag_db)
    evidence = {}
    if any(scenario in _SCENARIOS for scenario in scenario_ids):
        evidence = json.loads((_DATA / "evidence.json").read_text(encoding="utf-8"))
    client = AllTokens()
    budget = Budget(client, args.budget_rub)
    total = len(cases) * len(scenario_ids)
    for count, (case, scenario_id) in enumerate(product(cases, scenario_ids), start=1):
        if scenario_id == "D":
            result = answer_tablerag(case, tablerag_index, client.model, budget.complete, max_tokens=args.max_tokens)
        else:
            result = answer_question(
                case, evidence[case["table_id"]], _SCENARIOS[scenario_id],
                client.model, budget.complete, max_tokens=args.max_tokens,
            )
        append_result(args.output, result)
        status = result.error or "answer recorded"
        print(f"{count}/{total} {case['question_id']} {scenario_id}: {status}; {budget.spent:.6f} RUB", flush=True)
        if budget.stop_reason:
            raise SystemExit(budget.stop_reason)


if __name__ == "__main__":
    main()
