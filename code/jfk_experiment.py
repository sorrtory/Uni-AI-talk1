import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from decimal import Decimal
from itertools import product
from pathlib import Path
from threading import Lock

from answer import answer_with_tools
from evidence import execute_sql
from llm import AllTokens
from prepare_jfk import DATA
from results import append_result
from run import Budget
from tablerag import answer_tablerag
from tablerag_data import TableRagIndex, build_database, embedding_model


_LIMIT = 4
_SQL_MAX_STEPS = 2_000_000
_DATABASE = DATA / "index.sqlite"
_CONTEXT = (
    "The table covers completed JFK departures with recorded departure delays in December 2023. "
    "Carrier is the reporting airline code, Destination is an IATA code, and DepartureDelayMinutes "
    "can be negative for early departures. The search index includes both flight table fragments "
    "and an airport directory. Give a single integer without units on the last line, prefixed with 'Answer: '. "
    "If the evidence is insufficient, answer 'No answer'."
)


def tool(name, description, parameter):
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object", "properties": {parameter: {"type": "string"}},
                "required": [parameter], "additionalProperties": False,
            },
        },
    }


_TOOLS = [
    tool("search", "Retrieve up to three relevant table or airport-directory fragments.", "query"),
    tool("query_table", "Run one read-only SQLite SELECT over the given table.", "sql"),
]


class SharedIndex(TableRagIndex):
    _lock = Lock()

    def search(self, connection, table_id, query, *, kind=None):
        with self._lock:
            return super().search(connection, table_id, query, kind=kind)


def answer_direct(case, index, model, complete):
    calls = Counter()
    table_id = case["table_id"]
    with closing(index.connect()) as connection:
        sql_name, schema = connection.execute(
            "SELECT sql_name, schema_sql FROM table_catalog WHERE table_id = ?", (table_id,)
        ).fetchone()

        def handle(name, raw_arguments):
            if name not in ("search", "query_table"):
                raise ValueError("Tool unavailable")
            parameter = "query" if name == "search" else "sql"
            arguments = json.loads(raw_arguments)
            value = arguments.get(parameter) if isinstance(arguments, dict) else None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{parameter} is required")
            if calls[name] >= _LIMIT:
                raise ValueError(f"{name} limit reached")
            calls[name] += 1
            if name == "search":
                return index.search(connection, table_id, value)
            return execute_sql(connection, value, table=sql_name, max_steps=_SQL_MAX_STEPS)

        context = f"Question: {case['question']}\nSQL table: {sql_name}\nSchema: {schema}"
        return answer_with_tools(
            case["question_id"], "A", context, model, complete, _TOOLS, handle, tool_rounds=2 * _LIMIT,
        )


def run_case(case, scenario, index, client, budget):
    question = {**case, "question": f"{case['question']}\n\n{_CONTEXT}"}
    if scenario == "A":
        return answer_direct(question, index, client.model, budget.complete)
    return answer_tablerag(
        question, index, client.model, budget.complete, iterations=_LIMIT, sql_max_steps=_SQL_MAX_STEPS,
    )


def integer_answer(answer):
    if not answer:
        return None
    content = answer.strip().replace("**", "").replace("`", "")
    last_line = content.splitlines()[-1].strip()
    match = re.fullmatch(r"(?:answer\s*:\s*)?([+-]?\d[\d,]*)[.]?", last_line, re.IGNORECASE)
    return int(match[1].replace(",", "")) if match else None


def score(questions, rows):
    by_id = {q["question_id"]: q for q in questions}
    outcomes = {"A": {}, "D": {}}
    summary = {"A": Counter(), "D": Counter()}
    for row in rows:
        scenario, question_id = row["scenario"], row["question_id"]
        if question_id in outcomes[scenario]:
            raise ValueError(f"Duplicate answer: {scenario} {question_id}")
        case = by_id[question_id]
        exact = integer_answer(row["answer"]) == int(case["reference"])
        outcomes[scenario][question_id] = exact
        label = case["kind"]
        summary[scenario].update({
            "correct": int(exact), "total": 1, "errors": int(row["error"] is not None),
            f"{label}/correct": int(exact), f"{label}/total": 1,
            "multi-hop/correct": int(exact and label != "lookup"),
            "multi-hop/total": int(label != "lookup"),
            "calls": len(row["usage"]),
            "tokens": sum(item.get("total_tokens", 0) for item in row["usage"]),
        })
    shared = outcomes["A"].keys() & outcomes["D"].keys()
    return {
        "scenarios": summary,
        "shared_questions": len(shared),
        "only_A_correct": sum(outcomes["A"][qid] and not outcomes["D"][qid] for qid in shared),
        "only_D_correct": sum(outcomes["D"][qid] and not outcomes["A"][qid] for qid in shared),
    }


def read_journal(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_batch(questions, index, client, budget, directory, split, *, resume=False):
    cases = [case for case in questions if case["split"] == split]
    journal = directory / f"{split}.jsonl"
    if journal.exists() and not resume:
        raise FileExistsError(journal)
    rows = read_journal(journal)
    completed = {(row["question_id"], row["scenario"]) for row in rows}
    pairs = list(product(cases, ("A", "D")))
    expected = {(case["question_id"], scenario) for case, scenario in pairs}
    if (len(completed) != len(rows) or not completed <= expected
            or any(row["model"] != client.model for row in rows)):
        raise ValueError(f"Existing answers do not match {split} questions and model")
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(run_case, case, scenario, index, client, budget)
                   for case, scenario in pairs if (case["question_id"], scenario) not in completed]
        for count, future in enumerate(as_completed(pending), start=len(rows) + 1):
            row = future.result()
            append_result(journal, row)
            print(f"{split} {count}/{len(pairs)} {row.question_id} {row.scenario}: "
                  f"{row.error or 'answer recorded'}", flush=True)
    rows = read_journal(journal)
    print(json.dumps(score(cases, rows), ensure_ascii=False))
    print(f"Total spent: {budget.spent:.6f} RUB", flush=True)
    return rows


def check_pilot(rows):
    for row in rows:
        refusal = re.fullmatch(r"(?:answer\s*:\s*)?no answer[.]?", (row["answer"] or "").strip(), re.IGNORECASE)
        if row["error"] or (integer_answer(row["answer"]) is None and not refusal):
            raise ValueError(f"Pilot response or format failure: {row['scenario']} {row['question_id']}")
    a_steps = [step for row in rows if row["scenario"] == "A" for step in row["trace"]]
    d_steps = [step for row in rows if row["scenario"] == "D" for step in row["trace"]]
    a_search = any(step.get("tool") == "search" and isinstance(step["output"], list) and step["output"] for step in a_steps)
    a_sql = any(step.get("tool") == "query_table" and "rows" in step["output"] for step in a_steps)
    d_search = any(step.get("fragments") for step in d_steps)
    d_sql = any("rows" in step.get("sql_result", {}) for step in d_steps)
    if not (a_search and a_sql and d_search and d_sql):
        raise ValueError("Both modes must log a successful retrieval and SQL query in the pilot")


def main():
    parser = argparse.ArgumentParser(description="Build or run the paired JFK TableRAG experiment.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index")
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--budget-rub", type=Decimal, default=Decimal(10))
    run.add_argument("--resume", action="store_true", help="Run missing questions in an existing output directory")
    args = parser.parse_args()
    if args.command == "index":
        print(build_database(DATA / "evidence.json", _DATABASE, embedding_model(), rows_per_chunk=16))
        return
    if not args.budget_rub.is_finite() or args.budget_rub <= 0:
        parser.error("--budget-rub must be positive and finite")
    if args.resume and not args.output.is_dir():
        parser.error("--resume requires an existing output directory")
    questions = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))["questions"]
    index = SharedIndex.load(_DATABASE)
    client = AllTokens()
    budget = Budget(client, args.budget_rub)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        budget.spent = sum((
            Decimal(str(call["cost"]))
            for split in ("pilot", "evaluation")
            for row in read_journal(args.output / f"{split}.jsonl")
            for call in row["usage"] if call.get("cost") is not None
        ), Decimal(0))
        if budget.spent >= budget.limit:
            parser.error("The run has already reached its spending threshold")
    pilot = run_batch(questions, index, client, budget, args.output, "pilot", resume=args.resume)
    try:
        check_pilot(pilot)
    except ValueError as failure:
        raise SystemExit(str(failure)) from None
    if budget.stop_reason:
        raise SystemExit(budget.stop_reason)
    run_batch(questions, index, client, budget, args.output, "evaluation", resume=args.resume)


if __name__ == "__main__":
    main()
