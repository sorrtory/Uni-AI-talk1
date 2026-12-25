import argparse
import hashlib
import html
import json
import math
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from threading import Lock

from answer import answer_with_tools
from evidence import execute_sql
from jfk_experiment import tool
from llm import AllTokens
from results import append_result
from run import Budget
from tablerag_data import TableRagIndex, build_database, embedding_model


_DATA = Path(__file__).with_name("data") / "multihiertt"
_INDEX = _DATA / "pilot.sqlite"
_STEP = re.compile(r"\b[a-zA-Z_]+\(")
_NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_TOOLS = [
    tool("search", "Find up to three relevant report fragments. Table hits include SQL names and schemas.", "query"),
    tool("query_tables", "Run one read-only SQLite SELECT over tables in the current report.", "sql"),
]
_SEARCH_LOCK = Lock()


def numeric(value):
    value = value.strip().replace(",", "").replace("−", "-").replace("**", "").replace("`", "")
    value = re.sub(r"^answer\s*:\s*", "", value, flags=re.IGNORECASE).strip()
    value = value.rstrip("%").strip().lstrip("$€£")
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]
    return float(value) if _NUMERIC.fullmatch(value) else None


def html_values(source):
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", source, flags=re.IGNORECASE | re.DOTALL)
    return [
        [html.unescape(re.sub(r"<[^>]*>", "", cell)).strip()
         for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, flags=re.IGNORECASE | re.DOTALL)]
        for row in rows
    ]


def select_cases(data):
    multi, mixed = [], []
    for row in sorted(data, key=lambda x: x["uid"]):
        qa = row["qa"]
        tables = {cell.split("-", 1)[0] for cell in qa["table_evidence"]}
        steps = len(_STEP.findall(qa["program"]))
        if steps < 3 or not tables or numeric(str(qa["answer"])) is None:
            continue
        if len(tables) >= 2:
            multi.append(row)
        elif qa["text_evidence"]:
            mixed.append(row)
    rng = random.Random(42)
    return rng.sample(multi, 2) + rng.sample(mixed, 4)


def prepare(source):
    cases = select_cases(json.loads(source.read_text(encoding="utf-8")))
    corpus = {}
    protocol = []
    for index, row in enumerate(cases, start=1):
        qa = row["qa"]
        ids = []
        seen_cells = set()
        for table_index, table_html in enumerate(row["tables"]):
            values = html_values(table_html)
            cells = []
            for key, description in row["table_description"].items():
                t, r, c = map(int, key.split("-"))
                if t != table_index:
                    continue
                value = values[r][c]
                number = numeric(value)
                cells.append([str(r), str(c), description, value, "" if number is None else str(number)])
                seen_cells.add(key)
            if not cells:
                continue
            table_id = f"document_{index}_table_{table_index}"
            ids.append(table_id)
            corpus[table_id] = {"table": {
                "title": f"Report table {table_index} for document {index}",
                "header": [[key] for key in ("Row", "Column", "Description", "PrintedValue", "NumericValue")],
                "data": [[[value] for value in cell] for cell in cells],
            }, "passages": {}}
        if set(qa["table_evidence"]) - seen_cells:
            raise ValueError(f"Missing annotated table cells for {row['uid']}")
        corpus[ids[0]]["passages"] = {
            f"document_{index}/paragraph_{n}": text for n, text in enumerate(row["paragraphs"]) if text.strip()
        }
        protocol.append({
            "question_id": row["uid"], "question": qa["question"], "table_ids": ids,
            "reference": qa["answer"], "program": qa["program"],
            "table_evidence": qa["table_evidence"], "text_evidence": qa["text_evidence"],
        })
    _DATA.mkdir(parents=True, exist_ok=True)
    evidence_path = _DATA / "evidence.json"
    evidence_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (_DATA / "pilot.json").write_text(json.dumps({
        "dev_sha256": digest, "seed": 42, "minimum_program_steps": 3, "questions": protocol,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(build_database(evidence_path, _INDEX, embedding_model()), flush=True)


def answer(case, index, model, complete):
    ids = tuple(case["table_ids"])
    calls = Counter()
    with closing(index.connect()) as connection:
        placeholders = ", ".join("?" for _ in ids)
        catalog = {table_id: (name, schema) for table_id, name, schema in connection.execute(
            f"SELECT table_id, sql_name, schema_sql FROM table_catalog WHERE table_id IN ({placeholders})", ids,
        )}
        names = tuple(name for name, _ in catalog.values())

        def handle(name, raw_arguments):
            parameters = {"search": "query", "query_tables": "sql"}
            if name not in parameters or calls[name] >= 4:
                raise ValueError(f"{name} unavailable or limit reached")
            args = json.loads(raw_arguments)
            value = args.get(parameters[name]) if isinstance(args, dict) else None
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{parameters[name]} is required")
            calls[name] += 1
            if name == "query_tables":
                return execute_sql(connection, value, table=names, max_steps=2_000_000)
            with _SEARCH_LOCK:
                fragments = index.search(connection, ids, value)
            for fragment in fragments:
                if fragment["kind"] == "table":
                    fragment["sql_name"], fragment["schema"] = catalog[fragment["source"]]
            return fragments

        context = (
            f"Question: {case['question']}\nThe report has multiple tables and text. Search before choosing "
            "a SQL table. SQL table rows represent cells, whose Description gives column and hierarchical row context. "
            "Keep the units used in the question. Use the supplied report as evidence. "
            "Put the single numeric answer on the last line after 'Answer: '."
        )
        return answer_with_tools(case["question_id"], "A", context, model, complete, _TOOLS, handle, tool_rounds=8)


def score(cases, rows):
    expected = {case["question_id"]: numeric(str(case["reference"])) for case in cases}
    correct = 0
    for row in rows:
        raw = (row["answer"] or "").strip().splitlines()
        actual = numeric(raw[-1]) if raw else None
        ref = expected[row["question_id"]]
        match = actual is not None and math.isclose(actual, ref, abs_tol=min(abs(min(actual, ref) / 1000), 0.1))
        correct += match
        print(row["question_id"], "correct" if match else "wrong", "value", actual, "reference", ref)
    return correct


def run(output, budget_rub):
    if output.exists():
        raise FileExistsError(output)
    cases = json.loads((_DATA / "pilot.json").read_text(encoding="utf-8"))["questions"]
    index = TableRagIndex.load(_INDEX)
    client = AllTokens()
    budget = Budget(client, budget_rub)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(answer, case, index, client.model, budget.complete) for case in cases]
        for count, future in enumerate(as_completed(pending), start=1):
            result = future.result()
            append_result(output, result)
            print(f"{count}/{len(pending)} {result.question_id}: {result.error or 'answer recorded'}", flush=True)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    print(f"Pilot: {score(cases, rows)}/{len(cases)}; {budget.spent:.6f} RUB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare and run the fixed MultiHiertt pilot for mode A.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare")
    prepare_args.add_argument("dev_json", type=Path)
    run_args = commands.add_parser("run")
    run_args.add_argument("--output", type=Path, required=True)
    run_args.add_argument("--budget-rub", type=Decimal, default=Decimal(3))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dev_json)
    else:
        if not args.budget_rub.is_finite() or args.budget_rub <= 0:
            parser.error("--budget-rub must be positive and finite")
        run(args.output, args.budget_rub)
