import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from multihiertt_data import DATA, PROTOCOL
from multihiertt_pilot import html_values, numeric


_GROUPS = ("single-fragment", "table-and-text", "multi-table")
_GROUP_SIZE = 20
_SEED = 42
_NUMBER_IN_TEXT = re.compile(r"(?<![\w.])[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_OPERATIONS_IN_QUESTION = re.compile(
    r"\b(highest|lowest|most|least|greatest|largest|smallest|maximum|minimum|average|mean|sum|"
    r"how many|greater than|less than|larger than|in the range|exceed|growth|change|difference|ratio|"
    r"percent(?:age)?|excluding|increase|decrease|without|in the years where)\b", re.I,
)


def report_id(row):
    source = json.dumps([row["tables"], row["paragraphs"]], ensure_ascii=False)
    return hashlib.sha256(source.encode()).hexdigest()


def past_reports(dev):
    question_ids = set()
    for path in (PROTOCOL, DATA / "pilot.json"):
        previous = json.loads(path.read_text(encoding="utf-8"))["questions"]
        question_ids.update(row["question_id"] for row in previous)
    past = {row["uid"]: report_id(row) for row in dev if row["uid"] in question_ids}
    if past.keys() != question_ids:
        raise ValueError("Missing pilot questions in dev.json")
    return set(past.values())


def eligible(row):
    qa = row["qa"]
    reference = numeric(str(qa["answer"]))
    if reference is None or "%" in str(qa["answer"]) or not qa["table_evidence"]:
        return None

    tables = [html_values(table) for table in row["tables"]]
    if not tables or any(not any(table) for table in tables):
        return None
    cells = []
    for key in qa["table_evidence"]:
        t, r, c = map(int, key.split("-"))
        if (key not in row["table_description"] or r >= len(tables[t]) or c >= len(tables[t][r])
                or not tables[t][r][c]):
            return None
        cells.append((t, numeric(tables[t][r][c])))
    text_indices = qa["text_evidence"]
    if not qa["program"]:
        if (len(cells) == 1 and not text_indices and cells[0][1] == reference
                and not _OPERATIONS_IN_QUESTION.search(qa["question"])):
            return "single-fragment"
        return None

    operations = re.findall(r"\(([^()]*)\)", qa["program"])
    table_indices = {index for index, value in cells if value is not None}
    if len(table_indices) >= 2 and len(operations) >= 2:
        return "multi-table"
    if len({index for index, _ in cells}) != 1 or not text_indices or not operations:
        return None

    operands = {numeric(value) for operation in operations for value in operation.split(",")} - {None}
    if not operands.intersection(value for _, value in cells):
        return None
    table_values = {numeric(value) for table in tables for entries in table for value in entries}
    text = " ".join(row["paragraphs"][index] for index in text_indices)
    text_values = {numeric(value) for value in _NUMBER_IN_TEXT.findall(text)}
    question_values = {numeric(value) for value in _NUMBER_IN_TEXT.findall(qa["question"])}
    text_operands = (operands & text_values) - table_values - question_values
    if any(abs(value) > 2 for value in text_operands):
        return "table-and-text"
    return None


def select(dataset, dev):
    source = dataset.read_bytes()
    rows = json.loads(source)
    rng = random.Random(_SEED)
    rng.shuffle(rows)
    selected = {group: [] for group in _GROUPS}
    blocked = past_reports(json.loads(dev.read_bytes()))
    for row in rows:
        group = eligible(row)
        if group is None or len(selected[group]) >= _GROUP_SIZE:
            continue
        fingerprint = report_id(row)
        if fingerprint in blocked:
            continue
        blocked.add(fingerprint)
        selected[group].append(row)
        if all(len(group_rows) == _GROUP_SIZE for group_rows in selected.values()):
            break
    counts = Counter({group: len(group_rows) for group, group_rows in selected.items()})
    if set(counts.values()) != {_GROUP_SIZE}:
        raise ValueError(f"Too few eligible distinct reports: {dict(counts)}")

    questions = []
    for index, group_rows in enumerate(zip(*(selected[group] for group in _GROUPS), strict=True)):
        for offset, (group, row) in enumerate(zip(_GROUPS, group_rows, strict=True), start=1):
            doc = f"document_{index * len(_GROUPS) + offset}"
            qa = row["qa"]
            questions.append({
                "question_id": row["uid"], "kind": group, "document_id": doc,
                "question": qa["question"], "table_ids": [
                    f"{doc}_table_{i}" for i in range(len(row["tables"]))
                ],
                "reference": qa["answer"], "program": qa["program"],
                "table_evidence": qa["table_evidence"], "text_evidence": qa["text_evidence"],
                "report_sha256": report_id(row),
            })
    return {
        "source": dataset.name, "source_sha256": hashlib.sha256(source).hexdigest(),
        "seed": _SEED, "model": "qwen/qwen3.7-flash",
        "selection": "20 per group, one question per report, excluding all pilot reports. "
                     "Use only gold annotations and source documents for selection.",
        "questions": questions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze the new 60-question MultiHiertt validation set.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--dev", type=Path, default=DATA / "dev.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = select(args.dataset, args.dev)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Froze {len(result['questions'])} questions in {args.output}")
