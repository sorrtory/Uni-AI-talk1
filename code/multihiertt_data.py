import argparse
import hashlib
import html
import json
import re
from pathlib import Path

from multihiertt_pilot import html_values, numeric
from tablerag_data import build_database, embedding_model


DATA = Path(__file__).with_name("data") / "multihiertt"
PROTOCOL = DATA / "comparison.json"
DATABASE = DATA / "comparison.sqlite"


def table_source(title, header, rows):
    return {
        "title": title,
        "header": [[cell] for cell in header],
        "data": [[[cell] for cell in row] for row in rows],
    }


def markdown_source(source, title, first_data_row):
    # MultiHiertt coordinates address the original HTML cells. Expand merged
    # cells only for the Markdown grid so grouped headers align with values.
    rendered = []
    spans = {}
    for row_index, row in enumerate(re.findall(r"<tr\b[^>]*>(.*?)</tr>", source, re.I | re.S)):
        cells = {column: value for column, (end, value) in spans.items() if end > row_index}
        column = 0
        for attributes, content in re.findall(r"<t[dh]\b([^>]*)>(.*?)</t[dh]>", row, re.I | re.S):
            value = html.unescape(re.sub(r"<[^>]*>", "", content)).strip()
            colspan = re.search(r'\bcolspan\s*=\s*["\']?(\d+)', attributes, re.I)
            rowspan = re.search(r'\browspan\s*=\s*["\']?(\d+)', attributes, re.I)
            width = max(1, int(colspan[1])) if colspan else 1
            height = max(1, int(rowspan[1])) if rowspan else 1
            while column in cells:
                column += 1
            for position in range(column, column + width):
                cells[position] = value
                if height > 1:
                    spans[position] = (row_index + height, value)
            column += width
        rendered.append(cells)

    width = max((max(row, default=-1) + 1 for row in rendered), default=0)
    if not width:
        raise ValueError(f"No columns in {title}")
    head = rendered[:first_data_row]
    headers = [
        " / ".join(dict.fromkeys(row[column] for row in head if row.get(column))) or f"Column {column + 1}"
        for column in range(width)
    ]
    body = []
    section = ""
    for row in rendered[first_data_row:]:
        values = [row.get(column, "") for column in range(width)]
        if values[0] and not any(values[1:]) and numeric(values[0]) is None:
            section = values[0]
        if any(values):
            body.append([section, *values])
    return table_source(title, ["Section", *headers], body)


def document_tables(row, case):
    paragraphs = row["paragraphs"]
    markers = {text.strip(): index for index, text in enumerate(paragraphs)}
    for table_index, (table_id, source) in enumerate(zip(case["table_ids"], row["tables"], strict=True)):
        title = f"Table {table_index}"
        marker = markers.get(f"## Table {table_index} ##", 0)
        if marker and not paragraphs[marker - 1].lstrip().startswith("## Table"):
            title += f" — {' '.join(paragraphs[marker - 1].split())[-220:]}"
        cells = []
        data_rows = []
        annotated = row["table_description"]
        for r, values in enumerate(html_values(source)):
            for c, value in enumerate(values):
                key = f"{table_index}-{r}-{c}"
                description = annotated.get(key, "")
                number = numeric(value)
                if description:
                    data_rows.append(r)
                cells.append([str(r), str(c), description, value, "" if number is None else str(number)])
        if not cells:
            raise ValueError(f"Empty table {table_id}")
        first_data_row = min(data_rows, default=1)
        yield table_id, {
            "table": table_source(title, ["Row", "Column", "Description", "PrintedValue", "NumericValue"], cells),
            "markdown_table": markdown_source(source, title, first_data_row),
            "passages": {
                f"{case['document_id']}/paragraph_{i}": text
                for i, text in enumerate(paragraphs) if text.strip()
            } if table_index == 0 else {},
        }


def prepare(source, protocol_path=PROTOCOL, destination=DATABASE):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    content = source.read_bytes()
    expected_hash = protocol.get("source_sha256") or protocol["dev_sha256"]
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"{source.name} does not match the fixed comparison protocol")
    originals = {row["uid"]: row for row in json.loads(content)}
    corpus = {}
    for case in protocol["questions"]:
        row = originals[case["question_id"]]
        qa = row["qa"]
        if any(case[key] != qa[original] for key, original in (
            ("question", "question"), ("reference", "answer"), ("program", "program"),
            ("table_evidence", "table_evidence"), ("text_evidence", "text_evidence"),
        )):
            raise ValueError(f"Protocol metadata does not match {row['uid']}")
        for key in case["table_evidence"]:
            table, r, c = map(int, key.split("-"))
            if key not in row["table_description"] or not html_values(row["tables"][table])[r][c]:
                raise ValueError(f"Missing annotated cell {key} for {row['uid']}")
        tables = dict(document_tables(row, case))
        if corpus.keys() & tables.keys():
            raise ValueError(f"Duplicate document {case['document_id']}")
        corpus.update(tables)
    evidence_path = destination.with_name(f"{destination.stem}-evidence.json")
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(protocol['questions'])} questions and {len(corpus)} tables", flush=True)
    print(build_database(evidence_path, destination, embedding_model()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the shared MultiHiertt comparison index.")
    parser.add_argument("dataset_json", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--database", type=Path, default=DATABASE)
    args = parser.parse_args()
    prepare(args.dataset_json, args.protocol, args.database)
