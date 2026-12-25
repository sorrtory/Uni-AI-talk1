import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    scenario: Literal["A", "B", "C", "D"]
    model: str
    answer: str | None
    trace: list[dict[str, object]]
    usage: list[dict[str, object]]
    error: str | None = None


def append_result(path: Path, result: QuestionResult) -> None:
    """Write one complete record to the file for the current run."""
    record = json.dumps(asdict(result), ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(record + "\n")
