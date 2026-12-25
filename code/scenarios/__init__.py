from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Scenario:
    id: Literal["A", "B", "C"]
    table_context: Literal["schema", "markdown"]
    search_articles: bool
    execute_sql: bool
