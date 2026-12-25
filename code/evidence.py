import math
import re
import sqlite3
from functools import partial
from urllib.parse import unquote


_NUMBER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_SEARCH_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = set("a an and are as at by did does for from had has have in is it of on or that the to was were what when where which who with".split())


def _column_names(header: list) -> list[str]:
    names = []
    seen = set()
    for index, cell in enumerate(header, start=1):
        base = cell[0].strip().replace("\x00", "") or f"column_{index}"
        name, suffix = base, 2
        while name.casefold() in seen:
            name, suffix = f"{base}_{suffix}", suffix + 1
        names.append(name)
        seen.add(name.casefold())
    return names


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", "<br>")


def _sql_value(value):
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _sql_policy(
    action: int, name: str | None, detail: str | None, database: str | None, source: str | None, *,
    tables: frozenset[str],
) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and name in tables:
        # SQLite can omit the database name when a SELECT reads no specific column, as in COUNT(*).
        if database == "main" or (database is None and detail == ""):
            return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and detail not in ("load_extension", "readfile", "writefile", "fts3_tokenizer"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class TableEvidence:
    def __init__(self, source: dict) -> None:
        self.title = source["title"]
        self.columns = _column_names(source["header"])
        self.rows = [[cell[0] for cell in row] for row in source["data"]]

    def markdown(self, start: int = 0, stop: int | None = None) -> str:
        header = [self.columns, ["---"] * len(self.columns)]
        return "\n".join("| " + " | ".join(map(_cell, row)) + " |" for row in (*header, *self.rows[start:stop]))

    def create_sql_table(self, connection: sqlite3.Connection, name: str = "data") -> str:
        column_types = []
        for column in zip(*self.rows) if self.rows else [()] * len(self.columns):
            values = [value.strip() for value in column if value.strip()]
            column_types.append("NUMERIC" if values and all(_NUMBER.fullmatch(value) for value in values) else "TEXT")
        columns = ", ".join(f"{_identifier(column)} {kind}" for column, kind in zip(self.columns, column_types, strict=True))
        table_name = name if name == "data" else _identifier(name)
        schema = f"CREATE TABLE {table_name} ({columns})"
        connection.execute(schema)
        placeholders = ", ".join("?" for _ in self.columns)
        connection.executemany(f"INSERT INTO {table_name} VALUES ({placeholders})", self.rows)
        return schema


def create_article_index(connection: sqlite3.Connection, passages: dict[str, str]) -> None:
    connection.execute("CREATE VIRTUAL TABLE articles USING fts5(title, passage, link UNINDEXED, tokenize='porter unicode61')")
    connection.executemany(
        "INSERT INTO articles VALUES (?, ?, ?)",
        ((unquote(link.rsplit("/", 1)[-1]).replace("_", " "), passage, link) for link, passage in passages.items()),
    )


def search_articles(connection: sqlite3.Connection, query: str) -> list[dict[str, str]]:
    words = dict.fromkeys(word for word in _SEARCH_WORD.findall(query.lower()) if word not in _STOP_WORDS)
    if not words:
        return []
    match = " OR ".join(f'"{word}"' for word in list(words)[:32])
    rows = connection.execute(
        "SELECT title, passage, link FROM articles WHERE articles MATCH ? ORDER BY bm25(articles, 3.0, 1.0), link LIMIT 3",
        (match,),
    )
    return [{"title": title, "passage": passage, "link": link} for title, passage, link in rows]


def execute_sql(
    connection: sqlite3.Connection, sql: str, *, table: str | tuple[str, ...] = "data", max_steps: int = 100_000
) -> dict:
    remaining = max_steps

    def interrupt() -> int:
        nonlocal remaining
        remaining -= 1_000
        return int(remaining <= 0)

    tables = frozenset((table,) if isinstance(table, str) else table)
    connection.set_authorizer(partial(_sql_policy, tables=tables))
    connection.set_progress_handler(interrupt, 1_000)
    old_length_limit = connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
    try:
        cursor = connection.execute(sql)
        rows = cursor.fetchmany(25)
        return {
            "columns": [column[0] for column in cursor.description],
            "rows": [[_sql_value(value) for value in row] for row in rows[:24]],
            "truncated": len(rows) > 24,
        }
    finally:
        connection.set_progress_handler(None, 0)
        connection.set_authorizer(None)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, old_length_limit)
