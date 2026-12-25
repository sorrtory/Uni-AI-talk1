import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from evidence import TableEvidence


_DATA = Path(__file__).with_name("data")
DATABASE = _DATA / "hybridqa.sqlite"
_MODEL_CACHE = _DATA / ".tablerag-models"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
_THREADS = 2
_TABLE_ROWS = 5
_ARTICLE_WORDS = 240
_ARTICLE_STRIDE = 200
_RECALL = 30
_RERANK = 3


def embedding_model() -> TextEmbedding:
    return TextEmbedding(EMBEDDING_MODEL, cache_dir=str(_MODEL_CACHE), threads=_THREADS)


def build_database(
    source: Path, destination: Path, embedder: TextEmbedding, *, rows_per_chunk: int = _TABLE_ROWS
) -> tuple[int, int]:
    evidence = json.loads(source.read_text(encoding="utf-8"))
    fragments = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".tablerag-build-") as temp_dir:
        temporary = Path(temp_dir) / destination.name
        with closing(sqlite3.connect(temporary)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE table_catalog (table_id TEXT PRIMARY KEY, sql_name TEXT, schema_sql TEXT);
                CREATE TABLE fragments (
                    table_id TEXT, kind TEXT, source TEXT, text TEXT, embedding BLOB
                );
                CREATE INDEX fragment_table ON fragments (table_id);
                """
            )
            for index, (table_id, item) in enumerate(sorted(evidence.items()), start=1):
                table = TableEvidence(item["table"])
                sql_name = f"qa_{index}"
                schema = table.create_sql_table(connection, sql_name)
                connection.execute("INSERT INTO table_catalog VALUES (?, ?, ?)", (table_id, sql_name, schema))
                markdown_table = TableEvidence(item["markdown_table"]) if "markdown_table" in item else table
                for start in range(0, len(markdown_table.rows), rows_per_chunk):
                    text = f"{table.title}\n{markdown_table.markdown(start, start + rows_per_chunk)}"
                    fragments.append((table_id, "table", table_id, text))
                for link, passage in sorted(item["passages"].items()):
                    title = unquote(link.rsplit("/", 1)[-1]).replace("_", " ")
                    words = passage.split()
                    for start in range(0, max(1, len(words) - (_ARTICLE_WORDS - _ARTICLE_STRIDE)), _ARTICLE_STRIDE):
                        text = f"{title}\n{' '.join(words[start:start + _ARTICLE_WORDS])}"
                        fragments.append((table_id, "article", link, text))

            vectors = embedder.passage_embed((fragment[3] for fragment in fragments), batch_size=16)
            connection.executemany(
                "INSERT INTO fragments VALUES (?, ?, ?, ?, ?)",
                ((*fragment, np.asarray(vector, dtype="<f4").tobytes())
                 for fragment, vector in zip(fragments, vectors, strict=True)),
            )
        temporary.replace(destination)
    return len(evidence), len(fragments)


class TableRagIndex:
    def __init__(
        self, path: Path, embedder: TextEmbedding, reranker: TextCrossEncoder
    ) -> None:
        self.path = path
        self.embedder = embedder
        self.reranker = reranker

    @classmethod
    def load(cls, path: Path) -> "TableRagIndex":
        reranker = TextCrossEncoder(RERANKER_MODEL, cache_dir=str(_MODEL_CACHE), threads=_THREADS)
        return cls(path, embedding_model(), reranker)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)

    def search(
        self, connection: sqlite3.Connection, table_id: str | tuple[str, ...], query: str, *, kind: str | None = None,
    ) -> list[dict[str, str]]:
        table_ids = (table_id,) if isinstance(table_id, str) else table_id
        placeholders = ", ".join("?" for _ in table_ids)
        rows = connection.execute(
            f"SELECT kind, source, text, embedding FROM fragments WHERE table_id IN ({placeholders}) "
            "AND (? IS NULL OR kind = ?) ORDER BY rowid",
            (*table_ids, kind, kind),
        ).fetchall()
        if not rows:
            return []
        vectors = np.stack([np.frombuffer(row[3], dtype="<f4") for row in rows])
        query_vector = next(iter(self.embedder.query_embed(query)))
        # BGE returns normalized embeddings, so dot product ranks by cosine similarity.
        candidates = np.argsort(-(vectors @ query_vector), kind="stable")[:_RECALL]
        texts = [rows[index][2] for index in candidates]
        scores = list(self.reranker.rerank(query, texts))
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: item[0], reverse=True)
        return [
            {"kind": rows[index][0], "source": rows[index][1], "text": rows[index][2]}
            for _, index in ranked[:_RERANK]
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the SQLite tables and fragment index for TableRAG.")
    parser.add_argument("--output", type=Path, default=DATABASE)
    args = parser.parse_args()
    tables, fragments = build_database(_DATA / "evidence.json", args.output, embedding_model())
    print(f"{args.output}: {tables} tables, {fragments} indexed fragments")


if __name__ == "__main__":
    main()
