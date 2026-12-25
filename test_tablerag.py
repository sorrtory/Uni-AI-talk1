import json
import sqlite3
import unittest

from openai.types.chat import ChatCompletion

from tablerag import answer_tablerag


_CASE = {
    "question_id": "table-to-text-3",
    "table_id": "jfk_december_2023",
    "question": "Which destination had the most delayed flights?",
}


class FixtureIndex:
    def connect(self):
        connection = sqlite3.connect(":memory:")
        schema = 'CREATE TABLE qa_1 ("Destination" TEXT)'
        connection.execute("CREATE TABLE table_catalog (table_id, sql_name, schema_sql)")
        connection.execute("INSERT INTO table_catalog VALUES (?, ?, ?)", (_CASE["table_id"], "qa_1", schema))
        connection.execute(schema)
        connection.execute("INSERT INTO qa_1 VALUES ('SJU')")
        return connection

    def search(self, connection, table_id, query):
        return [{"kind": "table", "source": table_id, "text": "Destination | SJU"}]


class ReportIndex:
    def connect(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE table_catalog (table_id, sql_name, schema_sql)")
        for n in range(1, 4):
            name = f"qa_{n}"
            schema = f"CREATE TABLE {name} (value NUMERIC)"
            connection.execute(schema)
            connection.execute(f"INSERT INTO {name} VALUES (?)", (n,))
            connection.execute("INSERT INTO table_catalog VALUES (?, ?, ?)", (f"table_{n}", name, schema))
        return connection

    def search(self, connection, table_id, query, *, kind=None):
        if kind == "table":
            return [{"kind": "table", "source": "table_1", "text": "value | 1"}]
        if query == "Read the paragraph":
            return [{"kind": "article", "source": "paragraph_1", "text": "The fiscal year is 2018."}]
        return [
            {"kind": "table", "source": "table_1", "text": "value | 1"},
            {"kind": "table", "source": "table_2", "text": "value | 2"},
        ]


def reply(text=None, *, subquery=None):
    message = {"role": "assistant", "content": text}
    if subquery:
        message["tool_calls"] = [{
            "id": subquery, "type": "function",
            "function": {"name": "solve_subquery", "arguments": json.dumps({"subquery": subquery})},
        }]
    return ChatCompletion.model_validate({
        "id": "test", "object": "chat.completion", "created": 0, "model": "offline",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if subquery else "stop", "message": message}],
    })


class TableRagTest(unittest.TestCase):
    def test_report_only_exposes_linked_schemas_and_skips_sql_for_text(self):
        case = {
            "question_id": "report", "table_ids": ["table_1", "table_2", "table_3"],
            "question": "What is the sum of both values in the fiscal year?",
        }
        responses = iter([
            reply(subquery="Read the paragraph"),
            reply("The fiscal year is 2018."),
            reply(subquery="Sum both values in 2018"),
            reply("SELECT qa_1.value + qa_2.value FROM qa_1 CROSS JOIN qa_2"),
            reply("The sum is 3."),
            reply("3"),
        ])
        prompts = []

        def complete(messages, *, tools, max_tokens):
            prompts.append(messages[1]["content"])
            return next(responses)

        result = answer_tablerag(case, ReportIndex(), "offline", complete)

        self.assertIsNone(result.error)
        self.assertEqual(result.answer, "3")
        self.assertIn("SQL table: qa_1", prompts[0])
        self.assertNotIn("qa_2", prompts[0])
        self.assertIn("SQL table: qa_1", prompts[3])
        self.assertIn("SQL table: qa_2", prompts[3])
        self.assertNotIn("qa_3", prompts[3])
        steps = [event for event in result.trace if "subquery" in event]
        self.assertNotIn("sql", steps[0])
        self.assertEqual(steps[1]["sql_result"]["rows"], [[3]])
        self.assertEqual([event["stage"] for event in result.trace if "stage" in event],
                         ["plan", "combine", "plan", "sql", "combine", "plan"])

    def test_planner_and_sql_generator_use_the_sql_table_name(self):
        responses = iter([
            reply(subquery="Find the destination"),
            reply("SELECT Destination FROM qa_1"),
            reply("SJU"),
            reply("SJU"),
        ])
        prompts = []

        def complete(messages, *, tools, max_tokens):
            prompts.append(messages[1]["content"])
            return next(responses)

        result = answer_tablerag(_CASE, FixtureIndex(), "offline", complete)

        self.assertEqual(result.answer, "SJU")
        for prompt in prompts[:2]:
            self.assertIn("SQL table: qa_1", prompt)
            self.assertNotIn(_CASE["table_id"], prompt)

    def test_sql_failure_goes_back_to_planner_before_answer_synthesis(self):
        responses = iter([
            reply(subquery="Find the destination"),
            reply("SELECT Destination FROM jfk_december_2023"),
            reply(subquery="Retry with qa_1"),
            reply("SELECT Destination FROM qa_1"),
            reply("SJU"),
            reply("SJU"),
        ])
        calls = 0

        def complete(messages, *, tools, max_tokens):
            nonlocal calls
            calls += 1
            if calls == 3:
                self.assertTrue(tools, "The planner must receive the SQL failure before synthesis")
                self.assertEqual(messages[-1]["role"], "tool")
                self.assertIn("no such table: jfk_december_2023", messages[-1]["content"])
            return next(responses)

        result = answer_tablerag(_CASE, FixtureIndex(), "offline", complete)
        steps = [event for event in result.trace if "subquery" in event]

        self.assertIsNone(result.error)
        self.assertEqual(result.answer, "SJU")
        self.assertNotIn("intermediate_answer", steps[0])
        self.assertEqual(steps[1]["sql_result"]["rows"], [["SJU"]])


if __name__ == "__main__":
    unittest.main()
