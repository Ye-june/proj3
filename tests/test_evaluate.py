"""Tests for story 9 (test response accuracy against known questions)."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from chat import evaluate as evaluation
from chat.evaluate import check_case, evaluate, load_cases

# The shipped question set's current result without a language model. If a change
# makes Harbor answer known questions worse, this test fails; raise it as answers improve.
BASELINE_PASSED = 18


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("RAG_BACKEND_URL", None)
        os.environ.pop("OPENAI_API_KEY", None)

    def tearDown(self):
        self._env.stop()

    def test_shipped_questions_meet_the_baseline(self):
        report = evaluate()
        failed = [row["question"] for row in report["rows"] if not row["passed"]]
        self.assertGreaterEqual(report["passed"], BASELINE_PASSED, f"failing: {failed}")
        self.assertEqual(report["total"], len(load_cases()))

    def test_every_check_can_fail(self):
        row = check_case(
            {
                "question": "What should go in one go-bag for floods, hurricanes, wildfires, and earthquakes?",
                "source": "earthquake",
                "intent": "urgent",
                "language": "es",
                "includes": ["a kayak"],
                "excludes": ["flashlight"],
            }
        )
        self.assertFalse(row["passed"])
        self.assertEqual(
            row["failures"],
            [
                "source: expected earthquake, got gobag",
                "intent: expected urgent, got steps",
                "language: expected es, got en",
                'missing "a kayak"',
                'should not say "flashlight"',
            ],
        )

    def test_phrases_ignore_accents_and_case(self):
        row = check_case({"question": "¿Cuánta agua necesito por persona?", "includes": ["UN GALON DE AGUA"]})
        self.assertTrue(row["passed"], row["failures"])

    def test_gap_answers_count_as_the_gap_source(self):
        self.assertTrue(check_case({"question": "Where is the nearest open shelter?", "source": "gap"})["passed"])

    def test_a_crash_is_a_failed_question_not_a_crashed_run(self):
        with patch.object(evaluation, "answer_question", side_effect=RuntimeError("boom")):
            report = evaluate([{"question": "anything"}])
        self.assertEqual(report["passed"], 0)
        self.assertEqual(report["rows"][0]["failures"], ["error: boom"])

    def test_command_exits_1_below_the_minimum(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluation._main([]), 0)
            self.assertEqual(evaluation._main(["--min", "1.0"]), 1)
        self.assertIn("accuracy", out.getvalue())

    def test_admin_page_runs_the_accuracy_test(self):
        import base64
        import re

        from app import app

        os.environ["HARBOR_ADMIN_PASSWORD"] = "test-password"
        auth = {"Authorization": "Basic " + base64.b64encode(b"admin:test-password").decode()}
        client = app.test_client()
        page = client.get("/admin/knowledge-base", headers=auth).get_data(as_text=True)
        self.assertIn("Run accuracy test", page)
        token = re.search(r'name="form_token" value="([^"]+)"', page).group(1)

        response = client.post("/admin/knowledge-base", headers=auth, data={"form_token": token, "action": "evaluate"})
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(f"/ {len(load_cases())}</strong>", html)
        self.assertIn("How much water should we store?", html)
        self.assertIn("Known miss", html)
        # Without the form token, nothing runs.
        self.assertEqual(client.post("/admin/knowledge-base", headers=auth, data={"action": "evaluate"}).status_code, 403)

    def test_bad_question_file_is_reported(self):
        with self.assertRaises(ValueError), patch("pathlib.Path.read_text", return_value='{"questions": [{}]}'):
            load_cases()


if __name__ == "__main__":
    unittest.main()
