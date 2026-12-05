"""Tests for custom story 2: Spanish questions get Spanish answers from Spanish sources."""

import json
import os
import unittest
from unittest.mock import patch

from chat import knowledge
from chat.knowledge import KnowledgeBase, KnowledgeBaseError, load_file, validate
from chat.policy import normalize_for_match
from chat.prompts import URGENT_LINE, build_system_prompt, classify_intent
from chat.responder import answer_question
from chat.spanish import SAFETY_LINE_ES, detect_language, tr


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _doc(**overrides):
    doc = {
        "id": "test-doc",
        "title": "Spare key",
        "body": "Store a spare key with a trusted neighbor.",
        "keywords": ["spare key"],
        "title_es": "Llave de repuesto",
        "body_es": "Guarde una llave de repuesto con un vecino de confianza.",
        "keywords_es": ["llave de repuesto"],
    }
    doc.update(overrides)
    return doc


class NoServicesMixin:
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("RAG_BACKEND_URL", None)
        os.environ.pop("OPENAI_API_KEY", None)

    def tearDown(self):
        self._env.stop()


class DetectLanguageTests(unittest.TestCase):
    def test_spanish_and_english_questions(self):
        cases = {
            "¿Qué debo empacar en la mochila de emergencia?": "es",
            "que hago si hay un terremoto": "es",  # no accents or ¿ at all
            "Estamos atrapados y el agua esta subiendo": "es",
            "What should go in a go-bag?": "en",
            "Is La Grange, Texas under an alert?": "en",  # one Spanish-looking word is not enough
            "Are there alerts in Santa Fe, New Mexico?": "en",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(detect_language(question), expected)

    def test_accents_are_folded_for_matching(self):
        self.assertEqual(normalize_for_match("¿Qué pasa en la inundación?"), "que pasa en la inundacion")

    def test_spanish_question_types(self):
        cases = {
            "¿Por qué no debo salir corriendo durante un terremoto?": "explanation",
            "¿Cuánta agua necesito por persona?": "factual",
            "¿Qué debo empacar en la mochila?": "steps",
            "Escribe un mensaje para mi familia": "creative",
            "Estamos atrapados y el agua está subiendo": "urgent",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(classify_intent(question), expected)


class SpanishDatasetTests(unittest.TestCase):
    def test_every_shipped_document_has_a_spanish_version(self):
        for doc in load_file(knowledge.DEFAULT_PATH):
            with self.subTest(doc=doc["id"]):
                self.assertTrue(doc["body_es"] and doc["title_es"] and doc["keywords_es"])

    def test_spanish_fields_are_optional_but_all_or_nothing(self):
        english_only = {k: v for k, v in _doc().items() if not k.endswith("_es")}
        self.assertEqual(validate({"documents": [english_only]})[1], [])
        _, problems = validate({"documents": [_doc(keywords_es="not a list")]})
        self.assertTrue(problems)
        partial = _doc()
        del partial["keywords_es"]
        _, problems = validate({"documents": [partial]})
        self.assertIn("needs keywords_es", problems[0])

    def test_spanish_keywords_are_normalized_like_questions(self):
        documents, problems = validate({"documents": [_doc(keywords_es=["¿Qué Llevar?"])]})
        self.assertEqual(problems, [])
        self.assertEqual(documents[0]["keywords_es"], ["que llevar"])

    def test_spanish_text_is_cleaned_before_validation(self):
        kb = KnowledgeBase(knowledge.DEFAULT_PATH)
        status = kb.replace([_doc(body_es="<p>Guarde una llave&nbsp;de repuesto.</p>")])
        self.assertEqual(status["cleaned"], ['document "test-doc": cleaned body_es'])
        self.assertEqual(kb.documents()[0]["body_es"], "Guarde una llave de repuesto.")

    def test_bad_spanish_fields_are_reported(self):
        with self.assertRaises(KnowledgeBaseError):
            KnowledgeBase().replace([_doc(body_es="")])


class SpanishAnswerTests(NoServicesMixin, unittest.TestCase):
    def test_spanish_question_is_answered_from_spanish_source(self):
        result = answer_question("¿Qué debo empacar en la mochila de emergencia?")
        self.assertEqual(result["language"], "es")
        self.assertEqual(result["intent_label"], "Paso a paso")
        source = result["sources"][0]
        self.assertEqual(source["id"], "gobag")
        self.assertEqual(source["title"], "Una mochila de emergencia para varios peligros")
        self.assertIn("galón de agua", source["text"])
        self.assertIn("No es un reporte oficial en vivo.", source["detail"])
        self.assertIn(SAFETY_LINE_ES, result["reply"])
        self.assertTrue(result["reply"].startswith("1. Prepare una mochila que su hogar pueda cargar"))

    def test_english_question_is_unchanged(self):
        result = answer_question("What should go in one go-bag for floods, hurricanes, wildfires, and earthquakes?")
        self.assertEqual(result["language"], "en")
        self.assertEqual(result["sources"][0]["title"], "One go-bag for several hazards")
        self.assertNotIn("mochila", result["reply"])

    def test_spanish_shelter_question_does_not_invent_a_shelter(self):
        result = answer_question("¿Dónde está el refugio más cercano?")
        self.assertEqual(result["mode"], "unavailable")
        self.assertIn("No tengo una lista en vivo de refugios abiertos", result["reply"])
        self.assertEqual(result["sources"][0]["title"], "refugios abiertos")

    def test_spanish_urgent_question_leads_with_911_in_spanish(self):
        result = answer_question("Estamos atrapados y el agua está subiendo")
        self.assertTrue(result["reply"].startswith(tr(URGENT_LINE, "es")))
        self.assertNotIn(URGENT_LINE, result["reply"])

    def test_unknown_spanish_question_gets_spanish_fallback(self):
        result = answer_question("¿Qué pasa con los dinosaurios?")
        self.assertEqual(result["mode"], "unavailable")
        self.assertIn("No tengo fuentes en vivo", result["reply"])

    @patch("chat.responder.knowledge_base")
    def test_document_without_spanish_version_is_not_used_for_spanish(self, kb):
        english_only = {k: v for k, v in _doc().items() if not k.endswith("_es")}
        english_only.update(broad=False, source="Harbor curated guidance")
        kb.documents.return_value = [english_only]
        self.assertEqual(answer_question("spare key please")["sources"][0]["id"], "test-doc")
        spanish = answer_question("¿Dónde guardo la llave de repuesto?")
        self.assertEqual(spanish["mode"], "unavailable")
        self.assertNotIn("Store a spare key", spanish["reply"])


class SpanishModelTests(NoServicesMixin, unittest.TestCase):
    @patch("chat.responder.urllib.request.urlopen")
    def test_model_gets_spanish_documents_and_spanish_instructions(self, urlopen):
        os.environ["OPENAI_API_KEY"] = "test-key"
        answer = "Para cada persona, una base de planificación muy usada es un galón de agua por día durante al menos tres días."
        urlopen.return_value = _FakeResponse(
            json.dumps({"choices": [{"message": {"content": json.dumps({"passage_ids": ["gobag"], "answer": answer})}}]})
        )
        result = answer_question("¿Cuánta agua necesito por persona?")
        sent = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(sent["messages"][0]["content"], build_system_prompt("factual", "es"))
        self.assertIn("Una mochila de emergencia para varios peligros", sent["messages"][1]["content"])
        self.assertNotIn("One go-bag for several hazards", sent["messages"][1]["content"])
        # The Spanish answer passes grounding because it is checked against the Spanish text.
        self.assertEqual(result["mode"], "llm")
        self.assertTrue(result["reply"].startswith(answer))

    @patch("chat.responder.urllib.request.urlopen")
    def test_model_cannot_add_facts_in_spanish(self, urlopen):
        os.environ["OPENAI_API_KEY"] = "test-key"
        invented = "Necesita cinco galones de agua y un generador eléctrico portátil por persona."
        urlopen.return_value = _FakeResponse(
            json.dumps({"choices": [{"message": {"content": json.dumps({"passage_ids": ["gobag"], "answer": invented})}}]})
        )
        result = answer_question("¿Cuánta agua necesito por persona?")
        self.assertNotIn("generador", result["reply"])
        self.assertIn("galón de agua por día", result["reply"])

    @patch("chat.responder.urllib.request.urlopen")
    def test_retrieval_service_is_told_the_language(self, urlopen):
        os.environ["RAG_BACKEND_URL"] = "http://rag.test/api/answer"
        urlopen.return_value = _FakeResponse(
            json.dumps({"reply": "Lleve agua.", "sources": [{"title": "Kit", "text": "Lleve agua."}]})
        )
        answer_question("¿Qué debo llevar en la mochila?")
        sent = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(sent["language"], "es")


if __name__ == "__main__":
    unittest.main()
