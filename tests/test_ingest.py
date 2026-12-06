"""Tests for story 6: two ingestion methods (file upload and web page scraping)."""

import base64
import json
import os
import shutil
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app
from chat import ingest, knowledge
from chat.ingest import (
    IngestError,
    add_to_dataset,
    documents_from_file,
    documents_from_url,
    make_documents,
    parse_html,
)
from chat.responder import answer_question

EXAMPLE_MD = Path(__file__).resolve().parent.parent / "examples" / "generator-safety.md"

PAGE = """<!doctype html><html><head><title>Power Outages | Ready.gov</title>
<script>var tracking = "do not keep";</script><style>.x{color:red}</style></head>
<body>
<header><nav><a href="/">Home</a> <a href="/kit">Build a Kit</a> Menu Search</nav></header>
<main>
  <h1>Power Outages</h1>
  <p>Keep freezers and refrigerators closed during a power outage. A full freezer keeps food cold for about 48 hours.</p>
  <p>Use a food thermometer and throw out food that has been above 40 degrees for two hours or more.</p>
  <ul><li>Disconnect appliances and electronics to avoid damage from electrical surges.</li></ul>
  <button>Share this page</button>
</main>
<footer>Copyright notice and footer links that should not be kept here</footer>
</body></html>"""


class _FakeResponse:
    def __init__(self, body: str, content_type="text/html; charset=utf-8", url="https://www.ready.gov/power-outages"):
        self._body = body.encode("utf-8")
        self.headers = {"Content-Type": content_type}
        self._url = url

    def read(self, _limit=None):
        return self._body

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _public_dns(*_args, **_kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


class _TempDataset(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "kb.json"
        shutil.copy(knowledge.DEFAULT_PATH, self.path)
        self.env = patch.dict(os.environ, {"HARBOR_KB_PATH": str(self.path)})
        self.env.start()
        os.environ.pop("RAG_BACKEND_URL", None)
        os.environ.pop("OPENAI_API_KEY", None)
        knowledge.knowledge_base.reload()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)
        knowledge.knowledge_base.reload()

    def ids(self):
        return [d["id"] for d in json.loads(self.path.read_text(encoding="utf-8"))["documents"]]


# ------------------------------------------------------------------ method 1: files


class FileIngestionTests(unittest.TestCase):
    def test_markdown_file_uses_heading_as_title(self):
        docs = documents_from_file("generator-safety.md", EXAMPLE_MD.read_bytes())
        self.assertEqual(len(docs), 1)
        doc = docs[0]
        self.assertEqual(doc["id"], "generator-safety-during-a-power-outage")
        self.assertEqual(doc["title"], "Generator safety during a power outage")
        self.assertIn("carbon monoxide", doc["body"])
        self.assertNotIn("#", doc["body"])
        self.assertIn("carbon", doc["keywords"])
        self.assertEqual(doc["source"], "generator-safety.md")
        self.assertTrue(doc["updated"])

    def test_text_file_without_heading_uses_file_name(self):
        text = "Fill bathtubs and large containers with water before a hurricane arrives so you have water for washing."
        docs = documents_from_file("water_storage.txt", text.encode())
        self.assertEqual(docs[0]["title"], "Water Storage")

    def test_html_file(self):
        docs = documents_from_file("outage.html", PAGE.encode())
        self.assertEqual(docs[0]["title"], "Power Outages")
        self.assertIn("48 hours", docs[0]["body"])
        self.assertNotIn("tracking", docs[0]["body"])

    def test_json_file_with_several_documents(self):
        data = {"documents": [
            {"title": "Boil water notice", "body": "Bring water to a rolling boil for one minute before drinking it during a boil water notice."},
            {"id": "sandbags", "title": "Sandbags", "body": "Fill sandbags halfway and lay them like bricks to direct water away from doors.", "keywords": ["sandbag"]},
        ]}
        docs = documents_from_file("more.json", json.dumps(data).encode())
        self.assertEqual([d["id"] for d in docs], ["boil-water-notice", "sandbags"])
        self.assertTrue(docs[0]["keywords"])
        self.assertEqual(docs[1]["keywords"], ["sandbag"])

    def test_rejects_bad_input(self):
        with self.assertRaises(IngestError):
            documents_from_file("photo.png", b"\x89PNG")
        with self.assertRaises(IngestError):
            documents_from_file("short.txt", b"too short")
        with self.assertRaises(IngestError):
            documents_from_file("broken.json", b"{oops")
        with self.assertRaises(IngestError):
            documents_from_file("latin1.txt", "caf\xe9 ".encode("latin-1") * 20)

    def test_long_text_is_split_into_parts(self):
        paragraph = "Sentence about flood preparation and safe evacuation routes. " * 40
        docs = make_documents("Flood guide", "\n\n".join([paragraph] * 6))
        self.assertGreater(len(docs), 1)
        self.assertEqual(docs[0]["id"], "flood-guide-1")
        self.assertIn("(part 1 of", docs[0]["title"])
        for doc in docs:
            self.assertLessEqual(len(doc["body"]), ingest.CHUNK_CHARS)


# ------------------------------------------------------------------ method 2: web pages


class WebIngestionTests(unittest.TestCase):
    def test_parse_html_keeps_main_text_only(self):
        page = parse_html(PAGE)
        self.assertEqual(page["title"], "Power Outages")
        self.assertIn("full freezer", page["text"])
        self.assertIn("electrical surges", page["text"])
        for junk in ("tracking", "color:red", "Build a Kit", "Copyright", "Share this page"):
            self.assertNotIn(junk, page["text"])

    @patch("chat.ingest.socket.getaddrinfo", side_effect=_public_dns)
    @patch("chat.ingest.urllib.request.urlopen")
    def test_scraped_page_becomes_a_cited_document(self, urlopen, _dns):
        urlopen.return_value = _FakeResponse(PAGE)
        docs = documents_from_url("https://www.ready.gov/power-outages", keywords=["food safety"])
        doc = docs[0]
        self.assertEqual(doc["id"], "power-outages")
        self.assertEqual(doc["source"], "ready.gov")
        self.assertEqual(doc["url"], "https://www.ready.gov/power-outages")
        self.assertEqual(doc["keywords"][0], "food safety")
        self.assertIn("48 hours", doc["body"])

    def test_refuses_non_web_and_private_addresses(self):
        for url in ("ftp://example.com/file", "not a url", "http://127.0.0.1:5000/admin", "http://localhost/"):
            with self.subTest(url=url), self.assertRaises(IngestError):
                documents_from_url(url)

    @patch("chat.ingest.socket.getaddrinfo", side_effect=_public_dns)
    @patch("chat.ingest.urllib.request.urlopen")
    def test_refuses_non_html(self, urlopen, _dns):
        urlopen.return_value = _FakeResponse("%PDF", content_type="application/pdf")
        with self.assertRaises(IngestError):
            documents_from_url("https://example.gov/guide.pdf")

    @patch("chat.ingest.socket.getaddrinfo", side_effect=_public_dns)
    @patch("chat.ingest.urllib.request.urlopen")
    def test_unreachable_page(self, urlopen, _dns):
        import urllib.error
        urlopen.side_effect = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        with self.assertRaises(IngestError) as caught:
            documents_from_url("https://example.gov/missing")
        self.assertIn("404", str(caught.exception))


# ------------------------------------------------------------------ saving + end to end


class SavingTests(_TempDataset):
    def test_ingested_file_is_answered_by_the_chatbot(self):
        before = answer_question("Is it safe to run a generator in the garage?", [])
        self.assertNotIn("generator-safety-during-a-power-outage", [s.get("id") for s in before["sources"]])

        result = add_to_dataset(documents_from_file("generator-safety.md", EXAMPLE_MD.read_bytes()))
        self.assertEqual(result["added"], ["generator-safety-during-a-power-outage"])
        self.assertEqual(result["documents"], 8)

        after = answer_question("Is it safe to run a generator in the garage?", [])
        self.assertEqual(after["sources"][0]["id"], "generator-safety-during-a-power-outage")
        self.assertIn("carbon monoxide", after["reply"])

    @patch("chat.ingest.socket.getaddrinfo", side_effect=_public_dns)
    @patch("chat.ingest.urllib.request.urlopen")
    def test_scraped_page_is_answered_with_its_link(self, urlopen, _dns):
        urlopen.return_value = _FakeResponse(PAGE)
        add_to_dataset(documents_from_url("https://www.ready.gov/power-outages", keywords=["freezer"]))
        result = answer_question("How long does a freezer keep food cold?", [])
        self.assertEqual(result["sources"][0]["id"], "power-outages")
        self.assertEqual(result["sources"][0]["url"], "https://www.ready.gov/power-outages")
        self.assertIn("ready.gov", result["sources"][0]["detail"])

    def test_same_id_updates_instead_of_duplicating(self):
        add_to_dataset(make_documents("Sandbags", "Fill sandbags halfway and stack them like bricks near doors."))
        result = add_to_dataset(make_documents("Sandbags", "Fill sandbags about half full and tamp each one flat as you stack."))
        self.assertEqual(result["updated"], ["sandbags"])
        self.assertEqual(self.ids().count("sandbags"), 1)

    def test_invalid_documents_change_nothing(self):
        before = self.path.read_text(encoding="utf-8")
        with self.assertRaises(IngestError):
            add_to_dataset([{"id": "bad id", "title": "", "body": "", "keywords": []}])
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_dry_run_does_not_write(self):
        before = self.path.read_text(encoding="utf-8")
        result = add_to_dataset(make_documents("Sandbags", "Fill sandbags halfway and stack them like bricks."), dry_run=True)
        self.assertEqual(result["added"], ["sandbags"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_ingested_text_goes_through_story_7_cleaning(self):
        add_to_dataset([{
            "id": "messy", "title": "Messy  &amp; spaced", "keywords": ["messy"],
            "body": "<p>Turn off   the main water valve</p><script>x()</script> if pipes freeze and burst.",
        }])
        doc = next(d for d in knowledge.knowledge_base.documents() if d["id"] == "messy")
        self.assertEqual(doc["title"], "Messy & spaced")
        self.assertNotIn("<p>", doc["body"])
        self.assertNotIn("x()", doc["body"])

    def test_command_line(self):
        self.assertEqual(ingest._main(["file", str(EXAMPLE_MD), "--dry-run"]), 0)
        self.assertNotIn("generator-safety-during-a-power-outage", self.ids())
        self.assertEqual(ingest._main(["file", str(EXAMPLE_MD)]), 0)
        self.assertIn("generator-safety-during-a-power-outage", self.ids())
        self.assertEqual(ingest._main(["file", str(self.tmp / "missing.md")]), 1)


class AdminIngestionTests(_TempDataset):
    def setUp(self):
        super().setUp()
        self.admin_env = patch.dict(os.environ, {"HARBOR_ADMIN_PASSWORD": "secret"})
        self.admin_env.start()
        self.client = create_app().test_client()
        token = base64.b64encode(b"admin:secret").decode()
        self.auth = {"Authorization": f"Basic {token}"}
        page = self.client.get("/admin/knowledge-base", headers=self.auth).get_data(as_text=True)
        self.token = page.split('name="form_token" value="')[1].split('"')[0]

    def tearDown(self):
        self.admin_env.stop()
        super().tearDown()

    def test_admin_page_shows_both_methods(self):
        page = self.client.get("/admin/knowledge-base", headers=self.auth).get_data(as_text=True)
        self.assertIn("Upload a file", page)
        self.assertIn("Import a web page", page)

    def test_upload_from_admin_page(self):
        with open(EXAMPLE_MD, "rb") as handle:
            response = self.client.post(
                "/admin/knowledge-base",
                headers=self.auth,
                data={"form_token": self.token, "action": "upload", "file": (handle, "generator-safety.md")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Ingested", response.get_data(as_text=True))
        self.assertIn("generator-safety-during-a-power-outage", self.ids())

    @patch("chat.ingest.socket.getaddrinfo", side_effect=_public_dns)
    @patch("chat.ingest.urllib.request.urlopen")
    def test_scrape_from_admin_page(self, urlopen, _dns):
        urlopen.return_value = _FakeResponse(PAGE)
        response = self.client.post(
            "/admin/knowledge-base",
            headers=self.auth,
            data={"form_token": self.token, "action": "scrape", "url": "https://www.ready.gov/power-outages"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("power-outages", self.ids())

    def test_bad_upload_shows_a_message(self):
        response = self.client.post(
            "/admin/knowledge-base",
            headers=self.auth,
            data={"form_token": self.token, "action": "scrape", "url": "http://127.0.0.1/"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("Nothing was added", response.get_data(as_text=True))

    def test_requires_sign_in_and_token(self):
        self.assertEqual(self.client.post("/admin/knowledge-base", data={"action": "upload"}).status_code, 401)
        response = self.client.post("/admin/knowledge-base", headers=self.auth,
                                    data={"form_token": "wrong", "action": "scrape", "url": "https://x.gov"})
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
