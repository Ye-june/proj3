"""Harbor web application.

Serves the chat interface and a small JSON API. Retrieval lives behind
``chat.responder.answer_question`` so this file stays the web layer only.
"""

from __future__ import annotations

from secrets import compare_digest

import os

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from chat.usage import read_usage, record_query

from time import perf_counter

from flask import Flask, jsonify, render_template, request

from chat.evaluate import evaluate
from chat.responder import ResponderError, answer_question

from hmac import digest

from chat.knowledge import knowledge_base as kb

from chat.ingest import IngestError, add_to_dataset, documents_from_file, documents_from_url

def load_local_env(path: str | None = None) -> None:
    """Load a local ``.env`` file without overriding variables already set.

    This stays dependency-free so a host that injects real environment
    variables does not need python-dotenv installed.
    """
    env_path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)


def create_app() -> Flask:
    load_local_env()
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-not-for-production")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # room for admin file uploads (story 6)
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.json.ensure_ascii = False


    @app.get("/service-disruptions")
    def service_disruptions():
        location = request.args.get("location", "").strip()
        search = " ".join(location.casefold().replace(",", " ").split())

        areas = {
            "kerrville": "Kerrville",
            "kerrville tx": "Kerrville",
            "kerrville (78028)": "Kerrville",
            "78028": "Kerrville",
            "ingram": "Ingram",
            "ingram tx": "Ingram",
            "ingram (78025)": "Ingram",
            "78025": "Ingram",
        }
        city = areas.get(search)
        sources = {}

        if city:
            water_alerts = {
                "Kerrville": (
                    "City of Kerrville alerts",
                    "https://www.kerrvilletx.gov/2044/Stay-Connected",
                ),
                "Ingram": (
                    "City of Ingram community alerts",
                    "https://cityofingram.com/community-alerts-resources/",
                ),
            }
            sources = {
                "Power": [
                    ("Kerrville Public Utility Board outage map and reporting",
                     "https://www.kpub.com/support/outages/"),
                ],
                "Water": [water_alerts[city]],
                "Phone": [
                    ("AT&T outage check", "https://www.att.com/outages/"),
                    ("Verizon network outage help",
                     "https://www.verizon.com/support/network-outage-faqs/"),
                ],
            }

        return render_template(
            "service_disruptions.html",
            location=location,
            city=city,
            sources=sources,
        )
    @app.get("/")
    def index():
        mode = _page_mode()
        return render_template("index.html", mode=mode)

    @app.get("/admin/knowledge-base")
    @app.route("/admin/knowledge-base", methods=["GET", "POST"])
    def knowledge_base():
        admin_password = os.environ.get("HARBOR_ADMIN_PASSWORD")
        if not admin_password:
            return "Admin access is not configured.", 503

        credentials = request.authorization
        if (
            credentials is None
            or credentials.type.lower() != "basic"
            or credentials.username != "admin"
            or not compare_digest(
                (credentials.password or "").encode("utf-8"),
                admin_password.encode("utf-8"),
            )
        ):
            return "Admin sign-in required.", 401, {
                "WWW-Authenticate": 'Basic realm="Harbor Admin"'
            }
        form_token = digest(
            admin_password.encode("utf-8"), b"harbor:knowledge-base", "sha256"
        ).hex()
        message = None
        status_code = 200
        accuracy = None

        if request.method == "POST":
            submitted_token = request.form.get("form_token", "").encode("utf-8")
            if not compare_digest(submitted_token, form_token.encode("ascii")):
                return "Invalid form submission.", 403

            action = request.form.get("action")
            if action == "clear":
                kb.clear()
                message = "Local knowledge base cleared."
            elif action == "reload":
                result = kb.reload()
                if result["errors"]:
                    message = "Reload failed. The previous knowledge base state was kept."
                    status_code = 422
                else:
                    message = f"Reloaded {result['documents']} documents."
            elif action == "evaluate":  # story 9: results show in the Accuracy test card
                accuracy = evaluate()
            elif action in ("upload", "scrape"):
                message, status_code = _ingest_from_form(action)
            else:
                return "Unknown knowledge base action.", 400

        total_queries, recent_queries = read_usage(
            Path(app.instance_path) / "usage.sqlite3"
        )
        return render_template(
            "knowledge_base.html",
            total_queries=total_queries,
            recent_queries=recent_queries,
            form_token=form_token,
            message=message,
            accuracy=accuracy,
        ), status_code

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Enter a question to continue."}), 400

        message = payload.get("message", "")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Enter a question to continue."}), 400
        message = message.strip()
        if len(message) > 2000:
            return jsonify({"error": "Please keep questions under 2000 characters."}), 400

        history = _clean_history(payload.get("history"))
        timestamp = datetime.now(timezone.utc).isoformat()
        started_at = perf_counter()
        status = "error"
        try:
            result = answer_question(message, history)
            status = "success"
        except ResponderError as exc:
            return jsonify({"error": str(exc)}), 502
        except Exception:
            app.logger.exception("chat request failed")
            return jsonify({"error": "Harbor could not answer just now. Please try again."}), 500
        finally:
            response_ms = (perf_counter() - started_at) * 1000
            try:
                record_query(
                    Path(app.instance_path) / "usage.sqlite3",
                    timestamp,
                    response_ms,
                    status=status,
                )
            except (OSError, sqlite3.Error):
                app.logger.exception("Could not save chat usage")
        return jsonify(result)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "That message is too large."}), 413

    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found."}), 404
        return "That page is not part of Harbor.", 404

    return app

def _ingest_from_form(action: str) -> tuple[str, int]:
    """Run one of the two ingestion methods from the admin page (story 6)."""
    keywords = [k.strip() for k in request.form.get("keywords", "").split(",") if k.strip()]
    try:
        if action == "upload":
            upload = request.files.get("file")
            if upload is None or not upload.filename:
                return "Choose a file to upload.", 400
            documents = documents_from_file(upload.filename, upload.read(), keywords=keywords)
        else:
            documents = documents_from_url(request.form.get("url", ""), keywords=keywords)
        result = add_to_dataset(documents)
    except IngestError as exc:
        return f"Nothing was added. {exc}", 422
    parts = []
    if result["added"]:
        parts.append(f"added {', '.join(result['added'])}")
    if result["updated"]:
        parts.append(f"updated {', '.join(result['updated'])}")
    return f"Ingested: {'; '.join(parts)}. The knowledge base now has {result['documents']} documents.", 200


def _page_mode() -> str:
    if os.environ.get("RAG_BACKEND_URL", "").strip():
        return "rag"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return "llm"
    return "grounded"


def _clean_history(history) -> list[dict]:
    if not isinstance(history, list):
        return []
    cleaned = []
    for item in history[-8:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        cleaned.append({"role": role, "content": content[:4000]})
    return cleaned


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
