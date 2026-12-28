"""Flask web application for the CodeAlpha FAQ Chatbot."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from nlp_engine import FAQChatbotEngine

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent / "data" / "faqs.json"


def create_app(faq_path: Path | str = DEFAULT_FAQ_PATH) -> Flask:
    """Create and configure the FAQ Chatbot Flask app."""
    app = Flask(__name__, root_path=str(Path(__file__).resolve().parent))
    engine = FAQChatbotEngine.from_json(faq_path)

    @app.route("/", methods=["GET"])
    def index():
        return render_template(
            "index.html",
            sample_questions=engine.get_sample_questions(5),
            categories=engine.get_categories(),
        )

    @app.route("/api/faqs", methods=["GET"])
    def api_faqs():
        return jsonify(
            {
                "count": len(engine.faqs),
                "categories": engine.get_categories(),
                "sample_questions": engine.get_sample_questions(6),
            }
        )

    @app.route("/api/chat", methods=["POST"])
    def api_chat():
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        result = engine.ask(message)
        return jsonify(
            {
                "query": result.query,
                "answer": result.answer,
                "matched_question": result.matched_question,
                "category": result.category,
                "confidence": result.confidence,
                "suggestions": result.suggestions,
                "is_fallback": result.is_fallback,
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5002"))
    app.run(host=host, port=port, debug=False)
