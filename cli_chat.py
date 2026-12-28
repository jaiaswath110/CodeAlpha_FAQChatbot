"""Interactive terminal CLI for the CodeAlpha FAQ Chatbot."""

from __future__ import annotations

from pathlib import Path

from nlp_engine import FAQChatbotEngine


def main() -> None:
    faq_path = Path(__file__).resolve().parent / "data" / "faqs.json"
    engine = FAQChatbotEngine.from_json(faq_path)

    print("=" * 60)
    print("  CodeAlpha FAQ Chatbot (NLTK + TF-IDF Cosine Similarity)")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        response = engine.ask(query)
        print(f"\nBot ({response.confidence:.0%} match): {response.answer}")
        if response.matched_question:
            print(f"    [Matched FAQ: {response.matched_question}]")


if __name__ == "__main__":
    main()
