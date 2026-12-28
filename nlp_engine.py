"""NLP preprocessing and TF-IDF Cosine Similarity engine for the FAQ Chatbot."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except ImportError:  # pragma: no cover
    nltk = None
    stopwords = None
    WordNetLemmatizer = None
    word_tokenize = None


FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "the", "to", "what", "when", "where", "which", "who", "why", "with", "you",
    "your",
}

GREETINGS = {"hi", "hello", "hey", "greetings", "good morning", "good evening", "good afternoon"}
GREETING_RESPONSE = (
    "Hello! I'm the FAQ Assistant. Ask me anything about the internship tasks, "
    "GitHub submission format, certificates, technical setup, billing, or support."
)


@dataclass(frozen=True)
class FAQItem:
    """Represents a single FAQ entry."""

    id: str
    category: str
    question: str
    answer: str
    keywords: str = ""


@dataclass(frozen=True)
class ChatResponse:
    """Structured response from the FAQ matching engine."""

    query: str
    answer: str
    matched_question: Optional[str]
    category: Optional[str]
    confidence: float
    suggestions: List[str]
    is_fallback: bool = False


def _ensure_nltk_resources() -> Tuple[set, Optional[object]]:
    """Load NLTK stopwords and lemmatizer, downloading corpora if possible."""
    if nltk is None:
        return set(FALLBACK_STOPWORDS), None

    local_nltk_dir = str(Path(__file__).resolve().parent / "nltk_data")
    if local_nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk_dir)

    import socket

    for resource, corpus_path in (
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ):
        try:
            nltk.data.find(corpus_path)
        except LookupError:
            prev_timeout = socket.getdefaulttimeout()
            try:
                socket.setdefaulttimeout(2.0)
                nltk.download(resource, quiet=True, raise_on_error=False)
            except Exception:
                pass
            finally:
                socket.setdefaulttimeout(prev_timeout)

    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = set(FALLBACK_STOPWORDS)

    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("testing")
    except Exception:
        lemmatizer = None

    return stop_words, lemmatizer


class FAQChatbotEngine:
    """Preprocesses FAQ text with NLTK and ranks matches using TF-IDF cosine similarity."""

    def __init__(
        self,
        faqs: Sequence[FAQItem],
        similarity_threshold: float = 0.16,
    ) -> None:
        if not faqs:
            raise ValueError("FAQ list cannot be empty.")

        self.faqs: List[FAQItem] = list(faqs)
        self.similarity_threshold = similarity_threshold
        self._stop_words, self._lemmatizer = _ensure_nltk_resources()

        # Index weighted combination of question + keywords for robust matching
        corpus = [
            self.preprocess_text(f"{faq.question} {faq.question} {faq.keywords} {faq.category}")
            for faq in self.faqs
        ]

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self._faq_matrix = self._vectorizer.fit_transform(corpus)

    @classmethod
    def from_json(cls, json_path: Path | str, similarity_threshold: float = 0.16) -> "FAQChatbotEngine":
        """Load FAQs from a JSON file and construct an engine instance."""
        path = Path(json_path)
        raw_items = json.loads(path.read_text(encoding="utf-8"))
        faqs = [
            FAQItem(
                id=item["id"],
                category=item["category"],
                question=item["question"],
                answer=item["answer"],
                keywords=item.get("keywords", ""),
            )
            for item in raw_items
        ]
        return cls(faqs=faqs, similarity_threshold=similarity_threshold)

    def preprocess_text(self, text: str) -> str:
        """Normalize, clean, tokenize, remove stopwords, and lemmatize input text."""
        cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()).strip()
        if not cleaned:
            return ""

        if word_tokenize is not None:
            try:
                tokens = word_tokenize(cleaned)
            except Exception:
                tokens = cleaned.split()
        else:
            tokens = cleaned.split()

        processed_tokens: List[str] = []
        for token in tokens:
            if len(token) <= 1 and not token.isdigit():
                continue
            if token in self._stop_words:
                continue
            if self._lemmatizer is not None:
                try:
                    token = self._lemmatizer.lemmatize(token)
                except Exception:
                    pass
            processed_tokens.append(token)

        # Fallback if stopword removal stripped all tokens (e.g., "how are you")
        return " ".join(processed_tokens) if processed_tokens else cleaned

    def get_categories(self) -> List[str]:
        """Return unique FAQ categories in stable order."""
        return list(dict.fromkeys(faq.category for faq in self.faqs))

    def get_sample_questions(self, limit: int = 6) -> List[str]:
        """Return representative FAQ questions for UI quick-reply chips."""
        return [faq.question for faq in self.faqs[:limit]]

    def ask(self, user_query: str, top_k: int = 3) -> ChatResponse:
        """Match a user question to the most similar FAQ using cosine similarity."""
        raw_query = (user_query or "").strip()
        if not raw_query:
            return ChatResponse(
                query=raw_query,
                answer="Please enter a question so I can help you.",
                matched_question=None,
                category=None,
                confidence=0.0,
                suggestions=self.get_sample_questions(3),
                is_fallback=True,
            )

        normalized_greeting = re.sub(r"[^a-z\s]", "", raw_query.lower()).strip()
        if normalized_greeting in GREETINGS:
            return ChatResponse(
                query=raw_query,
                answer=GREETING_RESPONSE,
                matched_question=None,
                category="Greeting",
                confidence=1.0,
                suggestions=self.get_sample_questions(3),
                is_fallback=False,
            )

        processed_query = self.preprocess_text(raw_query)
        query_vec = self._vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vec, self._faq_matrix).flatten()

        ranked_indices = np.argsort(similarities)[::-1]
        best_idx = int(ranked_indices[0])
        best_score = float(similarities[best_idx])

        suggestions = [
            self.faqs[int(idx)].question
            for idx in ranked_indices[1 : 1 + top_k]
            if int(idx) != best_idx
        ]

        if best_score < self.similarity_threshold:
            top_suggestions = [self.faqs[int(idx)].question for idx in ranked_indices[:top_k]]
            return ChatResponse(
                query=raw_query,
                answer=(
                    "I couldn't find an exact FAQ match for that question. "
                    "Try rephrasing or explore one of the suggested questions below."
                ),
                matched_question=None,
                category=None,
                confidence=round(best_score, 4),
                suggestions=top_suggestions,
                is_fallback=True,
            )

        best_faq = self.faqs[best_idx]
        return ChatResponse(
            query=raw_query,
            answer=best_faq.answer,
            matched_question=best_faq.question,
            category=best_faq.category,
            confidence=round(best_score, 4),
            suggestions=suggestions,
            is_fallback=False,
        )
