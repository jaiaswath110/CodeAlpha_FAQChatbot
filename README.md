# CodeAlpha — Task 2: Chatbot for FAQs

An NLP-driven **FAQ Chatbot** built with **NLTK**, **TF-IDF vectorization**, **Cosine Similarity** (`scikit-learn`), and a **Flask** chat interface.

## How It Works
1. **FAQ Knowledge Base** (`data/faqs.json`): 20 structured FAQs spanning onboarding, internship tasks, GitHub submission rules, certificates, technical support, billing, and security.
2. **NLP Preprocessing** (`nlp_engine.py`): Cleans punctuation, lowercases, tokenizes (`nltk.word_tokenize`), filters stopwords, and lemmatizes (`WordNetLemmatizer`).
3. **Similarity Matching**: Converts FAQs and user queries into TF-IDF unigram/bigram vectors and ranks answers via **cosine similarity**, falling back to top-3 suggested questions when confidence is below threshold.
4. **Chat UI & CLI**: Interactive browser chat (`app.py`) plus a terminal mode (`cli_chat.py`).

## Setup & Run

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5002` in your browser, or run the terminal chatbot:

```bash
python cli_chat.py
```

## Run Tests
```bash
pytest -v
```
