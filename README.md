# ai-backend

A small FastAPI backend for learning how a mobile app talks to a large language model. It is the backend half of a 70-day mobile-plus-AI plan: a Flutter screen will call these endpoints next.

Status: Days 1–3 implemented. `POST /chat` returns a real Gemini reply. The Flutter client is next.

## What it does

- `GET /` — health check. Returns `{"message": "Hello from ai-backend"}`.
- `POST /summarize` — a stub for now. It returns the first 40 words of the submitted text and the input length. Request validation is done with Pydantic.
- `POST /chat` — sends a message to Gemini and returns the model's reply.

## Endpoints

### POST /chat

Request:

```json
{"message": "What is FastAPI in one sentence?"}
```

Response:

```json
{"reply": "FastAPI is a modern, high-performance web framework for building APIs with Python, based on standard Python type hints."}
```

Rules:

- `message` must be 1 to 2,000 characters. Anything else returns 422.
- The Gemini API key is missing: 500.
- The Gemini call itself fails: 502.

### POST /summarize

Request:

```json
{"text": "FastAPI is a modern web framework for building APIs with Python and it uses type hints.", "max_sentences": 2}
```

Response:

```json
{"summary": "FastAPI is a modern web framework for building APIs with Python and it uses type hints.", "input_chars": 87}
```

Rules:

- `text` must be 10 to 5,000 characters.
- `max_sentences` defaults to 3 and must be between 1 and 10.

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/dhavaldavda/ai-backend.git
cd ai-backend
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn google-genai python-dotenv
```

Get a Gemini API key from Google AI Studio. Put it in a `.env` file in the project root, on one line, with no quotes or spaces around the value:

```
GEMINI_API_KEY=your-key-here
```

The key must never go into code, screenshots, or Git. `.env` is ignored by Git.

Run the server:

```bash
uvicorn main:app --reload
```

If you change `.env`, restart the server. `--reload` does not watch `.env`.

Check the key and the Gemini call on their own first:

```bash
python test_gemini.py
```

It should print one greeting sentence.

## Try it

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message": "What is FastAPI in one sentence?"}'
```

```bash
curl -X POST http://127.0.0.1:8000/summarize -H "Content-Type: application/json" -d '{"text": "FastAPI is a modern web framework for building APIs with Python and it uses type hints.", "max_sentences": 2}'
```

Interactive docs are at http://127.0.0.1:8000/docs while the server is running.

## How it is built

- `main.py` — FastAPI app, Pydantic request and response models, and the Gemini client.
- `test_gemini.py` — a standalone first Gemini call, before the endpoint was wired up.
- The Gemini client is created once at startup. If no key is set, the client is `None` and `POST /chat` returns 500 with a plain message instead of crashing the server.
- Model: `gemini-3.5-flash-lite`, called through the `google-genai` SDK.

## Project structure

```
ai-backend/
├── main.py
├── test_gemini.py
├── .env            # local only, never committed
├── .gitignore
└── venv/           # local only, never committed
```

## Next

- Flutter chat screen calling `POST /chat`, with loading and error states.
- Then: a system prompt on the backend, timeout handling, and a fuller README update with what broke along the way.
