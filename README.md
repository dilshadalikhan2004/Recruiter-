# Talent Market Scout Agent

A LangGraph and LangChain agent that turns a hiring request into an evidence-backed market brief using real postings from the free Arbeitnow API.

## Features

- Typed LangGraph state and explicit routing
- Human-in-the-loop clarification with `interrupt()` and `Command(resume=...)`
- `MemorySaver` resume support
- LangChain `@tool` integration with the free Arbeitnow API
- Dedupe, two-at-most broadened retries, batched analysis, and Pydantic output
- Gemini → Groq → Ollama provider fallback
- Streamlit JSON and Markdown brief interface

## Setup

1. Install Python 3.11+.
2. Create a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your keys.
5. Run: `streamlit run app.py`

## Jobs data

The agent uses the public Arbeitnow job-board API. It requires no account, API key, or payment.

## LLM providers

Set `GOOGLE_API_KEY` for Gemini, `GROQ_API_KEY` for Groq, or run Ollama locally. The system tries Gemini, then Groq, then Ollama.

## Tests

`pytest -q`

## Known limitations

- Arbeitnow coverage and field consistency vary by country.
- Salary values are grouped in the source currency and period.
- Exchange-rate conversion is not implied when source currencies differ.
- A live API key is required for real posting evidence.
