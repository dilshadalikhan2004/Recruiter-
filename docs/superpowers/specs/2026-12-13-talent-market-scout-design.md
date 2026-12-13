# Talent Market Scout Agent Design

## Goal
Build a human-in-the-loop market research agent that turns a hiring request into a traceable, structured market brief using real Adzuna postings.

## Architecture
A typed LangGraph `StateGraph` orchestrates intake, clarification, search planning, fetching, retry routing, batched analysis, and brief generation. `MemorySaver` checkpoints interrupted runs by thread ID. Streamlit provides input, clarification, and output rendering.

## State
The graph stores the original request, normalized role/location, clarification questions and answers, search plan variants, raw and deduplicated postings, retry count, batch findings, and the final Pydantic brief.

## Human-in-the-loop
For ambiguous role/location input, the clarification node calls `interrupt()` and returns structured questions. `Command(resume=<answers>)` resumes the same thread from the same node. The route to clarification is conditional.

## Search
An `@tool`-exposed Adzuna search supports title, location, date range, page size, and retry broadening. The model can bind the tool and decide title variants and fetch arguments. The node deduplicates by stable posting URL or identifier.

## Analysis
Postings are divided into batches of at most 200. The model computes demand, compensation, and skill findings. Batch findings are merged deterministically, and salary values are normalized to annual USD-equivalent? The final brief reports one explicit requested currency and period; without sufficient exchange-rate support, values are normalized using a simple currency label only. The implementation prioritizes robust currency-period conversion hooks and flags assumptions.

## Output
The brief is a Pydantic model rendered as JSON and Markdown. Every insight includes a confidence tag and posting count. Outlook is exactly one enum value with a reason.

## Providers
Gemini is the primary provider. Groq is the first fallback and Ollama is the final fallback. Provider failures and malformed model output trigger fallback behavior rather than process crashes.

## Error handling
Missing API credentials, HTTP errors, rate limits, malformed postings, salary inconsistency, zero postings, and batches above 200 are handled with run notes and low/medium confidence.
