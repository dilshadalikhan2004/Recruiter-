# Talent Market Scout Agent

A LangGraph and LangChain agent that turns a hiring request into an evidence-backed market brief using real postings from the free Arbeitnow API.

## Features

- Typed LangGraph state and explicit routing
- Human-in-the-loop clarification with `interrupt()` and `Command(resume=...)`
- A cached LangGraph compiled graph and `MemorySaver` keep checkpoints across Streamlit reruns
- LangChain `@tool` integration with the free Arbeitnow API
- The configured model can select and execute the jobs tool; a deterministic fallback is used if no model is available
- Deduplication, at most two broadened retries, and LLM analysis of demand, compensation, and skills in batches of at most 200 postings
- Pydantic-validated model findings cite posting IDs; counts, recency, salary statistics, and recommendations remain evidence-derived
- Retrieved postings and source links are visible in the UI; run notes distinguish live model tool calls from deterministic fallback
- Posting recency, employer counts, distinct-per-posting skill counts, and salary statistics from source fields
- Annualizes known hourly/weekly/monthly figures; never combines currencies or invents salary recommendations
- Explicit Gemini, Groq, Ollama, auto, and disabled provider selection; deterministic fallback is labeled
- Streamlit JSON and Markdown brief interface

## Architecture

```mermaid
flowchart LR
    UI[Streamlit request] --> I[intake]
    I --> C[clarify]
    C -. interrupt and resume on same thread .-> U[User answers]
    U --> C
    C --> P[plan and optional model tool call]
    P --> F[fetch through search_jobs]
    F -->|below target and retries remain| B[broaden]
    B --> F
    F --> A[analyze in batches of at most 200]
    A --> R[validated MarketBrief]
    R --> UI
```

`src/agent/state.py` defines the typed `AgentState` and nested request, search-plan, and posting shapes. The graph state carries:

- `request`, `questions`, and `answers` for validated intake and clarification.
- `search_plan`, `postings`, and `retry_count` for the title/location search, normalized results, and the two-retry limit.
- `tool_call_executed`, `model_provider`, and `model_name` to distinguish a model-selected live tool call from deterministic fallback.
- `batch_analyses`, `llm_analysis_findings`, and `run_warnings` for computed metrics, validated qualitative findings, and explicit failures.
- `brief` for the Pydantic-validated final report.

The graph nodes validate intake, pause/re-prompt for unresolved ambiguity, plan and optionally call the LangChain `search_jobs` tool, fetch or broaden searches, analyze postings, and assemble the brief. The compiled graph uses `MemorySaver`; its paused thread is resumable while the same app process remains alive. The search plan is not separately approval-gated, and batch analysis is sequential rather than using LangGraph `Send`.

## Setup

1. Install Python 3.11+.
2. Create a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env`. Set `LLM_PROVIDER=groq` and `GROQ_API_KEY` for Groq; the default model is `openai/gpt-oss-20b`, and `GROQ_MODEL` / `GROQ_BASE_URL` can override it. Keep `.env` private.
5. To use local Ollama, install it, run `ollama pull qwen2.5:3b` and `ollama serve`, then set `LLM_PROVIDER=ollama`. With `LLM_PROVIDER=auto`, configured hosted keys are selected in order (Gemini, then Groq); no hosted key means deterministic fallback.
6. Run: `streamlit run app.py`

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$env:LLM_PROVIDER = "auto"
py -m streamlit run app.py
```

With `auto`, the app tries a configured hosted provider first, then reports and uses deterministic fallback if no provider is configured or a call fails. Configure a provider key for actual LLM calls; never commit `.env`. Run the test suite with `py -m pytest -q`.

## Jobs data

The agent uses the public Arbeitnow job-board API. It requires no account, API key, or payment. The API's coverage varies by geography and its available salary fields may be sparse. The agent follows `links.next`, deduplicates results, and scans at most five newest pages per cache refresh. It logs counts for raw, unique, title-matched, location-matched, and final postings without logging credentials. Search retries drop seniority modifiers and apply known title aliases while retaining core role terms and the requested location, including short tokens such as “AI”. Successful page responses are cached for five minutes; the five-page safety limit can miss older matches and avoid overloading this public API.

The [clear-request sample](./samples/clear_request/brief.md) records a Data Analyst / Germany run with no matches in its five-page scan; the API indicated more pages may remain, so this is not evidence that the whole market has no postings. The [ambiguous-request sample](./samples/ambiguous_request/brief.md) records Engineer / Germany, the role-specialization question, same-thread resume with “Software,” and two matching postings. Each folder includes the request, questions and answers, Pydantic brief, source postings, and run metadata. Older flat sample files remain unchanged as historical snapshots. These are point-in-time captures; postings may expire or change.

## Evidence and confidence

Every insight reports its supporting-posting count, an evidence explanation, and relevant-field coverage. Confidence is High at 30 or more supporting postings with at least 70% coverage, Medium at 10 or more with at least 30%, and Low otherwise. Coverage is dimension-specific: valid source dates for recency, known employer names for employer distribution, recognized skill mentions for skills, and comparable salary records for compensation. Salary disclosure share is reported separately from comparable-salary coverage. Undated postings are not counted as zero recent postings, and zero-result runs report date and salary coverage as unavailable. Hiring outlook remains provisional because this source does not provide candidate supply or time-to-fill evidence.

## LLM providers

`LLM_PROVIDER` accepts `auto`, `gemini`, `groq`, `ollama`, or `none`. `auto` selects a configured hosted provider (Gemini before Groq); it does not silently assume that a local Ollama server is installed. Explicitly select `ollama` to use the local model. Selecting Gemini or Groq without its required key, using an invalid provider/model setting, or failing provider initialization is reported in developer logs and run notes before deterministic fallback. The Groq default is `openai/gpt-oss-20b`; confirm model availability for your account and set its exact ID in `GROQ_MODEL`. Groq analysis uses JSON mode with the Pydantic schema included in the prompt. `GROQ_BASE_URL` must be an HTTPS origin; the Groq client appends `/openai/v1`, so do not configure that path twice. `OLLAMA_MODEL` and `OLLAMA_BASE_URL` configure an explicitly selected local provider. Tool-call logs include provider/model, tool name, safe arguments, outcome, and result count, but never credentials. Mocked provider tests are not live-provider verification.

## Demo

Follow [DEMO_SCRIPT.md](./DEMO_SCRIPT.md) for a short walkthrough, including the clear-request and same-thread clarification flows.

## Tests

`pytest -q`

## Known limitations

- Arbeitnow's source coverage and pagination are limited; markets outside its coverage can return no matching postings.
- Salary percentiles and recommendations are withheld unless enough salaries have comparable currency and known pay periods.
- No exchange-rate conversion or candidate-supply/time-to-fill data is available; outlook is provisional, especially for small samples.
- `MemorySaver` state lasts only while the app process is running.
