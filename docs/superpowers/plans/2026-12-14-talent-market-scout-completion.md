# Talent Market Scout Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close verified assessment gaps in the existing Talent Market Scout while preserving its Streamlit, LangGraph, LangChain, Pydantic, and Arbeitnow architecture.

**Architecture:** Keep the existing graph and source; strengthen the pagination, provider selection, clarification-resume, evidence/report, and sample/documentation boundaries. Deterministic calculations remain authoritative, while configured LLM calls stay optional and explicitly reported.

**Tech Stack:** Python 3.11+, LangGraph, LangChain, Pydantic 2, Streamlit, httpx, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-talent-market-scout-design.md`

## Global Constraints

- Preserve the current Streamlit application, typed LangGraph `StateGraph`, `interrupt()`, `Command(resume=...)`, same-thread checkpointing, `MemorySaver`, LangChain `@tool`, Pydantic report, and public Arbeitnow source.
- The jobs API remains real and no-key; never fabricate postings, employer names, dates, URLs, salary values, or market claims.
- Search uses API pagination links, observes the existing five-page limit, deduplicates results, and performs no more than two broadening retries.
- Analysis batches contain at most 200 postings; do not merge batch medians in place of recomputing from individual records.
- Never read, print, transmit, or use credentials from `.env`; mark live LLM integration pending unless separately and safely authorized.
- Preserve the actual zero-result case and existing genuine live sample evidence; keep sample and report claims traceable to captured postings.
- Do not commit or push changes.

---

### Task 1: Follow pagination and classify location evidence

**Files:**
- Modify: `src/agent/jobs.py`
- Modify: `src/agent/models.py`
- Modify: `src/agent/state.py`
- Test: `tests/test_jobs.py`
- Modify: `README.md`

**Interfaces:**
- `search_arbeitnow(title: str, location: str, broad: bool = False, broadening_level: int = 0) -> list` remains the search implementation.
- Keep `_MAX_ARBEITNOW_PAGES` at five.
- Fetch page one from the fixed Arbeitnow endpoint; subsequent requests use the response's `links.next` URL after validating that it points to the same HTTPS host and endpoint.
- Preserve `location_match` on normalized results with values that distinguish exact city, known variant, explicitly regional remote, country-wide remote, and no match. A country-wide remote record is never counted as an exact city match.

```python
LocationMatch = Literal[
    "exact_city",
    "known_variant",
    "regional_remote",
    "countrywide_remote",
    "none",
]
```

- [ ] **Step 1: Add failing pagination and location tests**

Add a test whose first response points to a non-sequential `links.next` URL and assert the next HTTP request uses that exact safe URL. Add a second test with a next URL on an untrusted host and assert it is rejected without making a request to that host. Keep a five-page-limit assertion. Add fixture cases for exact Bangalore, Bengaluru alias, an explicit Remote/India record, a country-wide remote record without city availability, and unrelated Berlin; assert distinct location-match classifications and no false Bangalore city match.

```python
assert requested_urls == [
    "https://www.arbeitnow.com/api/job-board-api",
    "https://www.arbeitnow.com/api/job-board-api?page=3&cursor=next",
]
```

- [ ] **Step 2: Run the API behavior tests and verify the expected failures**

Run: `py -m pytest tests/test_jobs.py -k "pagination or location" -q`

Expected: link traversal fails because the current implementation increments an integer page number, and the location classification assertions fail because normalized records do not distinguish match types.

- [ ] **Step 3: Implement safe next-link traversal and location classification**

Change the cached page fetcher to accept a URL, validate pagination targets against the fixed HTTPS host and API path, follow each accepted `links.next`, and stop when there is no next link or the five-page cap is reached. Add a focused location classifier based only on the advertised location and explicit remote/region fields present in actual source records. Preserve exact, city-alias, regional-remote, and country-wide-remote categories in normalized results; never infer a city match from country-only text. Preserve the existing timeout, rate-limit cooldown, cache TTL, response-shape validation, and raw/unique/title/location/final-count diagnostics.

- [ ] **Step 4: Run all jobs API tests**

Run: `py -m pytest tests/test_jobs.py -q`

Expected: PASS, including pagination, timeout, malformed JSON/pagination, rate limits, deduplication, title, exact/variant/remote location, and retry-limit cases.

- [ ] **Step 5: Update the API documentation**

Document that the implementation follows validated API pagination links and scans at most five pages per refresh. Explain the exact/variant/remote location categories and keep the source-coverage limitation explicit.

---

### Task 2: Make provider selection and failure states explicit

**Files:**
- Modify: `src/agent/providers.py`
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `WRITEUP.md`
- Test: `tests/test_providers.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Add `ProviderConfigurationError`, a `RuntimeError` subtype with a credential-safe message.
- Keep `create_chat_model()` as the provider factory; it returns `None` only when model use is intentionally disabled or no provider is configured.
- Support explicit `LLM_PROVIDER=auto|gemini|groq|ollama|none`. In `auto`, choose configured hosted providers in documented order; select Ollama only when explicitly requested.

```python
provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
if provider == "none":
    return None
if provider not in {"auto", "gemini", "groq", "ollama"}:
    raise ProviderConfigurationError("LLM_PROVIDER must be auto, gemini, groq, ollama, or none")
```

- [ ] **Step 1: Add failing provider selection tests**

Test `none` and auto-without-hosted-credentials return no model, explicit Gemini/Groq without required keys raise a safe `ProviderConfigurationError`, an explicitly selected Ollama constructs `ChatOllama`, and configured provider initialization failures do not silently select another provider. Also test that a model `NotFoundError`/HTTP 404 produces an actionable run note and deterministic fallback without exposing credentials, and that tool logs include the requested name/arguments and result count but never the configured key. Use fake modules; do not make network calls.

- [ ] **Step 2: Run provider tests and verify the expected failures**

Run: `py -m pytest tests/test_providers.py -q`

Expected: new selection and error tests fail against the current implicit Gemini → Groq → Ollama fallback.

- [ ] **Step 3: Implement explicit provider selection**

Validate `LLM_PROVIDER`, validate required settings before importing/constructing the selected integration, raise a safe actionable error for invalid selection or missing required key, and do not include secret values in exceptions or logs. Preserve Groq base URL normalization and existing model defaults.

- [ ] **Step 4: Record provider failure categories in graph run notes**

Update `plan_node` and `analyze_node` to distinguish no configured provider, initialization/configuration failure, and invocation failure. Add credential-safe structured logs for provider/model, tool-call request, tool name and arguments, execution outcome, result count, and failure category. Preserve deterministic fallback and record the selected provider/model only when known. Do not silently switch providers during a run.

- [ ] **Step 5: Run provider and graph tests**

Run: `py -m pytest tests/test_providers.py tests/test_graph.py -q`

Expected: PASS, including secret-redaction and deterministic-fallback tests.

- [ ] **Step 6: Update environment and provider documentation**

Add `LLM_PROVIDER=auto` and the documented selection options to `.env.example`; explain explicit Ollama selection, deterministic fallback, and that mocked provider tests are not live verification.

---

### Task 3: Re-prompt on unresolved clarification and preserve resume state

**Files:**
- Modify: `src/agent/graph.py`
- Modify: `src/agent/state.py`
- Modify: `app.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Keep the graph's `interrupt()` pause and `Command(resume=...)` resume on the same `thread_id`.
- Clarification answers remain keyed as `answer_1`, `answer_2`, etc.; request fields remain `role` and `location`.
- Repeated pauses expose only unresolved questions and retain earlier valid answers.

```python
def unresolved_questions(request: dict[str, str]) -> list[str]:
    needs_clarification, questions = ambiguous(request)
    return questions if needs_clarification else []
```

- [ ] **Step 1: Add failing tests for blank and vague clarification answers**

Test a blank specialization response and a non-specific answer such as “not sure”; both must leave the graph paused with a targeted unresolved question instead of searching with a generic role. Test that a valid role answer and valid location answer are preserved when another answer needs clarification.
Test that “whole state” is accepted for Texas and resolves to the original Texas location rather than replacing it with the literal phrase “whole state.”

- [ ] **Step 2: Run the clarification tests and verify the expected failure**

Run: `py -m pytest tests/test_graph.py -k clarification -q`

Expected: the current flow proceeds to planning after the first resume even when required answers remain unresolved.

- [ ] **Step 3: Implement clarification answer validation**

Separate answer normalization from request mutation. Validate that a specialization adds meaningful role information and that a requested location clarification is non-empty and specific enough to resolve the question. Re-interrupt with only unresolved questions, preserve already accepted values, and add an explicit run note when clarification is completed.

- [ ] **Step 4: Handle repeated interrupts in Streamlit**

In the resume branch, inspect `__interrupt__` before clearing `paused`. If another clarification is requested, store the returned interrupt payload, keep the same thread ID, and rerun the UI. Store the final brief only after the graph completes.

- [ ] **Step 5: Run graph and UI-focused tests**

Run: `py -m pytest tests/test_graph.py -q`

Expected: PASS, including same-thread resume, no repeated answered questions, valid role/location mapping, retry cap, and model-selected tool flow.

---

### Task 4: Align report evidence, confidence, and calculations

**Files:**
- Modify: `src/agent/models.py`
- Modify: `src/agent/graph.py`
- Test: `tests/test_models.py`
- Test: `tests/test_market_analysis.py`
- Test: `tests/test_samples.py`
- Modify: `README.md`
- Modify: `WRITEUP.md`

**Interfaces:**
- Keep `MarketBrief` as the validated JSON/Markdown report model.
- Every `Insight` includes its finding, confidence, supporting-posting count, and a concise evidence explanation.
- Confidence thresholds follow the spec: High requires at least 30 supporting postings and at least 70% relevant-field coverage; Medium requires at least 10 and at least 30%; otherwise Low.

```python
class Insight(BaseModel):
    finding: str
    confidence: Confidence
    postings_behind: int = Field(ge=0)
    evidence_explanation: str = Field(min_length=8)
    evidence_coverage: float = Field(ge=0, le=1)
```

- [ ] **Step 1: Add failing report-schema and confidence tests**

Test that every final insight validates with a non-empty evidence explanation, that coverage at 29/30 postings remains below High, that insufficient relevant fields lower confidence, and that zero-result salary coverage remains unavailable with a provisional outlook.

- [ ] **Step 2: Run focused analysis tests and verify the expected failure**

Run: `py -m pytest tests/test_models.py tests/test_market_analysis.py -q`

Expected: new evidence-explanation and coverage-threshold tests fail because `Insight` currently has no evidence explanation or coverage field.

- [ ] **Step 3: Add evidence metadata without moving factual calculations into the LLM**

Extend `Insight` with validated evidence explanation and coverage fields; update deterministic and LLM-derived insight construction. Calculate coverage from the fields relevant to each finding (dates for recency, known employer values for employer distribution, skill mentions for skills, and comparable salary values for compensation). Keep all salary and count arithmetic deterministic.

- [ ] **Step 4: Correct batch merging and report language where tests expose discrepancies**

Ensure skills remain counted once per posting across batches, salary percentiles are recomputed from all comparable individual records, unknown salary periods are excluded, currencies are never pooled, and no empty sample emits a 0% disclosure rate. Keep hiring outlook provisional when candidate supply or time-to-fill evidence is absent.

- [ ] **Step 5: Run analysis, model, and graph regression tests**

Run: `py -m pytest tests/test_models.py tests/test_market_analysis.py tests/test_graph.py -q`

Expected: PASS, including malformed LLM output, unsupported salary claims, zero salary records, mixed currencies, and >200-posting batches.

- [ ] **Step 6: Align methodology documentation with implemented thresholds**

Update README and write-up confidence definitions and salary coverage explanations to match code exactly. Keep explicit limitations on source coverage and candidate-supply/time-to-fill evidence.

---

### Task 5: Produce reproducible, genuine sample artifacts and assessment documentation

**Files:**
- Create: `samples/clear_request/request.json`
- Create: `samples/clear_request/questions.json`
- Create: `samples/clear_request/brief.json`
- Create: `samples/clear_request/brief.md`
- Create: `samples/clear_request/run_metadata.json`
- Create: `samples/ambiguous_request/request.json`
- Create: `samples/ambiguous_request/questions.json`
- Create: `samples/ambiguous_request/brief.json`
- Create: `samples/ambiguous_request/brief.md`
- Create: `samples/ambiguous_request/run_metadata.json`
- Modify: `tests/test_samples.py`
- Modify: `README.md`
- Modify: `WRITEUP.md`
- Create: `DEMO_SCRIPT.md`

**Interfaces:**
- The clear sample uses Data Analyst / Bangalore and proceeds without clarification.
- The ambiguous sample uses Engineer / Texas and records the clarifying questions, answers, and same-thread resume.
- `run_metadata.json` records capture time, source, execution mode, pages or evidence limits, and tool-call status. Sample JSON is validated by `MarketBrief`.

```python
class RunMetadata(TypedDict):
    captured_at: str
    source: str
    execution_mode: Literal["live_tool_call", "deterministic_fallback"]
    pages_checked: list[int]
    tool_call_executed: bool
    resumed_on_same_thread: bool
```

- [ ] **Step 1: Add failing sample-structure and provenance tests**

Test that both directories contain the five requested files, both brief JSON files validate, sample inputs match their required requests, the clear request has no clarification questions, the ambiguous request records same-thread resume, and every non-empty posting claim has a corresponding source URL in metadata/evidence.

- [ ] **Step 2: Run sample tests and verify the expected failure**

Run: `py -m pytest tests/test_samples.py -q`

Expected: tests fail because current files are flat and do not contain the requested request/questions/run-metadata layout.

- [ ] **Step 3: Capture the clear request using the public API without a model**

Run a deterministic graph invocation for Data Analyst / Bangalore with the model factory disabled in the capture process. Record actual API results and limitations. If the source returns zero postings, keep the zero-result brief and do not convert the existing unrelated successful run into a Bangalore success.

- [ ] **Step 4: Capture the ambiguous request with a same-thread resume**

Run Engineer / Texas, record the actual questions, resume with explicit role/location answers on the same thread, and record actual results. If there are no postings, preserve that outcome.

- [ ] **Step 5: Preserve the existing genuine live sample as supplemental evidence**

Retain its original captured job URLs and tool-call metadata. Do not relabel its Senior Engineer / Berlin request as Data Analyst / Bangalore. Link it as a separate supplemental live example only if its source evidence remains internally consistent.

- [ ] **Step 6: Update sample tests and repository navigation**

Validate the new nested sample briefs and each posting's location classification, repair README/Markdown links, and update tests to use the nested directories as canonical. Keep the existing flat samples as historical compatibility snapshots and do not rewrite their captured facts.

- [ ] **Step 7: Add the assessment README details and short demo script**

Document the architecture diagram, typed state fields, node responsibilities, interrupt/resume thread behavior, API/tool flow, provider setup, analysis methodology, Windows PowerShell setup/run/test commands, known limitations, and a concise 2–3 minute demo sequence.

- [ ] **Step 8: Run sample and documentation-linked tests**

Run: `py -m pytest tests/test_samples.py -q`

Expected: PASS with no fabricated posting or provider claims.

---

### Task 6: Full verification and final readiness report

**Files:**
- Test: all `tests/`
- Validate: `app.py`, `src/`, `samples/`

- [ ] **Step 1: Run targeted unit tests**

Run: `py -m pytest tests/test_jobs.py tests/test_providers.py tests/test_graph.py tests/test_market_analysis.py tests/test_models.py tests/test_samples.py -q`

Expected: all selected tests pass.

- [ ] **Step 2: Run compilation and diff checks**

Run: `py -m compileall -q app.py src tests`

Run: `git diff --check`

Expected: both commands exit successfully.

- [ ] **Step 3: Run the full test suite**

Run: `py -m pytest -q`

Expected: report the actual passed, failed, and skipped counts; do not infer them from earlier runs.

- [ ] **Step 4: Smoke-test Streamlit startup without triggering a model call**

Run this from the repository root; it starts on port 8503, verifies the page, and terminates only the process it started:

```powershell
$python = (py -c "import sys; print(sys.executable)").Trim()
$server = Start-Process -FilePath $python -ArgumentList "-m streamlit run app.py --server.headless true --server.port 8503" -PassThru
try {
    Start-Sleep -Seconds 5
    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://localhost:8503"
    if ($response.StatusCode -ne 200) { throw "Streamlit returned HTTP $($response.StatusCode)" }
}
finally {
    Stop-Process -Id $server.Id -ErrorAction SilentlyContinue
}
```

Do not invoke the app's search action.

- [ ] **Step 5: Record limitations honestly**

Report the overall readiness verdict, root causes for API/provider failures, files changed, graph and salary behavior verified, live API and LLM status, sample outcomes, actual test pass/fail counts, limitations, exact Windows commands to run the app, and next steps before public repository submission. State whether the public API was queried during sample capture, and that live LLM tool selection remains unverified because `.env` was not inspected or used. Distinguish mocked provider tests from a real provider run.
