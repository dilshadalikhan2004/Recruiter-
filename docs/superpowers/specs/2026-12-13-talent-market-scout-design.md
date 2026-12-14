# Talent Market Scout Agent Design

## Goal

Build a human-in-the-loop market research agent that turns a hiring request into a traceable, structured market brief using public Arbeitnow postings.

## Architecture

A typed LangGraph `StateGraph` orchestrates intake, clarification, search planning, fetching, retry routing, batched analysis, and brief generation. The compiled graph is cached for the Streamlit process; `MemorySaver` checkpoints each thread so the user can resume after the UI reruns.

## State

State contains typed request fields, clarification questions and answers, search-plan fields, normalized postings, whether a model-selected tool call ran, retry count, batch analyses, warnings, and the final Pydantic brief.

## Human-in-the-loop

For ambiguous role/location input, the clarification node calls `interrupt()` and returns targeted questions. The UI resumes using `Command(resume=<answers>)` and the same thread ID. Role and location responses are mapped separately.

## Search

The public Arbeitnow search is exposed as a LangChain `@tool`. When a model is configured, the planner binds the tool, receives tool-call arguments, and executes the tool call. If no provider is available or the model fails to produce a usable call, the graph uses a deterministic search plan and records the fallback. Duplicate postings are removed by URL or stable ID. At most two retries broaden title matching while retaining the requested location filter. Location evidence distinguishes an exact advertised city from a known city-name variant and from an explicitly regional remote posting; a country-wide remote listing is never labeled an exact city match.

## Analysis

Postings are processed in batches of no more than 200. Skill counts are summed across batches, counting each normalized skill once per posting. Demand recency is measured over 7 and 30 days, and employer totals are counted from the deduplicated postings. Salary statistics are recomputed from all individual postings rather than merged batch medians. Known hourly, weekly, and monthly salary values are annualized; mixed currencies are never pooled or converted. The report includes salary quartiles and a recommended salary band only when enough comparable salaries are available. Missing or sparse salaries produce no fabricated recommendation.

Confidence is High for at least 30 supporting postings with at least 70% evidence coverage, Medium for at least 10 supporting postings with at least 30% coverage, and Low otherwise. Coverage is the share of the analyzed sample with the fields relevant to that finding (such as usable posting dates for recency or comparable salaries for compensation). LLM findings are limited by their validated cited-posting IDs. If candidate-supply and time-to-fill evidence is unavailable, the required `Competitive` outlook is clearly marked provisional.

## Output

The final Pydantic brief contains a two-sentence summary, insights with confidence and posting counts, recommendations, exactly one hiring-outlook enum and a reason, and run notes. Streamlit renders it as JSON and readable Markdown.

## Providers

Provider choice must be explicit and validated while preserving Gemini, Groq, and Ollama support. Automatic selection may choose among explicitly configured hosted providers; Ollama is selected only when requested. An absent provider uses deterministic fallback, while initialization and invocation failures for a configured provider are surfaced in developer logs and run notes. The workflow does not silently switch provider mid-run.

## Limitations and errors

Arbeitnow is a public, no-key source with variable geographical coverage and limited salary fields. The implementation follows pagination links, scans at most five pages per refresh, filters by title and advertised location, and records the data source and assumptions. HTTP, timeout, malformed JSON, empty results, rate-limit, and insufficient-data cases are represented in run notes rather than converted to invented findings. `MemorySaver` checkpoints last only for the lifetime of the app process.

## Audit-driven completion

The existing application architecture is retained; this work does not replace the Streamlit UI, StateGraph, `MemorySaver`, LangChain `@tool`, Pydantic output, or public Arbeitnow source. Changes are limited to verified gaps in API pagination, clarification validation, provider status reporting, evidence/confidence consistency, reproducible samples, and directly related tests and documentation.

### Behavior and evidence invariants

- Follow the API-provided `links.next` pagination target safely and stop at the existing page limit. Keep raw records, unique records, and filter-stage counts observable without logging credentials.
- Log provider/model selection, requested tool name and arguments, execution outcome, result count, and failure category. Never include API keys in diagnostics.
- Preserve the advertised location and a location-match classification. Include remote postings for a requested region only when the source explicitly identifies that region; keep country-wide remote availability distinct from an exact city match.
- A resumed clarification must not continue with unresolved required answers. Preserve the same thread and checkpoint; if answers are still vague or empty, ask only the unresolved question(s) again.
- Provider selection and failure notes must distinguish an intentionally unconfigured model, a configured provider that fails initialization, and a provider whose endpoint fails during invocation. Deterministic fallback remains available and explicitly labeled.
- Every market claim remains traceable to retrieved postings or deterministic calculations. Confidence wording and thresholds in code, output, and documentation must agree. Zero results keep salary coverage unavailable and outlook explicitly provisional.
- Sample artifacts may contain only verifiable source evidence. Preserve genuine zero-result outcomes and label the scope/date of each source probe; never manufacture a successful result.
- Do not read or expose `.env` values. Without a separately authorized provider test, report live LLM integration as unverified.

### Verification

Add focused regression tests for pagination-link handling, exact/variant/remote location classifications, incomplete clarification resumes, provider configuration/failure distinctions, safe tool diagnostics, report evidence and confidence consistency, and sample metadata. Run the existing full test suite, compilation, diff checks, and a non-credentialed Streamlit startup check. Use mocked provider tests for local coverage; do not describe them as live integration.
