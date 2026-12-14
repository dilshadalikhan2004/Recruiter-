# Architecture

The application uses a typed LangGraph `StateGraph`. State carries the validated request, clarification questions and answers, search plan, deduplicated postings, retry count, batch findings, warnings, and final Pydantic brief. Conditional edges choose clarification or direct planning and decide whether to broaden a fetch or proceed with available evidence. The compiled graph is cached for the Streamlit process so its `MemorySaver` checkpoint survives UI reruns.

# Human-in-the-loop

The clarification node calls `interrupt()` for ambiguous requests and resumes with `Command(resume=<answers>)` using the same thread ID. The role and location answers are mapped independently.

# Tool calling and analysis

Provider selection is explicit through `LLM_PROVIDER=auto|gemini|groq|ollama|none`. Auto chooses configured hosted providers in Gemini-then-Groq order; Ollama is selected only when requested. The planning model binds the `search_jobs` LangChain tool, and returned tool calls are executed. Missing configuration, initialization failures, invalid model responses, and invocation errors are recorded before deterministic fallback. Search retries are capped at two, remove seniority modifiers, and apply known title aliases while retaining core role terms and the requested location.

Each batch of at most 200 postings and its computed metrics is passed to the configured model using a Pydantic structured-output schema. The model returns one qualitative finding for demand, compensation, and skills, with supporting posting IDs; IDs are checked against the batch, and compensation evidence must have disclosed salary fields. The final brief includes only findings with valid evidence IDs. If a provider call or validation fails, those model findings are discarded and the deterministic analysis continues with a run-note warning.

Market figures remain computed deterministically from the deduplicated postings. Dates produce 7- and 30-day recency counts; employer totals and skills are counted from postings, with skills counted once per posting. Known hourly, weekly, and monthly salary values are annualized. Currency groups are never combined, percentiles use the global salary records rather than batch medians, and salary recommendations are omitted without enough comparable data. Batches remain capped at 200 postings.

Every insight includes its supporting-posting count, an evidence explanation, and relevant-field coverage. Confidence is High at 30 or more supporting postings with at least 70% coverage, Medium at 10 or more with at least 30%, and Low otherwise. Coverage is dimension-specific: valid source dates for recency, known employer names for employer distribution, recognized skill mentions for skills, and comparable salary records for compensation. Salary disclosure share and comparable-salary coverage are reported separately. Undated postings are excluded from recency counts rather than presented as zero recent jobs; empty samples report recency and salary coverage as unavailable.

The reproducible samples in `samples/clear_request/` and `samples/ambiguous_request/` were captured from the running graph with `LLM_PROVIDER=none`. Both returned zero matches in the captured five-page API scan, which was marked truncated because pagination continued beyond the configured cap; neither sample claims the broader market has no openings. The ambiguous run records the Engineer/Texas questions, Software and whole-state answers, and same-thread resume. See `DEMO_SCRIPT.md` for the walkthrough.

# Failure modes

Arbeitnow failures are recorded in run notes. The public source can return few or no postings for markets outside its coverage, and salary fields may be absent. Small datasets receive low confidence; the required outlook enum uses a clearly marked provisional `Competitive` label when candidate supply or time-to-fill evidence is unavailable. Tool-selection or structured-analysis model calls that fail use deterministic fallback for that phase; the selected model provider is not dynamically switched at runtime. Live provider integration must be verified separately; mocked tests alone do not establish it.

# Next steps

Add broader source coverage, scheduled refreshes, approval/editing of the search plan, LangGraph `Send` batch parallelism, LangGraph Store preferences, persistent citation records, and reliable candidate-supply/time-to-fill data before making stronger hiring-outlook claims.
