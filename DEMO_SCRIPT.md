# Talent Market Scout Demo

This is a 2–3 minute walkthrough of a clear request, clarification/resume, and the evidence-backed output.

## Preparation

From the project directory, install the dependencies and start Streamlit with model calls disabled:

```powershell
py -m pip install -r requirements.txt
$env:LLM_PROVIDER = "none"
py -m streamlit run app.py
```

Open the local URL printed by Streamlit. This mode still searches the public Arbeitnow API through the LangChain tool and uses deterministic analysis; it does not require an LLM key.

## Walkthrough

1. Submit **Data Analyst** in **Bangalore** without optional details. This is a clear request, so the graph should skip clarification, plan the search, retrieve and deduplicate matching postings, and produce a brief. The captured run found no matches within its five-page scan. Its run notes mark the scan as truncated; do not interpret zero matches in this sample as proof that no jobs exist across the whole market.
2. Submit **Engineer** in **Texas**. The graph should pause for role specialization and geographic scope.
3. Answer **Software** for the specialization and **whole state** for the scope. The graph should resume on the same thread, retain Texas as the location, then search and produce a brief.
4. Review the report's per-insight confidence, evidence count, coverage explanation, salary limitation, provisional hiring outlook, and run notes. Open the JSON and Markdown views to compare the structured and readable outputs.
5. Compare the UI with the captured [clear-request sample](./samples/clear_request/brief.md) and [ambiguous-request sample](./samples/ambiguous_request/brief.md), including each folder's `run_metadata.json` and `postings.json`.

## What to call out

- Search is limited to five linked API pages per cache refresh and at most two broadening retries. The sample records the API's pagination truncation.
- No model-selected tool call or LLM analysis is claimed in this run; the tool executes through deterministic fallback.
- Missing posting dates are unavailable evidence, not zero recent jobs. Salary coverage is not estimated when no salary is disclosed or comparable.
- Candidate supply and time-to-fill are not available from this source, so **Competitive** is explicitly provisional.
