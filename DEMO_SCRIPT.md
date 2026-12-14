# Talent Market Scout Demo

This is a 2–3 minute walkthrough of a clear request, clarification/resume, and the evidence-backed output.

## Preparation

From the project directory, install the dependencies and start Streamlit with automatic provider selection:

```powershell
py -m pip install -r requirements.txt
$env:LLM_PROVIDER = "auto"
py -m streamlit run app.py
```

Open the local URL printed by Streamlit. With a configured hosted provider, the graph uses the LLM for tool selection and analysis; if no provider is configured or a call fails, it reports the issue and uses deterministic fallback. Configure a provider key to demonstrate model-selected tool calling.

## Walkthrough

1. Submit **Data Analyst** in **Germany** without optional details. This is a clear request, so the graph should skip clarification and produce a brief. The captured run found no matches within its five-page scan. Its run notes mark the scan as truncated; do not interpret zero matches as proof that no jobs exist across the whole market.
2. Submit **Engineer** in **Germany**. The graph should pause to ask which discipline or specialization you mean; the location is already specific.
3. Answer **Software**. The graph should resume on the same thread and search for Software Engineer postings in Germany. The captured run found two matches.
4. Review the report's per-insight confidence, evidence count, coverage explanation, salary limitation, provisional hiring outlook, and run notes. Open the JSON and Markdown views to compare the structured and readable outputs.
5. Compare the UI with the captured [clear-request sample](./samples/clear_request/brief.md) and [ambiguous-request sample](./samples/ambiguous_request/brief.md), including each folder's `run_metadata.json` and `postings.json`.

## What to call out

- Search is limited to five linked API pages per cache refresh and at most two broadening retries. The sample records the API's pagination truncation.
- No model-selected tool call or LLM analysis is claimed in this run; the tool executes through deterministic fallback.
- Missing posting dates are unavailable evidence, not zero recent jobs. Salary coverage is not estimated when no salary is disclosed or comparable.
- Candidate supply and time-to-fill are not available from this source, so **Competitive** is explicitly provisional.
