# Architecture

The application uses a typed LangGraph `StateGraph`. State carries the request, clarification questions and answers, search plan, postings, retry count, batch findings, and final Pydantic brief. Conditional edges choose clarification or direct planning and decide whether to broaden a fetch or proceed with available evidence.

# Human-in-the-loop

The clarification node calls `interrupt()` for ambiguous requests and resumes with `Command(resume=<answers>)` on the same thread. `MemorySaver` preserves state across the pause.

# Failure modes

Arbeitnow failures return structured error records rather than exceptions. Missing salaries produce low-confidence directional salary findings. Small datasets remain usable but are explicitly caveated. Provider failures fall back across Gemini, Groq, and Ollama. No posting-level evidence is invented.

# Next steps

Add scheduled refreshes, exchange-rate normalization, approval/editing of the search plan, LangGraph `Send` batch parallelism, LangGraph Store preferences, and persistent citation records.
