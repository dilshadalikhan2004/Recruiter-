# Talent Market Scout Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans.

**Goal:** Build a working LangGraph/LangChain talent market scout with an interruptible Streamlit interface.

**Architecture:** Typed Pydantic models feed a LangGraph StateGraph with conditional clarification and retry routes. Arbeitnow is exposed through a LangChain tool and provider fallbacks supply model-based planning and analysis.

**Tech Stack:** Python, LangGraph, LangChain, Pydantic, Arbeitnow, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-talent-market-scout-design.md`

## Global Constraints

- LangGraph StateGraph, typed state, interrupt(), Command(resume=...), and MemorySaver are mandatory.
- Use one real jobs API tool: the public Arbeitnow API.
- Output briefs through Pydantic and render them as JSON and Markdown.
- Use at most two broadened fetch retries.
- Preserve traceability: insight posting counts and run assumptions.

---

### Task 1: Scaffold and typed models
Create the dependency manifest, environment template, Pydantic models, and state schema. Add tests for brief validation and state defaults.

### Task 2: Jobs API tool
Create the `@tool` Arbeitnow search with normalized postings, deduplication, and graceful API failure data.

### Task 3: Graph orchestration
Implement all graph nodes and conditional edges: clarification, planning, fetching, retry, batching, and final brief generation.

### Task 4: Streamlit interface
Create an interface that starts runs, collects clarification answers, resumes the same thread, and renders JSON and Markdown.

### Task 5: Samples and documentation
Create clear and ambiguous sample briefs, README setup instructions, environment example, write-up, and limitations.

### Task 6: Verification
Run pytest and Streamlit smoke checks; document any unavailable live API credentials.
