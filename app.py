import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from src.agent.graph import get_graph
from src.agent.models import MarketBrief

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("Talent Market Scout")
st.caption("Evidence-backed briefs from the public [Arbeitnow job board](https://www.arbeitnow.com/)")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "paused" not in st.session_state:
    st.session_state.paused = False

with st.sidebar:
    st.subheader("Run controls")
    st.code(st.session_state.thread_id, language="text")

role = st.text_input("Role", value="Data Analyst")
location = st.text_input("Location", value="Bangalore")
seniority = st.text_input("Seniority (optional)", value="")
work_mode = st.selectbox("Work mode", ["Any", "Remote", "On-site", "Hybrid"])
currency = st.text_input("Preferred currency (optional)", value="")

graph = get_graph()

if st.button("Start market brief", type="primary"):
    request = {
        "role": role.strip(),
        "location": location.strip(),
        "seniority": seniority.strip() or None,
        "work_mode": None if work_mode == "Any" else work_mode,
        "currency": currency.strip() or None,
    }
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    result = graph.invoke({"request": request}, config)
    interrupt_value = result.get("__interrupt__")
    if interrupt_value:
        st.session_state.paused = True
        st.session_state.interrupt = interrupt_value
        st.rerun()
    elif result.get("brief"):
        st.session_state.brief = result["brief"]
        st.session_state.postings = result.get("postings", [])

if st.session_state.paused:
    st.warning("A few clarifying details are needed.")
    interrupt_value = st.session_state.get("interrupt", [])
    payload = interrupt_value[0].value if hasattr(interrupt_value[0], "value") else interrupt_value
    questions = payload.get("questions", []) if isinstance(payload, dict) else list(payload)
    answers = {}
    for index, question in enumerate(questions):
        answers[f"answer_{index + 1}"] = st.text_input(question, key=f"answer_{index}")
    if st.button("Resume run"):
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        result = graph.invoke(Command(resume=answers), config)
        interrupt_value = result.get("__interrupt__")
        if interrupt_value:
            st.session_state.paused = True
            st.session_state.interrupt = interrupt_value
            st.rerun()
        else:
            st.session_state.paused = False
            if result.get("brief"):
                st.session_state.brief = result["brief"]
                st.session_state.postings = result.get("postings", [])

if "brief" in st.session_state:
    brief = MarketBrief.model_validate(st.session_state.brief)
    if any("Model selected and executed" in note for note in brief.run_notes):
        st.success("The model selected and executed the live jobs search tool.")
    else:
        st.info("Deterministic search fallback was used; no model-selected tool call completed.")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Market Brief")
        st.write(brief.summary)
        st.markdown("### Insights")
        for insight in brief.insights:
            st.markdown(f"**{insight.confidence.value}** · {insight.postings_behind} postings — {insight.finding}")
            st.caption(
                f"Evidence: {insight.evidence_explanation} "
                f"Coverage: {insight.evidence_coverage:.0%}."
            )
        st.markdown("### Hiring outlook")
        st.success(f"**{brief.hiring_outlook.value}** — {brief.hiring_outlook_reason}")
        st.markdown("### Recommendations")
        st.write(f"**Suggested title:** {brief.recommendations.suggested_title}")
        st.write(f"**Salary band:** {brief.recommendations.salary_band or 'Not enough comparable salary data'}")
        st.write(f"**Top skills:** {', '.join(brief.recommendations.top_skills) or 'Not enough evidence'}")
    with right:
        st.markdown("### Run notes")
        for note in brief.run_notes:
            st.write(f"- {note}")

    postings = st.session_state.get("postings", [])
    with st.expander(f"Retrieved job postings ({len(postings)})", expanded=bool(postings)):
        if postings:
            for posting in postings:
                title = posting.get("title") or "Untitled posting"
                company = posting.get("company") or "Unknown employer"
                posting_location = posting.get("location") or "Location not specified"
                url = posting.get("url")
                if url:
                    st.markdown(f"- [{title}]({url}) — {company}, {posting_location}")
                else:
                    st.markdown(f"- **{title}** — {company}, {posting_location}")
        else:
            st.write("The API returned no matching postings. No evidence was added to the report.")

    st.divider()
    json_tab, markdown_tab = st.tabs(["JSON", "Markdown"])
    with json_tab:
        st.json(brief.model_dump())
    with markdown_tab:
        md = [f"# Market Brief: {brief.recommendations.suggested_title}", "", brief.summary, "", "## Insights"]
        md.extend([
            f"- **{item.confidence.value}** ({item.postings_behind} postings): {item.finding} "
            f"Evidence: {item.evidence_explanation} Coverage: {item.evidence_coverage:.0%}."
            for item in brief.insights
        ])
        md.extend(["", "## Hiring outlook", f"**{brief.hiring_outlook.value}:** {brief.hiring_outlook_reason}", "", "## Recommendations", f"- **Suggested title:** {brief.recommendations.suggested_title}", f"- **Salary band:** {brief.recommendations.salary_band or 'Not enough comparable salary data'}", f"- **Top skills:** {', '.join(brief.recommendations.top_skills) or 'No skills could be established from the sample'}", "", "## Run notes"])
        md.extend([f"- {note}" for note in brief.run_notes])
        st.code("\n".join(md), language="markdown")
