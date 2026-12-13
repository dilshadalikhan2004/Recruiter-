import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from src.agent.graph import build_graph
from src.agent.models import MarketBrief

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market briefs from live job postings")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "paused" not in st.session_state:
    st.session_state.paused = False

with st.sidebar:
    st.subheader("Run controls")
    st.code(st.session_state.thread_id, language="text")

role = st.text_input("Role", value="Data Analyst")
location = st.text_input("Location", value="Bangalore")
seniority = st.text_input("Senioritiy (optional)", value="")
work_mode = st.selectbox("Work mode", ["Any", "Remote", "On-site", "Hybrid"])
currency = st.text_input("Preferred currency (optional)", value="")

graph = build_graph()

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
        st.session_state.paused = False
        if result.get("brief"):
            st.session_state.brief = result["brief"]

if "brief" in st.session_state:
    brief = MarketBrief.model_validate(st.session_state.brief)
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Market Brief")
        st.write(brief.summary)
        st.markdown("### Insights")
        for insight in brief.insights:
            st.markdown(f"**{insight.confidence.value}** · {insight.postings_behind} postings — {insight.finding}")
        st.markdown("### Hiring outlook")
        st.success(f"**{brief.hiring_outlook.value}** — {brief.hiring_outlook_reason}")
        st.markdown("### Recommendations")
        st.write(f"**Suggested title:** {brief.recommendations.suggested_title}")
        st.write(f"**Salary band:** {brief.recommendations.salary_band}")
        st.write(f"**Top skills:** {', '.join(brief.recommendations.top_skills)}")
    with right:
        st.markdown("### Run notes")
        for note in brief.run_notes:
            st.write(f"- {note}")

    st.divider()
    json_tab, markdown_tab = st.tabs(["JSON", "Markdown"])
    with json_tab:
        st.json(brief.model_dump())
    with markdown_tab:
        md = [f"# Market Brief: {brief.recommendations.suggested_title}", "", brief.summary, "", "## Insights"]
        md.extend([f"- **{item.confidence.value}** ({item.postings_behind} postings): {item.finding}" for item in brief.insights])
        md.extend(["", "## Hiring outlook", f"**{brief.hiring_outlook.value}:** {brief.hiring_outlook_reason}", "", "## Recommendations", f"- **Suggested title:** {brief.recommendations.suggested_title}", f"- **Salary band:** {brief.recommendations.salary_band}", f"- **Top skills:** {', '.join(brief.recommendations.top_skills)}", "", "## Run notes"])
        md.extend([f"- {note}" for note in brief.run_notes])
        st.code("\n".join(md), language="markdown")
