import json
import statistics
from collections import Counter
from typing import Dict, List

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from .jobs import search_jobs
from .models import (
    BatchAnalysis, Confidence, HiringRequest, Insight, MarketBrief,
    Outlook, Recommendations, SearchPlan,
)
from .providers import create_chat_model
from .state import AgentState

load_dotenv()

SKILL_TERMS = [
    "python", "sql", "excel", "tableau", "power bi", "r", "javascript",
    "java", "aws", "azure", "gcp", "docker", "kubernetes", "postgres",
    "postgresql", "machine learning", "statistics", "communication",
    "project management", "salesforce", "sap", "react", "node.js",
]


def normalize_skill(skill: str) -> str:
    lower = skill.lower()
    if lower in {"postgres", "postgresql"}:
        return "PostgreSQL"
    if lower == "power bi":
        return "Power BI"
    if lower == "node.js":
        return "Node.js"
    return lower.title()


def ambiguous(request: Dict) -> tuple[bool, list[str]]:
    role = str(request.get("role", "")).strip()
    location = str(request.get("location", "")).strip()
    questions = []
    generic_roles = {"engineer", "developer", "manager", "analyst", "specialist", "consultant"}
    if role.lower() in generic_roles:
        questions.append("Which discipline or specialization do you mean for this role?")
    if location.lower() in {"texas", "california", "florida", "new york", "bangalore", "bengaluru"}:
        if location.lower() in {"texas", "california", "florida", "new york"}:
            questions.append("Do you mean a specific city or the whole state?")
    if len(role) < 3:
        questions.append("Please provide a more specific role title.")
    return bool(questions), questions[:3]


def intake_node(state: AgentState) -> Dict:
    request = HiringRequest.model_validate(state["request"])
    return {"request": request.model_dump(), "retry_count": 0, "postings": [], "batch_analyses": [], "answers": {}}


def clarify_node(state: AgentState) -> Dict:
    needs_clarification, questions = ambiguous(state["request"])
    if not needs_clarification:
        return {"questions": [], "answers": state.get("answers", {})}

    response = interrupt({"questions": questions})
    if isinstance(response, dict):
        answers = response
    elif isinstance(response, str):
        answers = {"answer": response}
    else:
        answers = {"answer": str(response)}

    request = dict(state["request"])
    answer_text = " ".join(str(value) for value in answers.values())
    if "discipline" in " ".join(questions).lower() or "specialization" in " ".join(questions).lower():
        if answer_text:
            request["role"] = f'{answer_text} {request["role"]}'
    if "city" in " ".join(questions).lower() and answer_text:
        request["location"] = answer_text
    return {"questions": questions, "answers": answers, "request": request}


def should_clarify(state: AgentState) -> str:
    if state.get("questions"):
        return "plan"
    needs_clarification, _ = ambiguous(state["request"])
    return "clarify" if needs_clarification else "plan"


def plan_node(state: AgentState) -> Dict:
    request = state["request"]
    role = request["role"]
    location = request["location"]
    variants = [role]
    if "data analyst" in role.lower():
        variants += ["Data Analyst", "Business Intelligence Analyst"]
    elif "engineer" in role.lower():
        variants += [role.replace("Engineer", "Engineering")]

    plan = SearchPlan(title_variants=list(dict.fromkeys(variants)), location=location, target_postings=30)

    model = create_chat_model()
    if model:
        try:
            bound = model.bind_tools([search_jobs])
            response = bound.invoke(
                f'Plan real job searches for role "{role}" in "{location}". '
                f'Call search_jobs for the best title once. Return a tool call, not prose.'
            )
            tool_calls = getattr(response, "tool_calls", [])
            if tool_calls:
                args = tool_calls[0].get("args", {})
                if args.get("title"):
                    plan.title_variants = [str(args["title"])] + plan.title_variants
                    plan.location = str(args.get("location") or location)
                    plan.title_variants = list(dict.fromkeys(plan.title_variants))
        except Exception:
            pass
    return {"search_plan": plan.model_dump()}


def dedupe_postings(postings: list) -> list:
    seen = set()
    unique = []
    for posting in postings:
        if "error" in posting:
            continue
        key = str(posting.get("url") or posting.get("id") or "").strip()
        if not key:
            key = f'{posting.get("title","")}|{posting.get("company","")}|{posting.get("location","")}'
        if key in seen:
            continue
        seen.add(key)
        unique.append(posting)
    return unique


def fetch_node(state: AgentState) -> Dict:
    plan = state["search_plan"]
    retry = state.get("retry_count", 0)
    results = []
    for title in plan["title_variants"]:
        fetched = search_jobs.invoke({"title": title, "location": plan["location"], "broad": retry > 0})
        if isinstance(fetched, list):
            results.extend(fetched)
    current = state.get("postings", [])
    combined = dedupe_postings(current + results)
    return {"postings": combined}


def should_retry(state: AgentState) -> str:
    target = state["search_plan"].get("target_postings", 30)
    count = len(state.get("postings", []))
    retry = state.get("retry_count", 0)
    if count >= target or retry >= 2:
        return "analyze"
    return "broaden"


def broaden_node(state: AgentState) -> Dict:
    retry = state.get("retry_count", 0) + 1
    plan = dict(state["search_plan"])
    plan["target_postings"] = max(10, plan.get("target_postings", 30) - 10)
    request_location = state["request"]["location"]
    plan["location"] = request_location
    plan["title_variants"] = [plan["title_variants"][0], plan["title_variants"][0].split()[0] if plan["title_variants"] else request_location]
    plan["title_variants"] = list(dict.fromkeys(value for value in plan["title_variants"] if value))
    return {"retry_count": retry, "search_plan": plan}


def extract_skills(postings: list) -> List[tuple[str, int]]:
    counts = Counter()
    descriptions = []
    for posting in postings:
        text = f'{posting.get("title", "")} {posting.get("description", "")}'.lower()
        found = set()
        for term in SKILL_TERMS:
            if term in text:
                found.add(normalize_skill(term))
        for skill in found:
            counts[skill] += 1
    return counts.most_common(10)


def annual_salary(posting: Dict) -> tuple:
    minimum = posting.get("salary_min")
    maximum = posting.get("salary_max")
    values = [value for value in (minimum, maximum) if isinstance(value, (int, float))]
    if not values:
        return None, posting.get("currency")
    midpoint = statistics.median(values)
    period = str(posting.get("salary_period") or "annual").lower()
    if period in {"hour", "hourly"}:
        midpoint *= 2080
    elif period in {"month", "monthly"}:
        midpoint *= 12
    elif period in {"week", "weekly"}:
        midpoint *= 52
    return midpoint, posting.get("currency")


def analyze_postings(postings: list) -> BatchAnalysis:
    skills = extract_skills(postings)
    employers = Counter(str(p.get("company") or "Unknown") for p in postings)
    top_employers = [name for name, _ in employers.most_common(5) if name != "Unknown"]

    salaries = []
    currencies = Counter()
    for posting in postings:
        value, currency = annual_salary(posting)
        if value is not None:
            salaries.append(value)
            if currency:
                currencies[str(currency)] += 1
    median = round(statistics.median(salaries), 2) if salaries else None
    low = high = None
    if len(salaries) >= 4:
        ordered = sorted(salaries)
        low = round(ordered[len(ordered) // 4], 2)
        high = round(ordered[(len(ordered) * 3) // 4], 2)
    pay_share = len(salaries) / len(postings) if postings else 0.0

    model = create_chat_model()
    if model and postings:
        try:
            structured = model.with_structured_output(BatchAnalysis)
            payload = [{k: p.get(k) for k in ("title", "company", "location", "description", "salary_min", "salary_max", "currency")} for p in postings[:200]]
            prompt = "Analyse these jobs. Count a skill once per posting and merge PostgreSQL/Postgres spelling. " + json.dumps(payload)[:180000]
            llm_result = structured.invoke(prompt)
            if llm_result.posting_count:
                return llm_result
        except Exception:
            pass

    return BatchAnalysis(posting_count=len(postings), top_employers=top_employers,
        median_salary=median, middle_50_low=low, middle_50_high=high,
        pay_disclosed_share=round(pay_share, 3),
        top_skills=[{"skill": skill, "count": count} for skill, count in skills])


def analyze_node(state: AgentState) -> Dict:
    postings = state.get("postings", [])
    batches = [postings[i:i + 200] for i in range(0, max(1, len(postings)), 200)] if postings else [[]]
    analyses = [analyze_postings(batch).model_dump() for batch in batches]
    return {"batch_analyses": analyses}


def confidence_for(count: int, consistency: float = 1.0) -> Confidence:
    if count >= 30 and consistency >= 0.7:
        return Confidence.HIGH
    if count >= 10:
        return Confidence.MEDIUM
    return Confidence.LOW


def analyze_merge(postings: list, analyses: list) -> MarketBrief:
    count = len(postings)
    skill_counts = Counter()
    employer_counts = Counter()
    salary_values = []
    pay_shares = []
    for analysis in analyses:
        for item in analysis.get("top_skills", []):
            skill_counts[str(item["skill"])] += int(item.get("count", 0))
        employer_counts.update(analysis.get("top_employers", []) or [])
        if analysis.get("median_salary") is not None:
            salary_values.append(float(analysis["median_salary"]))
        pay_shares.append(float(analysis.get("pay_disclosed_share", 0)))

    top_skills = [skill for skill, _ in skill_counts.most_common(5)]
    top_employers = [employer for employer, _ in employer_counts.most_common(5)]
    median = round(statistics.median(salary_values), 2) if salary_values else None
    pay_share = round(statistics.mean(pay_shares), 3) if pay_shares else 0.0

    role = "Unknown role"
    location = "Unknown location"
    # Parent state is unavailable here; callers enrich the summary externally.

    insights = []
    demand_confidence = confidence_for(count)
    insights.append(Insight(finding=f"{count} deduplicated postings form the observed market volume.", confidence=demand_confidence, postings_behind=count))
    if top_employers:
        insights.append(Insight(finding=f"Top visible employers include {', '.join(top_employers[:5])}.", confidence=confidence_for(count), postings_behind=count))
    else:
        insights.append(Insight(finding="Employer concentration could not be established from the returned records.", confidence=Confidence.LOW, postings_behind=count))

    currency = postings[0].get("currency") if postings else "unknown currency"
    if median is not None:
        salary_text = f"Observed median salary is {median:,.0f} {currency} per year."
    else:
        salary_text = "Salary data was not disclosed often enough to estimate a median."
    insights.append(Insight(finding=salary_text, confidence=confidence_for(len(postings), pay_share), postings_behind=count))

    if top_skills:
        insights.append(Insight(finding=f"Most requested skills include {', '.join(top_skills[:5])}.", confidence=confidence_for(count), postings_behind=count))

    if count < 10:
        outlook = Outlook.HARD_TO_FILL
        outlook_reason = "The sample is very thin, so scarcity cannot be separated from low search coverage."
    elif len(top_skills) >= 5:
        outlook = Outlook.COMPETITIVE
        outlook_reason = "Many postings signal a broad, competitive skills profile."
    else:
        outlook = Outlook.FAVOURABLE
        outlook_reason = "The available sample appears broad enough to support a normal hiring process."

    salary_band = f"Around {median:,.0f} {currency} per year" if median is not None else "Insufficient disclosed pay data"
    return MarketBrief(
        summary="",
        insights=insights,
        recommendations=Recommendations(suggested_title="", salary_band=salary_band, top_skills=top_skills[:5]),
        hiring_outlook=outlook,
        hiring_outlook_reason=outlook_reason,
        run_notes=[],
    )


def brief_node(state: AgentState) -> Dict:
    brief = analyze_merge(state.get("postings", []), state.get("batch_analyses", []))
    request = state["request"]
    count = len(state.get("postings", []))
    role = request["role"]
    location = request["location"]
    brief.summary = f"For {role} in {location}, {count} relevant, deduplicated postings were available for this brief. Evidence quality is {brief.insights[0].confidence.value.lower() if brief.insights else 'low'} and should be read against API and sample limitations."
    brief.recommendations.suggested_title = role

    retry = state.get("retry_count", 0)
    notes = [f"Postings analysed: {count}", f"Search broadenings used: {retry}"]
    if state.get("questions"):
        notes.append(f"Clarifying questions: {json.dumps(state['questions'])}")
        notes.append(f"Answers: {json.dumps(state.get('answers', {}), ensure_ascii=False)}")
    if count == 0:
        notes.append("No postings were available; verify public jobs API availability and the role/location.")
    if count < 30:
        notes.append("The posting sample is below the target of 30.")
    if not any(p.get("salary_min") or p.get("salary_max") for p in state.get("postings", [])):
        notes.append("No usable salary values were returned.")
    brief.run_notes = notes

    model = create_chat_model()
    if model:
        try:
            structured = model.with_structured_output(MarketBrief)
            prompt = (
                f'Produce a concise market brief for {role} in {location} using this exact evidence. '
                f'Count={count}; analyses={json.dumps(state.get("batch_analyses", []))}; '
                f'existing_skeleton={brief.model_dump_json()}. Preserve evidence counts and do not invent postings.'
            )
            brief = structured.invoke(prompt)
            brief.run_notes = notes
        except Exception:
            pass

    return {"brief": brief.model_dump()}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("intake", intake_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("plan", plan_node)
    graph.add_node("fetch", fetch_node)
    graph.add_node("broaden", broaden_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("brief", brief_node)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "clarify")
    graph.add_conditional_edges("clarify", should_clarify, {"clarify": "clarify", "plan": "plan"})
    graph.add_edge("plan", "fetch")
    graph.add_conditional_edges("fetch", should_retry, {"broaden": "broaden", "analyze": "analyze"})
    graph.add_edge("broaden", "fetch")
    graph.add_edge("analyze", "brief")
    graph.add_edge("brief", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
