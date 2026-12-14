import json
import logging
import os
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from typing import Dict, List

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from .jobs import search_jobs
from .models import (
    BatchAnalysis, Confidence, HiringRequest, Insight, LLMBatchAnalysis, MarketBrief,
    Outlook, Recommendations, SearchPlan,
)
from .providers import ProviderConfigurationError, create_chat_model
from .state import AgentState

load_dotenv()

logger = logging.getLogger(__name__)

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


def _pending_clarification_questions(
    request: Dict,
    answers: Dict[str, str],
) -> list[str]:
    _, questions = ambiguous(request)
    if answers.get("location_scope"):
        questions = [
            question
            for question in questions
            if "specific city" not in question.lower()
        ]
    return questions


def _is_specific_role_answer(answer: str, role: str) -> bool:
    words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    vague_words = {
        "a", "an", "any", "anything", "don", "general", "i", "know", "maybe",
        "not", "other", "sure", "t", "the", "whatever", "which",
    }
    if not words or not words.difference(vague_words):
        return False
    role_words = re.findall(r"[a-z0-9]+", role.lower())
    role_anchor = role_words[-1] if role_words else ""
    role_aliases = {
        "engineer": {"engineer", "engineering"},
        "developer": {"developer", "engineering"},
        "analyst": {"analyst"},
        "manager": {"manager"},
        "specialist": {"specialist"},
        "consultant": {"consultant"},
    }.get(role_anchor, {role_anchor})
    return bool(words.difference(vague_words | role_aliases))


def _apply_clarification_answers(
    request: Dict,
    questions: list[str],
    response: object,
    answers: Dict[str, str],
) -> tuple[Dict, Dict[str, str]]:
    if isinstance(response, dict):
        submitted = response
    elif isinstance(response, str):
        submitted = {"answer_1": response}
    else:
        submitted = {"answer_1": str(response)}

    updated_request = dict(request)
    updated_answers = dict(answers)
    whole_state_answers = {"whole state", "the whole state", "entire state", "statewide"}
    vague_answers = {"not sure", "unsure", "i don't know", "i dont know", "anywhere", "somewhere"}
    for index, question in enumerate(questions, start=1):
        answer = str(submitted.get(f"answer_{index}", "")).strip()
        if not answer:
            continue
        lowered = question.lower()
        normalized = " ".join(re.findall(r"[a-z0-9']+", answer.lower()))
        if "discipline" in lowered or "specialization" in lowered:
            if not _is_specific_role_answer(answer, str(updated_request["role"])):
                continue
            role_words = re.findall(r"[a-z0-9]+", str(updated_request["role"]).lower())
            answer_words = set(re.findall(r"[a-z0-9]+", answer.lower()))
            role_anchor = role_words[-1] if role_words else ""
            role_aliases = {
                "engineer": {"engineer", "engineering"},
                "developer": {"developer", "engineering"},
                "analyst": {"analyst"},
                "manager": {"manager"},
                "specialist": {"specialist"},
                "consultant": {"consultant"},
            }.get(role_anchor, {role_anchor})
            updated_request["role"] = (
                answer
                if role_aliases.intersection(answer_words)
                else f"{answer} {updated_request['role']}"
            )
            updated_answers["role_specialization"] = answer
        elif "city" in lowered or "whole state" in lowered:
            if normalized in vague_answers:
                continue
            if normalized in whole_state_answers or normalized == str(updated_request["location"]).lower():
                updated_answers["location_scope"] = "whole state"
                updated_answers["location"] = str(updated_request["location"])
            else:
                updated_request["location"] = answer
                updated_answers["location_scope"] = "specific location"
                updated_answers["location"] = answer
    return updated_request, updated_answers


def intake_node(state: AgentState) -> Dict:
    request = HiringRequest.model_validate(state["request"])
    return {
        "request": request.model_dump(),
        "retry_count": 0,
        "postings": [],
        "batch_analyses": [],
        "answers": {},
        "tool_call_executed": False,
        "model_provider": None,
        "model_name": None,
        "run_warnings": [],
    }


def clarify_node(state: AgentState) -> Dict:
    request = dict(state["request"])
    answers = dict(state.get("answers", {}))
    questions = _pending_clarification_questions(request, answers)
    if not questions:
        return {"questions": [], "answers": state.get("answers", {})}

    asked_questions = []
    while questions:
        asked_questions.extend(question for question in questions if question not in asked_questions)
        response = interrupt({"questions": questions})
        request, answers = _apply_clarification_answers(
            request,
            questions,
            response,
            answers,
        )
        questions = _pending_clarification_questions(request, answers)
    return {
        "questions": asked_questions,
        "answers": answers,
        "request": request,
    }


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

    model = None
    postings = []
    tool_call_executed = False
    model_provider = None
    model_name = None
    warnings = list(state.get("run_warnings", []))
    try:
        model = create_chat_model()
    except (ProviderConfigurationError, ImportError, TypeError, ValueError, RuntimeError) as exc:
        detail = _redact_provider_error(str(exc))
        warning = (
            f"Model provider initialization failed ({type(exc).__name__}): {detail}. "
            "Deterministic search fallback used."
        )
        logger.error("%s", warning)
        warnings.append(warning)
    if model:
        provider_name = type(model).__name__
        model_name = _model_identifier(model)
        model_provider = provider_name
        logger.info(
            "Starting model-selected search with provider=%s model=%s",
            provider_name,
            model_name,
        )
        try:
            bound = model.bind_tools([search_jobs])
            response = bound.invoke(
                f'Plan real job searches for role "{role}" in "{location}". '
                "Use the search_jobs tool once with the most relevant title and location."
            )
            for tool_call in getattr(response, "tool_calls", [])[:3]:
                args = tool_call.get("args", {})
                safe_args = {
                    key: args[key]
                    for key in ("title", "location", "broad", "broadening_level")
                    if key in args
                }
                logger.info(
                    "Model requested tool call provider=%s tool=%s args=%s",
                    provider_name,
                    search_jobs.name,
                    safe_args,
                )
                if not args.get("title") or not args.get("location"):
                    logger.warning(
                        "Tool call rejected provider=%s tool=%s failure_category=invalid_arguments",
                        provider_name,
                        search_jobs.name,
                    )
                    continue
                result = search_jobs.invoke(args)
                record_count = (
                    sum(1 for item in result if isinstance(item, dict) and not item.get("error"))
                    if isinstance(result, list)
                    else 0
                )
                has_errors = (
                    isinstance(result, list)
                    and any(isinstance(item, dict) and item.get("error") for item in result)
                )
                logger.info(
                    "Model tool execution provider=%s tool=%s status=%s records=%d failure_category=%s",
                    provider_name,
                    search_jobs.name,
                    "failed" if has_errors else "succeeded",
                    record_count,
                    "jobs_api_error" if has_errors else "none",
                )
                if isinstance(result, list):
                    postings.extend(result)
                    for item in result:
                        if isinstance(item, dict) and item.get("error"):
                            warnings.append(f"Jobs API tool error: {item['error']}")
                tool_call_executed = tool_call_executed or not (
                    isinstance(result, list)
                    and any(isinstance(item, dict) and item.get("error") for item in result)
                )
                plan.title_variants.insert(0, str(args["title"]))
                plan.location = str(args["location"])
            if not getattr(response, "tool_calls", []):
                warning = (
                    f"{provider_name} returned no search_jobs tool call; "
                    "deterministic search fallback will be used."
                )
                logger.warning("%s", warning)
                warnings.append(warning)
        except Exception as exc:
            detail = _redact_provider_error(str(exc))
            warning = (
                f"{provider_name} tool selection failed ({type(exc).__name__}): {detail}. "
                "Deterministic search fallback used."
            )
            if "model_not_found" in detail.lower() or "does not exist" in detail.lower():
                provider_setting = {
                    "gemini": "GEMINI_MODEL",
                    "groq": "GROQ_MODEL",
                    "ollama": "OLLAMA_MODEL",
                }.get(os.getenv("LLM_PROVIDER", "auto").strip().lower())
                if provider_setting:
                    warning += f" Check {provider_setting} for the provider's valid model ID."
                else:
                    warning += " Check the selected provider's model ID setting."
            if "unknown request url" in detail.lower() or "/openai/v1/openai/v1" in detail.lower():
                warning += " Check GROQ_BASE_URL; use the API origin without a duplicated /openai/v1 path."
            logger.error("%s", warning)
            warnings.append(warning)
    else:
        if not any("provider initialization failed" in item.lower() for item in warnings):
            logger.info("No model provider configured; using deterministic search fallback")
            warnings.append("No model provider configured; deterministic search fallback used.")
    return {
        "search_plan": plan.model_dump(),
        "postings": dedupe_postings(postings),
        "tool_call_executed": tool_call_executed,
        "model_provider": model_provider,
        "model_name": model_name,
        "run_warnings": warnings,
    }


def _redact_provider_error(message: str) -> str:
    for name in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return re.sub(r"\b(?:gsk_|AIza)[A-Za-z0-9_-]+\b", "[REDACTED]", message)


def _model_identifier(model) -> str:
    return str(
        getattr(model, "model", None)
        or getattr(model, "model_name", None)
        or "unknown"
    )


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
    current = state.get("postings", [])
    if retry == 0 and state.get("tool_call_executed"):
        return {"postings": dedupe_postings(current)}

    results = []
    warnings = list(state.get("run_warnings", []))
    for title in plan["title_variants"]:
        fetched = search_jobs.invoke({
            "title": title,
            "location": plan["location"],
            "broad": retry > 0,
            "broadening_level": retry,
        })
        if isinstance(fetched, list):
            results.extend(fetched)
            warnings.extend(
                f"Jobs API tool error: {item['error']}"
                for item in fetched
                if item.get("error")
            )
    combined = dedupe_postings(current + results)
    return {"postings": combined, "run_warnings": list(dict.fromkeys(warnings))}


def should_retry(state: AgentState) -> str:
    target = state["search_plan"].get("target_postings", 30)
    count = len(state.get("postings", []))
    retry = state.get("retry_count", 0)
    if count >= target or retry >= 2:
        return "analyze"
    return "broaden"


def broaden_node(state: AgentState) -> Dict:
    retry = state.get("retry_count", 0) + 1
    return {"retry_count": retry}


def _posting_skills(posting: Dict) -> set[str]:
    text = f'{posting.get("title", "")} {posting.get("description", "")}'.lower()
    found = set()
    for term in SKILL_TERMS:
        if term == "r":
            matches = re.search(r"\br\s+(?:programming|language|studio)\b|\brstudio\b", text)
        else:
            pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
            matches = re.search(pattern, text)
        if matches:
            found.add(normalize_skill(term))
    return found


def _extract_skill_data(postings: list) -> tuple[Counter, int]:
    counts = Counter()
    postings_with_skills = 0
    for posting in postings:
        skills = _posting_skills(posting)
        postings_with_skills += int(bool(skills))
        counts.update(skills)
    return counts, postings_with_skills


def extract_skills(postings: list) -> List[tuple[str, int]]:
    counts, _ = _extract_skill_data(postings)
    return counts.most_common()


def annual_salary(posting: Dict) -> tuple:
    minimum = posting.get("salary_min")
    maximum = posting.get("salary_max")
    values = [value for value in (minimum, maximum) if isinstance(value, (int, float))]
    if not values:
        return None, posting.get("currency")
    midpoint = statistics.median(values)
    period = str(posting.get("salary_period") or "").lower()
    if period in {"hour", "hourly"}:
        midpoint *= 2080
    elif period in {"month", "monthly"}:
        midpoint *= 12
    elif period in {"week", "weekly"}:
        midpoint *= 52
    elif period not in {"year", "yearly", "annual", "annually"}:
        return None, posting.get("currency")
    return midpoint, posting.get("currency")


def _posting_timestamp(value) -> float | None:
    if value is None:
        return None
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = parsed.timestamp()
        except ValueError:
            return None
    return timestamp


def _is_recent(value, now: float, days: int) -> bool:
    timestamp = _posting_timestamp(value)
    return timestamp is not None and 0 <= now - timestamp <= days * 86400


def analyze_postings(postings: list) -> BatchAnalysis:
    skill_counts, skills_postings = _extract_skill_data(postings)
    employers = Counter(
        str(posting.get("company") or "").strip()
        for posting in postings
        if str(posting.get("company") or "").strip()
        and str(posting.get("company") or "").strip().lower() != "unknown"
    )
    top_employers = [name for name, _ in employers.most_common(5)]

    salaries_by_currency = {}
    salary_disclosed = 0
    for posting in postings:
        salary_disclosed += int(any(
            isinstance(posting.get(key), (int, float))
            for key in ("salary_min", "salary_max")
        ))
        value, currency = annual_salary(posting)
        if value is not None and currency:
            salaries_by_currency.setdefault(str(currency), []).append(value)

    salary_currency = None
    salaries = []
    if salaries_by_currency:
        salary_currency = max(salaries_by_currency, key=lambda key: len(salaries_by_currency[key]))
        salaries = salaries_by_currency[salary_currency]
    median = round(statistics.median(salaries), 2) if salaries else None
    low = high = None
    if len(salaries) >= 4:
        low_value, high_value = statistics.quantiles(salaries, n=4, method="inclusive")[::2]
        low, high = round(low_value, 2), round(high_value, 2)
    pay_share = salary_disclosed / len(postings) if postings else None
    now = datetime.now(timezone.utc).timestamp()
    dated_postings = sum(
        1 for posting in postings
        if _posting_timestamp(posting.get("created")) is not None
    )
    recent_7 = sum(1 for posting in postings if _is_recent(posting.get("created"), now, 7))
    recent_30 = sum(1 for posting in postings if _is_recent(posting.get("created"), now, 30))

    return BatchAnalysis(
        posting_count=len(postings),
        top_employers=top_employers,
        dated_postings=dated_postings,
        known_employer_postings=sum(employers.values()),
        skills_postings=skills_postings,
        postings_last_7_days=recent_7, postings_last_30_days=recent_30,
        median_salary=median, middle_50_low=low, middle_50_high=high,
        salary_postings=len(salaries),
        salary_disclosed_postings=salary_disclosed,
        pay_disclosed_share=round(pay_share, 3) if pay_share is not None else None,
        salary_currency=salary_currency,
        salary_period="annual" if salaries else None,
        top_skills=[
            {"skill": skill, "count": amount}
            for skill, amount in skill_counts.most_common()
        ],
    )


def analyze_node(state: AgentState) -> Dict:
    postings = state.get("postings", [])
    batches = [postings[i:i + 200] for i in range(0, max(1, len(postings)), 200)] if postings else [[]]
    batch_metrics = [analyze_postings(batch) for batch in batches]
    analyses = [analysis.model_dump() for analysis in batch_metrics]
    warnings = list(state.get("run_warnings", []))
    if not postings:
        warnings.append("LLM market analysis skipped because no postings were retrieved.")
        return {
            "batch_analyses": analyses,
            "llm_analysis_used": False,
            "llm_analysis_findings": [],
            "run_warnings": list(dict.fromkeys(warnings)),
        }

    try:
        model = create_chat_model()
    except (ProviderConfigurationError, ImportError, TypeError, ValueError, RuntimeError) as exc:
        detail = _redact_provider_error(str(exc))
        warning = (
            f"Model provider initialization failed ({type(exc).__name__}): {detail}. "
            "Deterministic market analysis used."
        )
        logger.error("%s", warning)
        warnings.append(warning)
        return {
            "batch_analyses": analyses,
            "llm_analysis_used": False,
            "llm_analysis_findings": [],
            "run_warnings": list(dict.fromkeys(warnings)),
        }
    if model is None:
        warnings.append(
            "No model provider initialized or configured; deterministic market analysis used."
        )
        return {
            "batch_analyses": analyses,
            "llm_analysis_used": False,
            "llm_analysis_findings": [],
            "run_warnings": list(dict.fromkeys(warnings)),
        }

    provider_name = type(model).__name__
    model_name = _model_identifier(model)
    logger.info(
        "Starting market analysis provider=%s model=%s",
        provider_name,
        model_name,
    )
    findings = []
    analysis_succeeded = False
    try:
        if provider_name == "ChatGroq":
            structured_model = model.with_structured_output(
                LLMBatchAnalysis,
                method="json_mode",
            )
        else:
            structured_model = model.with_structured_output(LLMBatchAnalysis)
        for batch, metrics in zip(batches, batch_metrics):
            payload = {
                "computed_metrics": metrics.model_dump(),
                "postings": [
                    {
                        "id": str(posting.get("id", "")),
                        "title": posting.get("title", ""),
                        "company": posting.get("company", ""),
                        "location": posting.get("location", ""),
                        "created": posting.get("created"),
                        "salary_min": posting.get("salary_min"),
                        "salary_max": posting.get("salary_max"),
                        "currency": posting.get("currency"),
                        "salary_period": posting.get("salary_period"),
                        "description": str(posting.get("description", ""))[:800],
                    }
                    for posting in batch
                ],
            }
            prompt = (
                "Analyze this batch of real job postings across demand, compensation, and skills. "
                "Use only the supplied postings and computed metrics. Do not infer candidate supply, "
                "time-to-fill, market-wide demand, or unsupported salary recommendations. Describe "
                "observations about this sample without evaluative claims such as 'high demand'. Keep each "
                "finding qualitative; Python-computed metrics are authoritative. Return exactly one "
                "finding per dimension and cite up to 10 supplied posting IDs that support it. For "
                "compensation, cite only postings with disclosed salary fields; if none have salary "
                "data, return an empty evidence_posting_ids list and state that coverage is unavailable. "
                "For skills, use only terms visible in the supplied title or description. Return JSON only "
                "with exactly the structure described by this JSON Schema:\n"
                f"{json.dumps(LLMBatchAnalysis.model_json_schema(), ensure_ascii=False)}\n\n"
                f"{json.dumps(payload, ensure_ascii=False, default=str)}"
            )
            response = structured_model.invoke(prompt)
            batch_result = LLMBatchAnalysis.model_validate(response)
            valid_ids = {str(posting.get("id", "")) for posting in batch}
            salary_ids = {
                str(posting.get("id", ""))
                for posting in batch
                if isinstance(posting.get("salary_min"), (int, float))
                or isinstance(posting.get("salary_max"), (int, float))
            }
            for item in batch_result.findings:
                evidence_ids = list(dict.fromkeys(item.evidence_posting_ids))
                if not set(evidence_ids).issubset(valid_ids):
                    raise ValueError("LLM analysis cited a posting outside the current batch")
                if item.dimension == "compensation":
                    if not set(evidence_ids).issubset(salary_ids):
                        raise ValueError("LLM compensation finding cited postings without salary data")
                    if not evidence_ids:
                        continue
                    if any(char.isdigit() for char in item.finding) or any(
                        symbol in item.finding for symbol in ("$", "€", "£", "₹")
                    ):
                        raise ValueError("LLM compensation finding included an unverified salary figure")
                elif not evidence_ids:
                    raise ValueError(f"LLM {item.dimension} finding has no supporting posting IDs")
                findings.append({
                    "dimension": item.dimension,
                    "finding": item.finding,
                    "evidence_posting_ids": evidence_ids,
                })
        analysis_succeeded = True
    except Exception as exc:
        detail = _redact_provider_error(str(exc))
        warning = (
            f"{provider_name} market analysis failed ({type(exc).__name__}): {detail}. "
            "Deterministic analysis used."
        )
        logger.error("%s", warning)
        warnings.append(warning)
        findings = []

    return {
        "batch_analyses": analyses,
        "llm_analysis_used": analysis_succeeded,
        "llm_analysis_findings": findings,
        "run_warnings": list(dict.fromkeys(warnings)),
    }


def confidence_for(count: int, coverage: float = 1.0) -> Confidence:
    if count >= 30 and coverage >= 0.7:
        return Confidence.HIGH
    if count >= 10 and coverage >= 0.3:
        return Confidence.MEDIUM
    return Confidence.LOW


def analyze_merge(postings: list, analyses: list, aggregate: BatchAnalysis | None = None) -> MarketBrief:
    count = len(postings)
    aggregate = aggregate or analyze_postings(postings)
    skill_counts = Counter()
    if analyses:
        for batch in analyses:
            skill_counts.update({
                item["skill"]: item["count"]
                for item in batch.get("top_skills", [])
            })
    else:
        skill_counts.update({
            item["skill"]: item["count"]
            for item in aggregate.top_skills
        })
    top_skills = [skill for skill, _ in skill_counts.most_common(5)]
    top_employers = Counter(
        str(posting.get("company") or "Unknown")
        for posting in postings
        if posting.get("company") and posting.get("company") != "Unknown"
    )
    employer_summary = ", ".join(
        f"{name} ({employer_count})"
        for name, employer_count in top_employers.most_common(5)
    )

    date_coverage = aggregate.dated_postings / count if count else 0.0
    if aggregate.dated_postings:
        demand_finding = (
            f"{count} deduplicated postings were found; among "
            f"{aggregate.dated_postings} with posting dates, "
            f"{aggregate.postings_last_7_days} were posted in the last 7 days "
            f"and {aggregate.postings_last_30_days} in the last 30 days."
        )
    else:
        demand_finding = (
            f"{count} deduplicated postings were found; posting dates are unavailable."
        )
    insights = [Insight(
        finding=demand_finding,
        confidence=confidence_for(aggregate.dated_postings, date_coverage),
        postings_behind=aggregate.dated_postings,
        evidence_explanation=(
            f"{aggregate.dated_postings} of {count} postings had parseable source dates; "
            "recency counts use only those records."
        ),
        evidence_coverage=date_coverage,
    )]
    employer_coverage = aggregate.known_employer_postings / count if count else 0.0
    if employer_summary:
        insights.append(Insight(
            finding=f"Most frequent employers in this sample: {employer_summary}.",
            confidence=confidence_for(aggregate.known_employer_postings, employer_coverage),
            postings_behind=aggregate.known_employer_postings,
            evidence_explanation=(
                f"{aggregate.known_employer_postings} of {count} postings had a known employer; "
                "unknown employer values were excluded from the distribution."
            ),
            evidence_coverage=employer_coverage,
        ))
    else:
        insights.append(Insight(
            finding="Employer distribution could not be established from the returned records.",
            confidence=Confidence.LOW,
            postings_behind=0,
            evidence_explanation=(
                f"0 of {count} postings had a known employer name."
            ),
            evidence_coverage=employer_coverage,
        ))

    salary_coverage = aggregate.salary_postings / count if count else 0.0
    if not count:
        salary_text = "Salary coverage is unavailable because no postings were found."
    elif aggregate.median_salary is not None and aggregate.salary_currency:
        salary_text = (
            f"{(aggregate.pay_disclosed_share or 0.0):.1%} of postings included salary values; among "
            f"{aggregate.salary_postings} comparable {aggregate.salary_currency} salaries, "
            f"the annualized median is {aggregate.median_salary:,.0f} "
        )
        if aggregate.middle_50_low is not None and aggregate.middle_50_high is not None:
            salary_text += (
                f"with the 25th–75th percentile range "
                f"{aggregate.middle_50_low:,.0f}–{aggregate.middle_50_high:,.0f}."
            )
        else:
            salary_text += "but there are too few comparable salaries to estimate the middle 50%."
    elif aggregate.salary_disclosed_postings == 0:
        salary_text = "0% of postings included salary values; salary coverage is unavailable."
    else:
        salary_text = (
            f"{(aggregate.pay_disclosed_share or 0.0):.1%} of postings included salary values, "
            "but none had both a known "
            "currency and period for comparable salary analysis."
        )
    insights.append(Insight(
        finding=salary_text,
        confidence=confidence_for(aggregate.salary_postings, salary_coverage),
        postings_behind=aggregate.salary_postings,
        evidence_explanation=(
            f"{aggregate.salary_disclosed_postings} of {count} postings disclosed numeric salary; "
            f"{aggregate.salary_postings} had a supported currency and period."
        ),
        evidence_coverage=salary_coverage,
    ))

    skill_summary = ", ".join(
        f"{skill} ({amount} postings)"
        for skill, amount in skill_counts.most_common(5)
    )
    skills_coverage = aggregate.skills_postings / count if count else 0.0
    if skill_summary:
        insights.append(Insight(
            finding=f"Most-mentioned skills, counted once per posting: {skill_summary}.",
            confidence=confidence_for(aggregate.skills_postings, skills_coverage),
            postings_behind=aggregate.skills_postings,
            evidence_explanation=(
                f"{aggregate.skills_postings} of {count} postings contained at least one recognized "
                "skill term; each normalized skill was counted once per posting."
            ),
            evidence_coverage=skills_coverage,
        ))
    else:
        insights.append(Insight(
            finding="No recognized skills were found in the returned posting titles or descriptions.",
            confidence=Confidence.LOW,
            postings_behind=0,
            evidence_explanation=(
                f"0 of {count} postings contained a recognized skill term."
            ),
            evidence_coverage=skills_coverage,
        ))

    outlook = Outlook.COMPETITIVE
    outlook_reason = (
        "Hiring outlook cannot be confidently established from job-posting counts alone; "
        "Competitive is included only as the required provisional label, not as a claim about market demand."
    )

    salary_band = None
    if (
        aggregate.salary_currency
        and aggregate.middle_50_low is not None
        and aggregate.middle_50_high is not None
        and aggregate.salary_postings >= 4
    ):
        salary_band = (
            f"{aggregate.middle_50_low:,.0f}–{aggregate.middle_50_high:,.0f} "
            f"{aggregate.salary_currency} annually"
        )
    return MarketBrief(
        summary="",
        insights=insights,
        recommendations=Recommendations(suggested_title="", salary_band=salary_band, top_skills=top_skills[:5]),
        hiring_outlook=outlook,
        hiring_outlook_reason=outlook_reason,
        run_notes=[],
    )


def brief_node(state: AgentState) -> Dict:
    postings = state.get("postings", [])
    aggregate = analyze_postings(postings)
    brief = analyze_merge(postings, state.get("batch_analyses", []), aggregate)
    posting_ids = {str(posting.get("id", "")) for posting in postings}
    for item in state.get("llm_analysis_findings", []):
        evidence_ids = set(item.get("evidence_posting_ids", []))
        if not evidence_ids or not evidence_ids.issubset(posting_ids):
            continue
        dimension = str(item.get("dimension", "")).title()
        brief.insights.append(Insight(
            finding=f"LLM {dimension} analysis: {item['finding']}",
            confidence=confidence_for(
                len(evidence_ids),
                len(evidence_ids) / len(postings) if postings else 0.0,
            ),
            postings_behind=len(evidence_ids),
            evidence_explanation=(
                f"{len(evidence_ids)} cited posting IDs were validated against the retrieved records."
            ),
            evidence_coverage=len(evidence_ids) / len(postings) if postings else 0.0,
        ))
    request = state["request"]
    count = len(state.get("postings", []))
    role = request["role"]
    location = request["location"]
    recent_30 = aggregate.postings_last_30_days
    salary_summary = (
        f"{aggregate.pay_disclosed_share:.1%} included salary values"
        if aggregate.pay_disclosed_share is not None
        else "salary coverage unavailable because no postings were found"
    )
    if not count:
        recency_summary = "Posting dates are unavailable"
        salary_summary = "salary coverage unavailable because no postings were found"
    elif aggregate.dated_postings:
        recency_summary = (
            f"{recent_30} were posted in the last 30 days among "
            f"{aggregate.dated_postings} postings with valid dates"
        )
    else:
        recency_summary = "posting dates are unavailable"
    brief.summary = (
        f"Found {count} matching postings for {role} in {location}. "
        f"{recency_summary}; {salary_summary}."
    )
    brief.recommendations.suggested_title = role

    retry = state.get("retry_count", 0)
    notes = [
        "Source: public Arbeitnow job-board API; follows pagination links and scans up to five newest pages, matching title and advertised location fields.",
        f"Postings analysed: {count}",
        f"Posting dates available: {aggregate.dated_postings}/{count}",
        f"Analysis batches: {len(state.get('batch_analyses', []))} (maximum 200 postings per batch)",
        f"Search broadenings used: {retry} (maximum 2)",
        "Broad retries drop seniority modifiers, then apply known title aliases while retaining core role terms and location.",
        "Salary conversions: hourly × 2,080; weekly × 52; monthly × 12. Currencies are not converted or pooled.",
        "The source does not provide candidate supply or time-to-fill data; hiring outlook is provisional.",
    ]
    location_match_counts = Counter(
        str(posting.get("location_match") or "none")
        for posting in postings
    )
    notes.append(
        "Location match categories: "
        + ", ".join(
            f"{category}={location_match_counts.get(category, 0)}"
            for category in (
                "exact",
                "known_variant",
                "regional_remote",
                "countrywide_remote",
            )
        )
        + "."
    )
    broadened_levels = Counter(
        int(posting.get("search_broadening_level", 0))
        for posting in postings
    )
    if broadened_levels:
        notes.append(
            "Search broadening levels represented: "
            + ", ".join(
                f"level {level}={amount}"
                for level, amount in sorted(broadened_levels.items())
            )
            + "."
        )
    if state.get("questions"):
        notes.append(f"Clarifying questions: {json.dumps(state['questions'])}")
        notes.append(f"Answers: {json.dumps(state.get('answers', {}), ensure_ascii=False)}")
    if state.get("tool_call_executed"):
        provider = state.get("model_provider") or "unknown provider"
        model = state.get("model_name") or "unknown model"
        notes.append(
            f"Model selected and executed the search_jobs tool using {provider} ({model}); "
            "its live API results were analyzed."
        )
    else:
        notes.append("No model-selected jobs tool call was executed; deterministic search fallback was used.")
    if state.get("llm_analysis_used"):
        notes.append(
            "LLM analyzed postings across demand, compensation, and skills; cited posting IDs were validated, "
            "and quantitative counts and salary statistics were computed deterministically. "
            "Descriptions sent to the model were capped at 800 characters per posting."
        )
    else:
        notes.append("No LLM market analysis was completed; deterministic analysis was used.")
    if count == 0:
        notes.append("No postings were available; verify public jobs API availability and the role/location.")
    local_or_regional_matches = sum(
        1
        for posting in postings
        if posting.get("location_match") in {"exact", "known_variant", "regional_remote"}
    )
    countrywide_remote_matches = location_match_counts.get("countrywide_remote", 0)
    if count and not local_or_regional_matches and countrywide_remote_matches:
        notes.append(
            "Only country-wide remote postings matched; they are not exact city postings."
        )
    elif count and not local_or_regional_matches and not countrywide_remote_matches:
        notes.append("Location coverage may be limited; verify that the source's advertised location matches the requested market.")
    if count < 30:
        notes.append("The posting sample is below the target of 30.")
    if count and not any(
        p.get("salary_min") is not None or p.get("salary_max") is not None
        for p in state.get("postings", [])
    ):
        notes.append("No usable salary values were returned.")
    elif not count:
        notes.append("Salary coverage is unavailable because no postings were returned.")
    if any(state["request"].get(key) for key in ("seniority", "work_mode", "currency", "details")):
        notes.append("Optional seniority, work-mode, currency, and detail fields are recorded but are not used to filter source results or convert currencies.")
    notes.extend(state.get("run_warnings", []))
    brief.run_notes = notes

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


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()
