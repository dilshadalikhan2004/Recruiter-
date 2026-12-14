from typing import Literal, TypedDict


class HiringRequestState(TypedDict, total=False):
    role: str
    location: str
    seniority: str | None
    work_mode: str | None
    currency: str | None
    details: str | None


class SearchPlanState(TypedDict):
    title_variants: list[str]
    location: str
    date_range: str
    target_postings: int


class PostingState(TypedDict, total=False):
    id: str
    title: str
    company: str
    location: str
    url: str
    created: str | int | float | None
    salary_min: float | None
    salary_max: float | None
    currency: str | None
    salary_period: str | None
    description: str
    remote: bool
    location_match: Literal[
        "exact",
        "known_variant",
        "regional_remote",
        "countrywide_remote",
        "none",
    ]
    search_broadening_level: int


class AgentState(TypedDict, total=False):
    request: HiringRequestState
    questions: list[str]
    answers: dict[str, str]
    search_plan: SearchPlanState
    postings: list[PostingState]
    tool_call_executed: bool
    model_provider: str | None
    model_name: str | None
    retry_count: int
    batch_analyses: list[dict[str, object]]
    llm_analysis_used: bool
    llm_analysis_findings: list[dict[str, object]]
    run_warnings: list[str]
    brief: dict[str, object]
