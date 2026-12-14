from enum import Enum
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class HiringRequest(BaseModel):
    role: str = Field(min_length=2)
    location: str = Field(min_length=2)
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None
    details: Optional[str] = None


class SearchPlan(BaseModel):
    title_variants: List[str]
    location: str
    date_range: str = "recent"
    target_postings: int = Field(default=30, ge=10)


class Posting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    url: str
    created: Optional[str | int | float] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    currency: Optional[str] = None
    salary_period: Optional[str] = None
    description: str = ""
    remote: bool = False
    location_match: Literal[
        "exact",
        "known_variant",
        "regional_remote",
        "countrywide_remote",
        "none",
    ] = "none"
    search_broadening_level: int = Field(default=0, ge=0, le=2)


class BatchAnalysis(BaseModel):
    posting_count: int
    top_employers: List[str] = Field(default_factory=list)
    dated_postings: int = 0
    known_employer_postings: int = 0
    skills_postings: int = 0
    postings_last_7_days: int = 0
    postings_last_30_days: int = 0
    median_salary: Optional[float] = None
    middle_50_low: Optional[float] = None
    middle_50_high: Optional[float] = None
    salary_postings: int = 0
    salary_disclosed_postings: int = 0
    pay_disclosed_share: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None
    top_skills: List[dict] = Field(default_factory=list)


class LLMDimensionFinding(BaseModel):
    dimension: Literal["demand", "compensation", "skills"]
    finding: str = Field(min_length=5, max_length=400)
    evidence_posting_ids: List[str] = Field(default_factory=list, max_length=10)


class LLMBatchAnalysis(BaseModel):
    findings: List[LLMDimensionFinding] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def require_all_market_dimensions(self):
        dimensions = [finding.dimension for finding in self.findings]
        if set(dimensions) != {"demand", "compensation", "skills"}:
            raise ValueError("LLM analysis must include demand, compensation, and skills")
        if len(dimensions) != len(set(dimensions)):
            raise ValueError("LLM analysis must include each market dimension once")
        return self


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Outlook(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class Insight(BaseModel):
    finding: str
    confidence: Confidence
    postings_behind: int = Field(ge=0)
    evidence_explanation: str = Field(
        default="Evidence coverage was not recorded in this historical sample.",
        min_length=8,
    )
    evidence_coverage: float = Field(default=0.0, ge=0, le=1)


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[str] = None
    top_skills: List[str]


class MarketBrief(BaseModel):
    summary: str
    insights: List[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    hiring_outlook_reason: str
    run_notes: List[str]
