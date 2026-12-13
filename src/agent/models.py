from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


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
    created: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    currency: Optional[str] = None
    salary_period: Optional[str] = None
    description: str = ""


class BatchAnalysis(BaseModel):
    posting_count: int
    top_employers: List[str] = Field(default_factory=list)
    median_salary: Optional[float] = None
    middle_50_low: Optional[float] = None
    middle_50_high: Optional[float] = None
    pay_disclosed_share: float = 0.0
    top_skills: List[dict] = Field(default_factory=list)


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
    postings_behind: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: List[str]


class MarketBrief(BaseModel):
    summary: str
    insights: List[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    hiring_outlook_reason: str
    run_notes: List[str]
