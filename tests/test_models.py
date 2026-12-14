from src.agent.graph import confidence_for
from src.agent.models import HiringRequest, MarketBrief, Confidence, Outlook, Insight, Recommendations


def test_hiring_request_validation():
    request = HiringRequest(role="Data Analyst", location="Bangalore")
    assert request.role == "Data Analyst"


def test_brief_accepts_exact_outlook_enum():
    brief = MarketBrief(
        summary="Test summary",
        insights=[Insight(finding="Demand is visible", confidence=Confidence.LOW, postings_behind=1)],
        recommendations=Recommendations(suggested_title="Data Analyst", salary_band="Not enough data", top_skills=["SQL"]),
        hiring_outlook=Outlook.COMPETITIVE,
        hiring_outlook_reason="Mixed evidence.",
        run_notes=["No salary data."],
    )
    assert brief.hiring_outlook == Outlook.COMPETITIVE


def test_insight_requires_evidence_explanation_and_coverage():
    insight = Insight(
        finding="A small sample contains analyst postings.",
        confidence=Confidence.LOW,
        postings_behind=2,
        evidence_explanation="Two source postings support the finding.",
        evidence_coverage=0.5,
    )

    assert insight.evidence_explanation
    assert insight.evidence_coverage == 0.5


def test_confidence_uses_supporting_count_and_relevant_evidence_coverage():
    assert confidence_for(30, 0.7) is Confidence.HIGH
    assert confidence_for(30, 0.69) is Confidence.MEDIUM
    assert confidence_for(29, 1.0) is Confidence.MEDIUM
    assert confidence_for(10, 0.3) is Confidence.MEDIUM
    assert confidence_for(10, 0.29) is Confidence.LOW
