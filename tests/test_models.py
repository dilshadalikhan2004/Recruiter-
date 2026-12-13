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
