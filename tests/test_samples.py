import json
from pathlib import Path

from src.agent.models import MarketBrief


SAMPLES = Path(__file__).parents[1] / "samples"


def test_successful_sample_is_tied_to_real_job_links_and_tool_call():
    brief = MarketBrief.model_validate(
        json.loads((SAMPLES / "clear-request.json").read_text(encoding="utf-8"))
    )
    evidence = json.loads(
        (SAMPLES / "clear-request-evidence.json").read_text(encoding="utf-8")
    )

    assert evidence["workflow"]["tool_call_executed"] is True
    assert len(evidence["postings"]) == 5
    assert all(posting["url"].startswith("https://www.arbeitnow.com/jobs/") for posting in evidence["postings"])
    assert all(insight.postings_behind == 5 for insight in brief.insights)
    assert brief.recommendations.salary_band is None
    assert "cannot be confidently established" in brief.hiring_outlook_reason


def test_ambiguous_sample_records_resumption_and_zero_results():
    brief = MarketBrief.model_validate(
        json.loads((SAMPLES / "ambiguous-request.json").read_text(encoding="utf-8"))
    )
    evidence = json.loads(
        (SAMPLES / "ambiguous-request-evidence.json").read_text(encoding="utf-8")
    )

    assert evidence["workflow"]["resumed_on_same_thread"] is True
    assert evidence["workflow"]["unique_postings_returned"] == 0
    assert not evidence["postings"]
    assert len(evidence["additional_source_probe"]["pages_checked"]) == 4
    assert all(
        page["exact_title_and_location_matches"] == 0
        for page in evidence["additional_source_probe"]["pages_checked"]
    )
    assert all(insight.postings_behind == 0 for insight in brief.insights)
    assert "salary coverage unavailable" in brief.summary.lower()
    salary_insight = next(item.finding for item in brief.insights if "salary" in item.finding.lower())
    assert "unavailable" in salary_insight.lower()
    assert "0%" not in salary_insight


def test_current_clear_sample_is_validated_and_has_no_clarification():
    folder = SAMPLES / "clear_request"
    assert all(
        (folder / filename).is_file()
        for filename in (
            "request.json",
            "questions.json",
            "brief.json",
            "brief.md",
            "postings.json",
            "run_metadata.json",
        )
    )
    brief = MarketBrief.model_validate(
        json.loads((folder / "brief.json").read_text(encoding="utf-8"))
    )
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    questions = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    evidence = json.loads((folder / "postings.json").read_text(encoding="utf-8"))
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))

    assert request["request"] == {"role": "Data Analyst", "location": "Germany"}
    assert questions["questions_asked"] == []
    assert questions["resumed_on_same_thread"] is False
    assert "Data Analyst in Germany" in brief.summary
    analyzed_count = int(next(
        note.split(":", 1)[1].strip()
        for note in brief.run_notes
        if note.startswith("Postings analysed:")
    ))
    assert len(evidence["postings"]) == analyzed_count
    assert all(
        posting["url"].startswith("https://www.arbeitnow.com/jobs/")
        for posting in evidence["postings"]
    )
    assert metadata["model_provider_enabled"] is False
    assert metadata["api_page_scan"]["page_limit"] == 5
    assert 1 <= metadata["api_page_scan"]["pages"] <= 5
    assert isinstance(metadata["api_page_scan"]["pagination_truncated"], bool)
    assert metadata["api_page_scan"]["later_search_attempts_reused_cached_pages"] is True
    assert brief.summary in (folder / "brief.md").read_text(encoding="utf-8")
    assert all(item.evidence_explanation for item in brief.insights)


def test_current_ambiguous_sample_records_same_thread_resume():
    folder = SAMPLES / "ambiguous_request"
    assert all(
        (folder / filename).is_file()
        for filename in (
            "request.json",
            "questions.json",
            "brief.json",
            "brief.md",
            "postings.json",
            "run_metadata.json",
        )
    )
    brief = MarketBrief.model_validate(
        json.loads((folder / "brief.json").read_text(encoding="utf-8"))
    )
    request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    questions = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
    evidence = json.loads((folder / "postings.json").read_text(encoding="utf-8"))
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))

    assert request["request"] == {"role": "Engineer", "location": "Germany"}
    assert len(questions["questions_asked"]) == 1
    assert questions["resumed_on_same_thread"] is True
    assert questions["answers"]["role_specialization"] == "Software"
    assert "location_scope" not in questions["answers"]
    assert metadata["model_selected_tool_call_executed"] is False
    assert "Software Engineer in Germany" in brief.summary
    analyzed_count = int(next(
        note.split(":", 1)[1].strip()
        for note in brief.run_notes
        if note.startswith("Postings analysed:")
    ))
    assert len(evidence["postings"]) == analyzed_count
    assert all(
        posting["url"].startswith("https://www.arbeitnow.com/jobs/")
        for posting in evidence["postings"]
    )
    assert all(item.evidence_explanation for item in brief.insights)
