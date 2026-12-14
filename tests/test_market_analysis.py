from datetime import datetime, timezone

from src.agent.graph import analyze_merge, analyze_node, analyze_postings, brief_node
from src.agent.models import MarketBrief


def posting(title, company, *, created=None, skills="", minimum=None, maximum=None, currency=None, period=None):
    return {
        "id": f"{company}-{title}",
        "title": title,
        "company": company,
        "location": "Bangalore",
        "url": f"https://example.test/{company}-{title}",
        "created": created,
        "salary_min": minimum,
        "salary_max": maximum,
        "currency": currency,
        "salary_period": period,
        "description": skills,
    }


def test_analysis_counts_skill_once_per_posting_and_merges_postgres_variants():
    postings = [
        posting("Data Analyst", "A", skills="Postgres PostgreSQL SQL SQL"),
        posting("Data Analyst", "B", skills="PostgreSQL"),
    ]

    analysis = analyze_postings(postings)

    skills = {item["skill"]: item["count"] for item in analysis.top_skills}
    assert skills["PostgreSQL"] == 2
    assert skills["Sql"] == 1


def test_r_skill_requires_programming_context_not_prose_mentions():
    postings = [
        posting("Engineer", "A", skills="Serious R&amp;D backing and S.H.A.R.E sessions."),
        posting("Analyst", "B", skills="R programming and RStudio experience required."),
    ]

    analysis = analyze_postings(postings)
    skills = {item["skill"]: item["count"] for item in analysis.top_skills}

    assert skills["R"] == 1


def test_analysis_normalizes_hourly_salaries_and_reports_quartiles():
    postings = [
        posting("Analyst", str(i), minimum=value, maximum=value, currency="USD", period=period)
        for i, (value, period) in enumerate([(10, "hourly"), (20, "hourly"), (30, "hourly"), (40, "hourly")])
    ]

    analysis = analyze_postings(postings)

    assert analysis.median_salary == 52000
    assert analysis.middle_50_low == 36400
    assert analysis.middle_50_high == 67600
    assert analysis.pay_disclosed_share == 1.0
    assert analysis.salary_currency == "USD"
    assert analysis.salary_period == "annual"


def test_middle_50_requires_at_least_four_comparable_salaries():
    postings = [
        posting("Analyst", str(i), minimum=value, maximum=value, currency="USD", period="annual")
        for i, value in enumerate([50000, 70000, 90000])
    ]

    analysis = analyze_postings(postings)

    assert analysis.median_salary == 70000
    assert analysis.middle_50_low is None
    assert analysis.middle_50_high is None


def test_analysis_counts_recent_postings():
    now = datetime.now(timezone.utc).timestamp()
    postings = [
        posting("Analyst", "recent", created=now - 3600),
        posting("Analyst", "older", created=now - 40 * 86400),
    ]

    analysis = analyze_postings(postings)

    assert analysis.postings_last_7_days == 1
    assert analysis.postings_last_30_days == 1


def test_analysis_tracks_coverage_for_dates_employers_skills_and_salary():
    now = datetime.now(timezone.utc).timestamp()
    postings = [
        posting("Analyst", "Known", created=now - 3600, skills="SQL", minimum=80000,
                maximum=90000, currency="USD", period="annual"),
        posting("Analyst", "Unknown", created=None, skills=""),
        posting("Analyst", "Unknown", created="invalid", skills=""),
    ]

    analysis = analyze_postings(postings)

    assert analysis.dated_postings == 1
    assert analysis.known_employer_postings == 1
    assert analysis.skills_postings == 1
    assert analysis.salary_disclosed_postings == 1
    assert analysis.salary_postings == 1


def test_report_distinguishes_unavailable_posting_dates_from_zero_recent_jobs():
    source = posting("Analyst", "A", created=None)
    state = brief_node({
        "request": {"role": "Data Analyst", "location": "Bangalore"},
        "postings": [source],
        "batch_analyses": [],
        "retry_count": 0,
    })

    assert "posting dates are unavailable" in state["brief"]["summary"].lower()
    assert "0 were posted in the last 30 days" not in state["brief"]["summary"].lower()


def test_insights_explain_evidence_coverage_and_dimension_specific_support():
    postings = [
        posting("Analyst", "Known", created=None, skills="SQL"),
        posting("Analyst", "Unknown", created=None, skills=""),
    ]

    brief = analyze_merge(postings, [])

    assert all(item.evidence_explanation for item in brief.insights)
    assert all(0 <= item.evidence_coverage <= 1 for item in brief.insights)
    demand = next(item for item in brief.insights if "deduplicated postings" in item.finding)
    salary = next(item for item in brief.insights if "salary" in item.finding.lower())
    skills = next(item for item in brief.insights if "skill" in item.finding.lower())
    assert demand.postings_behind == 0
    assert salary.postings_behind == 0
    assert skills.postings_behind == 1
    assert "1 of 2" in skills.evidence_explanation


def test_recency_confidence_is_limited_by_date_coverage():
    now = datetime.now(timezone.utc).timestamp()
    postings = [
        posting("Analyst", f"Employer {index}", created=now - 3600 if index == 0 else None)
        for index in range(30)
    ]

    brief = analyze_merge(postings, [])
    demand = next(item for item in brief.insights if "deduplicated postings" in item.finding)

    assert demand.confidence.value == "Low"
    assert demand.postings_behind == 1


def test_merge_keeps_salary_metrics_global_across_batches(monkeypatch):
    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: None)
    postings = [
        posting("Analyst", str(i), minimum=1, maximum=1, currency="USD", period="annual")
        for i in range(200)
    ] + [
        posting("Analyst", "outlier", minimum=10000, maximum=10000, currency="USD", period="annual")
    ]

    batches = analyze_node({"postings": postings})["batch_analyses"]
    brief = analyze_merge(postings, batches)

    salary_insight = next(item.finding for item in brief.insights if "salary" in item.finding.lower())
    assert "median is 1" in salary_insight
    assert "25th" in salary_insight
    assert "75th" in salary_insight
    assert "1–1" in salary_insight


def test_empty_sample_uses_provisional_outlook_and_no_salary_recommendation():
    brief = analyze_merge([], [])
    analysis = analyze_postings([])

    assert brief.hiring_outlook.value == "Competitive"
    assert "cannot be confidently established" in brief.hiring_outlook_reason.lower()
    assert brief.recommendations.salary_band is None
    assert analysis.pay_disclosed_share is None
    salary_insight = next(item.finding for item in brief.insights if "salary" in item.finding.lower())
    assert "unavailable" in salary_insight.lower()
    assert "0%" not in salary_insight


def test_zero_postings_summary_does_not_report_zero_salary_coverage():
    state = brief_node({
        "request": {"role": "Data Analyst", "location": "Bangalore"},
        "postings": [],
        "batch_analyses": [],
        "retry_count": 0,
    })

    assert "salary coverage unavailable" in state["brief"]["summary"].lower()
    assert "0% included salary" not in state["brief"]["summary"]


def test_nonempty_posting_sample_does_not_claim_competitive_without_supply_evidence():
    postings = [posting("Analyst", str(i)) for i in range(12)]

    brief = analyze_merge(postings, [])

    assert brief.hiring_outlook.value == "Competitive"
    assert "cannot be confidently established" in brief.hiring_outlook_reason.lower()
    assert "provisional" in brief.hiring_outlook_reason.lower()
    assert "many employers" not in brief.hiring_outlook_reason.lower()


def test_undisclosed_salary_data_gets_low_confidence_even_with_many_postings():
    postings = [posting("Analyst", str(i)) for i in range(40)]

    brief = analyze_merge(postings, [])
    salary_insight = next(item for item in brief.insights if "salary" in item.finding.lower())

    assert salary_insight.confidence.value == "Low"


def test_salary_disclosure_share_does_not_round_small_nonzero_coverage_to_zero():
    postings = [posting("Analyst", str(index)) for index in range(300)]
    postings[0]["salary_min"] = 80000

    report = brief_node({
        "request": {"role": "Data Analyst", "location": "Bangalore"},
        "postings": postings,
        "batch_analyses": [],
        "retry_count": 0,
    })["brief"]
    summary = report["summary"]
    salary_insight = next(
        item["finding"]
        for item in report["insights"]
        if "salary" in item["finding"].lower()
    )

    assert "0.3%" in summary
    assert "0.3%" in salary_insight


def test_salary_statistics_never_pool_different_currencies():
    postings = [
        posting("Analyst", "us1", minimum=100, maximum=100, currency="USD", period="annual"),
        posting("Analyst", "us2", minimum=200, maximum=200, currency="USD", period="annual"),
        posting("Analyst", "eu1", minimum=1000, maximum=1000, currency="EUR", period="annual"),
        posting("Analyst", "eu2", minimum=2000, maximum=2000, currency="EUR", period="annual"),
    ]

    brief = analyze_merge(postings, [])
    analysis = analyze_postings(postings)
    salary_insight = next(item.finding for item in brief.insights if "salary" in item.finding.lower())

    assert analysis.salary_postings == 2
    assert analysis.salary_currency == "USD"
    assert analysis.median_salary == 150
    assert "2 comparable USD salaries" in salary_insight
    assert brief.recommendations.salary_band is None


def test_market_insights_report_dimension_specific_evidence():
    postings = [posting("Analyst", "one", skills="SQL")]

    brief = analyze_merge(postings, [])

    assert brief.insights
    demand = next(item for item in brief.insights if "deduplicated postings" in item.finding)
    employer = next(item for item in brief.insights if "employer" in item.finding.lower())
    assert demand.postings_behind == 0
    assert "source dates" in demand.evidence_explanation
    assert employer.postings_behind == 1
    assert all(item.evidence_explanation for item in brief.insights)
    assert all(0 <= item.evidence_coverage <= 1 for item in brief.insights)


def test_final_brief_has_two_sentence_summary_and_run_notes():
    state = brief_node({
        "request": {"role": "Data Analyst", "location": "Bangalore"},
        "questions": ["Which role?"],
        "answers": {"answer_1": "Data"},
        "postings": [],
        "batch_analyses": [],
        "retry_count": 0,
    })

    brief = MarketBrief.model_validate(state["brief"])

    assert brief.summary.count(".") == 2
    assert any("Questions asked" in note or "Clarifying questions" in note for note in brief.run_notes)
    assert any("Answers:" in note for note in brief.run_notes)
    assert any("Postings analysed: 0" == note for note in brief.run_notes)


def test_final_brief_does_not_allow_llm_to_replace_evidence_counts(monkeypatch):
    class FabricatingModel:
        def with_structured_output(self, model_type):
            class Structured:
                def invoke(self, prompt):
                    return MarketBrief(
                        summary="Invented summary. More invented detail.",
                        insights=[],
                        recommendations={
                            "suggested_title": "Fake title",
                            "salary_band": "USD 1,000,000",
                            "top_skills": ["Invented"],
                        },
                        hiring_outlook="Favourable",
                        hiring_outlook_reason="Invented.",
                        run_notes=[],
                    )

            return Structured()

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: FabricatingModel())
    state = brief_node({
        "request": {"role": "Data Analyst", "location": "Bangalore"},
        "postings": [],
        "batch_analyses": [],
        "retry_count": 0,
    })

    brief = MarketBrief.model_validate(state["brief"])

    assert brief.recommendations.suggested_title == "Data Analyst"
    assert brief.recommendations.salary_band is None
    assert brief.insights
    assert all("Invented" not in insight.finding for insight in brief.insights)


def test_analysis_batches_postings_in_groups_of_two_hundred(monkeypatch):
    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: None)
    postings = [
        posting("Analyst", str(i), skills="Python" if i < 200 else "SQL")
        for i in range(401)
    ]

    state = analyze_node({"postings": postings})
    brief = analyze_merge(postings, state["batch_analyses"])

    assert [batch["posting_count"] for batch in state["batch_analyses"]] == [200, 200, 1]
    skill_insight = next(item.finding for item in brief.insights if "Most-mentioned skills" in item.finding)
    assert "Python (200 postings)" in skill_insight
    assert "Sql (201 postings)" in skill_insight


def test_analysis_passes_each_posting_batch_to_a_pydantic_structured_llm(monkeypatch):
    structured_schemas = []
    prompts = []

    class Model:
        def with_structured_output(self, schema):
            structured_schemas.append(schema)
            return self

        def invoke(self, prompt):
            prompts.append(prompt)
            return {
                "findings": [
                    {
                        "dimension": "demand",
                        "finding": "The provided sample describes analyst vacancies.",
                        "evidence_posting_ids": ["A-Data Analyst"],
                    },
                    {
                        "dimension": "compensation",
                        "finding": "No salary values are present in these postings.",
                        "evidence_posting_ids": [],
                    },
                    {
                        "dimension": "skills",
                        "finding": "SQL appears in the supplied analyst description.",
                        "evidence_posting_ids": ["A-Data Analyst"],
                    },
                ]
            }

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: Model())
    source = posting("Data Analyst", "A", skills="SQL and PostgreSQL")
    state = analyze_node({"postings": [source]})

    assert len(structured_schemas) == 1
    assert structured_schemas[0].__name__ == "LLMBatchAnalysis"
    assert "SQL and PostgreSQL" in prompts[0]
    assert state["llm_analysis_used"] is True
    assert len(state["llm_analysis_findings"]) == 2
    assert state["batch_analyses"][0]["posting_count"] == 1


def test_groq_uses_json_mode_with_explicit_schema_instructions(monkeypatch):
    structured_options = []
    prompts = []

    class ChatGroq:
        model = "openai/gpt-oss-20b"

        def with_structured_output(self, schema, **kwargs):
            structured_options.append((schema.__name__, kwargs))
            return self

        def invoke(self, prompt):
            prompts.append(prompt)
            return {
                "findings": [
                    {
                        "dimension": "demand",
                        "finding": "The supplied sample includes an analyst opening.",
                        "evidence_posting_ids": ["A-Analyst"],
                    },
                    {
                        "dimension": "compensation",
                        "finding": "No salary fields were disclosed.",
                        "evidence_posting_ids": [],
                    },
                    {
                        "dimension": "skills",
                        "finding": "SQL appears in the supplied analyst description.",
                        "evidence_posting_ids": ["A-Analyst"],
                    },
                ]
            }

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: ChatGroq())
    state = analyze_node({"postings": [posting("Analyst", "A", skills="SQL")]})

    assert structured_options == [("LLMBatchAnalysis", {"method": "json_mode"})]
    assert "LLMBatchAnalysis" in prompts[0]
    assert "JSON Schema" in prompts[0]
    assert state["llm_analysis_used"] is True


def test_llm_analysis_failure_preserves_deterministic_metrics_and_warns(monkeypatch):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, prompt):
            raise RuntimeError("structured output unavailable")

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: Model())
    state = analyze_node({"postings": [posting("Analyst", "A", skills="SQL")]})

    assert state["llm_analysis_used"] is False
    assert state["llm_analysis_findings"] == []
    assert state["batch_analyses"][0]["posting_count"] == 1
    assert any("structured output unavailable" in warning for warning in state["run_warnings"])


def test_llm_cannot_add_unverified_salary_figures(monkeypatch):
    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, prompt):
            return {
                "findings": [
                    {
                        "dimension": "demand",
                        "finding": "The provided sample describes analyst vacancies.",
                        "evidence_posting_ids": ["A-Analyst"],
                    },
                    {
                        "dimension": "compensation",
                        "finding": "The median is USD 250000.",
                        "evidence_posting_ids": ["A-Analyst"],
                    },
                    {
                        "dimension": "skills",
                        "finding": "SQL appears in the supplied analyst description.",
                        "evidence_posting_ids": ["A-Analyst"],
                    },
                ]
            }

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: Model())
    source = posting(
        "Analyst",
        "A",
        skills="SQL",
        minimum=80000,
        maximum=90000,
        currency="USD",
        period="annual",
    )
    state = analyze_node({"postings": [source]})

    assert state["llm_analysis_used"] is False
    assert state["llm_analysis_findings"] == []
    assert any("unverified salary figure" in warning for warning in state["run_warnings"])


def test_analysis_without_provider_uses_deterministic_fallback(monkeypatch):
    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: None)
    state = analyze_node({"postings": [posting("Analyst", "A", skills="SQL")]})

    assert state["llm_analysis_used"] is False
    assert state["llm_analysis_findings"] == []
    assert state["batch_analyses"][0]["posting_count"] == 1
    assert any("No model provider initialized" in warning for warning in state["run_warnings"])


def test_llm_analysis_uses_at_most_two_hundred_postings_per_call(monkeypatch):
    batch_sizes = []

    class Model:
        def with_structured_output(self, schema):
            return self

        def invoke(self, prompt):
            batch_sizes.append(prompt.count('"id":'))
            ids = []
            for line in prompt.splitlines():
                if '"id":' in line:
                    ids.append(line.split('"id": "', 1)[1].split('"', 1)[0])
            return {
                "findings": [
                    {
                        "dimension": "demand",
                        "finding": "The supplied postings show vacancies.",
                        "evidence_posting_ids": ids[:1],
                    },
                    {
                        "dimension": "compensation",
                        "finding": "No comparable pay information was supplied.",
                        "evidence_posting_ids": [],
                    },
                    {
                        "dimension": "skills",
                        "finding": "The supplied descriptions mention skills.",
                        "evidence_posting_ids": ids[:1],
                    },
                ]
            }

    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: Model())
    postings = [posting("Analyst", str(i), skills="SQL") for i in range(201)]
    state = analyze_node({"postings": postings})

    assert len(batch_sizes) == 2
    assert batch_sizes[0] == 200
    assert batch_sizes[1] == 1
    assert [batch["posting_count"] for batch in state["batch_analyses"]] == [200, 1]


def test_brief_includes_llm_findings_with_only_cited_posting_counts(monkeypatch):
    monkeypatch.setattr("src.agent.graph.create_chat_model", lambda: None)
    source = posting("Analyst", "A", skills="SQL")
    result = brief_node({
        "request": {"role": "Analyst", "location": "Bangalore"},
        "postings": [source],
        "batch_analyses": [],
        "llm_analysis_used": True,
        "llm_analysis_findings": [{
            "dimension": "skills",
            "finding": "The source description mentions SQL.",
            "evidence_posting_ids": [source["id"]],
        }],
        "retry_count": 0,
    })

    brief = MarketBrief.model_validate(result["brief"])
    llm_insight = next(item for item in brief.insights if "source description" in item.finding)
    assert llm_insight.postings_behind == 1
    assert any("LLM analyzed" in note for note in brief.run_notes)
