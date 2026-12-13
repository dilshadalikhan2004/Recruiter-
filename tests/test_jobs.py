def test_jobs_tool_is_importable():
    from src.agent.jobs import search_jobs
    assert getattr(search_jobs, "name", "") == "search_jobs"


def test_jobs_module_requires_no_adzuna_credentials():
    import src.agent.jobs as jobs

    assert not hasattr(jobs, "infer_country")


def test_free_job_source_normalizes_postings():
    from src.agent.jobs import normalize_arbeitnow_postings

    posting = normalize_arbeitnow_postings([{
        "slug": "software-engineer-austin",
        "title": "Software Engineer",
        "company_name": "Example Co",
        "location": "Austin",
        "url": "https://example.com/jobs/1",
        "created_at": 1700000000,
        "description": "Python and SQL required",
    }])[0]

    assert posting["id"] == "software-engineer-austin"
    assert posting["company"] == "Example Co"
    assert posting["currency"] is None
