def test_adzuna_tool_is_importable():
    from src.agent.jobs import search_jobs
    assert getattr(search_jobs, "name", "") == "search_jobs"
