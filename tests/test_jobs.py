import pytest


@pytest.fixture(autouse=True)
def clear_arbeitnow_page_cache():
    import src.agent.jobs as jobs

    jobs._fetch_arbeitnow_items.cache_clear()
    jobs._RATE_LIMITED_UNTIL = 0.0
    jobs._RATE_LIMIT_MESSAGE = ""
    yield
    jobs._fetch_arbeitnow_items.cache_clear()
    jobs._RATE_LIMITED_UNTIL = 0.0
    jobs._RATE_LIMIT_MESSAGE = ""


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


def test_job_search_matches_title_and_actual_location(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "one", "title": "Data Analyst", "company_name": "A", "location": "Bangalore"},
                {"slug": "two", "title": "Engineer", "company_name": "B", "location": "Bangalore",
                 "description": "We need a data analyst in our other team."},
                {"slug": "three", "title": "Data Analyst", "company_name": "C", "location": "Berlin"},
            ]}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert [item["id"] for item in results] == ["one"]


def test_search_logs_filter_counts_and_paginates_deduplicated_results(monkeypatch, caplog):
    import logging
    import src.agent.jobs as jobs
    from urllib.parse import parse_qs, urlsplit

    calls = []

    class Response:
        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            pass

        def json(self):
            if self.page == 1:
                return {
                    "data": [
                        {"slug": "one", "title": "Data Analyst", "location": "Bangalore"},
                        {"slug": "wrong-title", "title": "Accountant", "location": "Bangalore"},
                    ],
                    "links": {"next": "https://www.arbeitnow.com/api/job-board-api?page=2"},
                    "meta": {"current_page": 1, "per_page": 300},
                }
            return {
                "data": [
                    {"slug": "one", "title": "Data Analyst", "location": "Bangalore"},
                    {"slug": "wrong-location", "title": "Data Analyst", "location": "Berlin"},
                ],
                "links": {"next": None},
                "meta": {"current_page": 2, "per_page": 300},
            }

    def get(*args, **kwargs):
        url = args[0]
        query = parse_qs(urlsplit(url).query)
        page = int(query.get("page", ["1"])[0])
        calls.append(url)
        return Response(page)

    monkeypatch.setattr(jobs.httpx, "get", get)

    with caplog.at_level(logging.INFO, logger="src.agent.jobs"):
        results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert calls == [
        "https://www.arbeitnow.com/api/job-board-api",
        "https://www.arbeitnow.com/api/job-board-api?page=2",
    ]
    assert [item["id"] for item in results] == ["one"]
    assert "raw=4" in caplog.text
    assert "unique=3" in caplog.text
    assert "title_matches=2" in caplog.text
    assert "location_matches=2" in caplog.text
    assert "final_matches=1" in caplog.text


def test_search_follows_api_next_link_instead_of_incrementing_page(monkeypatch):
    import src.agent.jobs as jobs

    next_url = "https://www.arbeitnow.com/api/job-board-api?page=3&cursor=next"
    requested_urls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def get(url, **kwargs):
        params = kwargs.get("params")
        requested_urls.append(f"{url}?page={params['page']}" if params else url)
        if len(requested_urls) == 1:
            return Response({
                "data": [{"slug": "one", "title": "Data Analyst", "location": "Bangalore"}],
                "links": {"next": next_url},
            })
        return Response({
            "data": [{"slug": "two", "title": "Data Analyst", "location": "Bangalore"}],
            "links": {"next": None},
        })

    monkeypatch.setattr(jobs.httpx, "get", get)

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert requested_urls == [
        "https://www.arbeitnow.com/api/job-board-api",
        next_url,
    ]
    assert [item["id"] for item in results] == ["one", "two"]


def test_search_does_not_follow_untrusted_pagination_link(monkeypatch, caplog):
    import src.agent.jobs as jobs

    requested_urls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [{"slug": "one", "title": "Data Analyst", "location": "Bangalore"}],
                "links": {"next": "https://example.test/collect"},
            }

    def get(url, **kwargs):
        params = kwargs.get("params")
        requested_urls.append(f"{url}?page={params['page']}" if params else url)
        return Response()

    monkeypatch.setattr(jobs.httpx, "get", get)

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert requested_urls == ["https://www.arbeitnow.com/api/job-board-api"]
    assert [item["id"] for item in results if "id" in item] == ["one"]
    assert any("pagination stopped" in item.get("error", "") for item in results)
    assert "untrusted pagination" in caplog.text.lower()


def test_search_stops_following_pagination_after_five_pages(monkeypatch):
    import src.agent.jobs as jobs

    requested_urls = []

    class Response:
        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [{
                    "slug": f"job-{self.page}",
                    "title": "Data Analyst",
                    "location": "Bangalore",
                }],
                "links": {
                    "next": (
                        f"https://www.arbeitnow.com/api/job-board-api?page={self.page + 1}"
                        if self.page < 7
                        else None
                    ),
                },
            }

    def get(url, **kwargs):
        from urllib.parse import parse_qs, urlsplit

        params = kwargs.get("params")
        requested_urls.append(f"{url}?page={params['page']}" if params else url)
        if params:
            page = params["page"]
        else:
            page = int(parse_qs(urlsplit(url).query).get("page", ["1"])[0])
        return Response(page)

    monkeypatch.setattr(jobs.httpx, "get", get)

    jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert len(requested_urls) == 5


def test_search_timeout_returns_understandable_data_error(monkeypatch):
    import httpx
    import src.agent.jobs as jobs

    def get(*args, **kwargs):
        raise httpx.TimeoutException("request timed out")

    monkeypatch.setattr(jobs.httpx, "get", get)

    assert jobs.search_arbeitnow("Data Analyst", "Bangalore") == [
        {"error": "Arbeitnow request timed out"}
    ]


def test_search_returns_empty_when_no_api_postings_match(monkeypatch, caplog):
    import logging
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [{"slug": "other", "title": "Accountant", "location": "Berlin"}],
                "links": {"next": None},
                "meta": {"current_page": 1},
            }

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    with caplog.at_level(logging.INFO, logger="src.agent.jobs"):
        results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert results == []
    assert "raw=1" in caplog.text
    assert "title_matches=0" in caplog.text
    assert "location_matches=0" in caplog.text
    assert "final_matches=0" in caplog.text


def test_search_handles_empty_api_data(monkeypatch, caplog):
    import logging
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [], "links": {"next": None}, "meta": {"current_page": 1}}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    with caplog.at_level(logging.INFO, logger="src.agent.jobs"):
        results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert results == []
    assert "raw=0" in caplog.text
    assert "unique=0" in caplog.text
    assert "final_matches=0" in caplog.text


def test_broad_search_relaxes_seniority_but_keeps_role_and_market(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "local", "title": "Staff Engineer", "location": "Bangalore"},
                {"slug": "remote", "title": "Staff Engineer", "location": "Berlin"},
                {"slug": "different-role", "title": "Staff Analyst", "location": "Bangalore"},
            ]}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Senior Engineer", "Bangalore", broad=True)

    assert [item["id"] for item in results] == ["local"]


def test_second_broadening_uses_aliases_without_dropping_role_context(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "analyst", "title": "Business Analyst", "location": "Bangalore"},
                {"slug": "analytics", "title": "Data Analytics Lead", "location": "Bangalore"},
                {"slug": "wrong-market", "title": "Senior Analyst", "location": "Berlin"},
                {"slug": "wrong-role", "title": "Data Engineer", "location": "Bangalore"},
            ], "links": {"next": None}}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore", broadening_level=2)

    assert [item["id"] for item in results] == ["analytics"]


def test_ai_engineer_broadening_keeps_ai_specialization(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "ai", "title": "AI Engineer", "location": "Germany"},
                {"slug": "artificial", "title": "Artificial Intelligence Engineer", "location": "Germany"},
                {"slug": "ml", "title": "Machine Learning Engineer", "location": "Germany"},
                {"slug": "mechanical", "title": "Mechanical Engineer", "location": "Germany"},
                {"slug": "software", "title": "Software Engineer", "location": "Germany"},
            ], "links": {"next": None}}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("AI Engineer", "Germany", broadening_level=2)

    assert [item["id"] for item in results] == ["ai", "artificial", "ml"]


def test_job_search_reports_invalid_json_as_data_error(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("invalid JSON")

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert results == [{"error": "Arbeitnow returned invalid JSON"}]


def test_normalization_skips_malformed_posting_items():
    from src.agent.jobs import normalize_arbeitnow_postings

    results = normalize_arbeitnow_postings([
        None,
        "not a posting",
        {"slug": "valid", "title": "Data Analyst"},
    ])

    assert len(results) == 1
    assert results[0]["id"] == "valid"


def test_title_synonym_matches_only_when_market_location_matches(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "local", "title": "Software Developer", "location": "Berlin"},
                {"slug": "wrong-market", "title": "Software Developer", "location": "Austin"},
                {"slug": "different-role", "title": "Frontend Engineer", "location": "Berlin"},
            ]}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Software Engineer", "Berlin")

    assert [item["id"] for item in results] == ["local"]


def test_location_matches_city_part_of_city_state_request(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "austin", "title": "Software Engineer", "location": "Austin"},
                {"slug": "texas-other-city", "title": "Software Engineer", "location": "Dallas, Texas"},
            ]}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Software Engineer", "Austin, Texas")

    assert [item["id"] for item in results] == ["austin"]


def test_location_matches_are_classified_and_remote_requires_region_evidence(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "exact", "title": "Data Analyst", "location": "Bangalore", "remote": False},
                {"slug": "variant", "title": "Data Analyst", "location": "Bengaluru", "remote": False},
                {
                    "slug": "regional-remote",
                    "title": "Data Analyst",
                    "location": "Bangalore, India",
                    "remote": True,
                    "tags": ["Remote"],
                },
                {
                    "slug": "countrywide-remote",
                    "title": "Data Analyst",
                    "location": "India",
                    "remote": True,
                    "tags": ["Remote"],
                },
                {
                    "slug": "unspecified-remote",
                    "title": "Data Analyst",
                    "location": "Remote job",
                    "remote": True,
                    "tags": ["Remote"],
                },
                {
                    "slug": "wrong-region",
                    "title": "Data Analyst",
                    "location": "Berlin",
                    "remote": True,
                    "tags": ["Remote"],
                },
            ], "links": {"next": None}}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    results = jobs.search_arbeitnow("Data Analyst", "Bangalore")

    assert [item["id"] for item in results] == [
        "exact",
        "variant",
        "regional-remote",
        "countrywide-remote",
    ]
    assert [item["location_match"] for item in results] == [
        "exact",
        "known_variant",
        "regional_remote",
        "countrywide_remote",
    ]
    assert all(item["search_broadening_level"] == 0 for item in results)


def test_countrywide_remote_is_distinguished_from_an_exact_city_match(monkeypatch):
    import src.agent.jobs as jobs

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{
                "slug": "india-remote",
                "title": "Data Analyst",
                "location": "India",
                "remote": True,
                "tags": ["Remote"],
            }], "links": {"next": None}}

    monkeypatch.setattr(jobs.httpx, "get", lambda *args, **kwargs: Response())

    city_results = jobs.search_arbeitnow("Data Analyst", "Bangalore")
    country_results = jobs.search_arbeitnow("Data Analyst", "India")

    assert city_results[0]["location_match"] == "countrywide_remote"
    assert country_results[0]["location_match"] == "countrywide_remote"


def test_search_variants_reuse_recent_raw_api_page(monkeypatch):
    import src.agent.jobs as jobs

    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [
                {"slug": "one", "title": "Senior Engineer", "location": "Berlin"},
            ]}

    def get(*args, **kwargs):
        calls.append(args[0])
        return Response()

    monkeypatch.setattr(jobs.httpx, "get", get)
    fetch_items = getattr(jobs, "_fetch_arbeitnow_items", None)
    if fetch_items:
        fetch_items.cache_clear()

    jobs.search_arbeitnow("Senior Engineer", "Berlin")
    jobs.search_arbeitnow("Engineer", "Berlin", broad=True)

    assert calls == ["https://www.arbeitnow.com/api/job-board-api"]


def test_rate_limit_is_not_retried_for_each_broadened_search(monkeypatch):
    import httpx
    import src.agent.jobs as jobs

    calls = []

    class Response:
        status_code = 429

        def raise_for_status(self):
            request = httpx.Request("GET", "https://www.arbeitnow.com/api/job-board-api")
            response = httpx.Response(429, request=request)
            raise httpx.HTTPStatusError("rate limited", request=request, response=response)

    def get(*args, **kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(jobs.httpx, "get", get)

    first = jobs.search_arbeitnow("Senior Engineer", "Berlin")
    second = jobs.search_arbeitnow("Engineer", "Berlin", broad=True)

    assert calls == [1]
    assert first == second
    assert "429" in first[0]["error"]
