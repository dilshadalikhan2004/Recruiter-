import httpx
from langchain_core.tools import tool


def normalize_arbeitnow_postings(items: list) -> list:
    normalized = []
    for item in items:
        normalized.append({
            "id": str(item.get("slug") or item.get("url") or ""),
            "title": item.get("title", ""),
            "company": item.get("company_name") or "Unknown",
            "location": item.get("location") or "Not specified",
            "url": item.get("url", ""),
            "created": item.get("created_at"),
            "salary_min": None,
            "salary_max": None,
            "currency": None,
            "salary_period": None,
            "description": item.get("description", ""),
        })
    return normalized


def search_arbeitnow(title: str, location: str, broad: bool = False) -> list:
    try:
        response = httpx.get("https://www.arbeitnow.com/api/job-board-api", params={"page": 1}, timeout=20)
        response.raise_for_status()
        items = response.json().get("data", [])
    except httpx.HTTPStatusError as exc:
        return [{"error": f"Arbeitnow HTTP {exc.response.status_code}"}]
    except httpx.TimeoutException:
        return [{"error": "Arbeitnow request timed out"}]
    except httpx.HTTPError as exc:
        return [{"error": f"Arbeitnow request failed: {exc}"}]

    title_words = title.lower().split()
    location_words = location.lower().split()
    filtered = []
    for item in items:
        searchable = " ".join([
            str(item.get("title", "")),
            str(item.get("description", "")),
            str(item.get("location", "")),
        ]).lower()
        title_match = any(word in searchable for word in title_words if len(word) >= 3)
        location_match = any(word in searchable for word in location_words if len(word) >= 3)
        if title_match and (broad or location_match or not location_words):
            filtered.append(item)
    return normalize_arbeitnow_postings(filtered)


@tool
def search_jobs(title: str, location: str, broad: bool = False) -> list:
    """Search real public job postings through the free Arbeitnow API.

    Args:
        title: Job title or search variant.
        location: City, state, region, or country.
        broad: When true, broaden the location and title search.
    """
    return search_arbeitnow(title, location, broad)
