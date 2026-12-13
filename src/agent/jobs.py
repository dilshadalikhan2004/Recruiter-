import os
from typing import Optional

import httpx
from langchain_core.tools import tool


COUNTRY_CODES = {
    "india": "in", "usa": "us", "united states": "us", "uk": "gb",
    "united kingdom": "gb", "canada": "ca", "australia": "au",
}


def infer_country(location: str) -> str:
    lower = location.lower()
    for name, code in COUNTRY_CODES.items():
        if name in lower:
            return code
    return "in"


@tool
def search_jobs(title: str, location: str, broad: bool = False) -> list:
    """Search real public job postings through Adzuna.

    Args:
        title: Job title or search variant.
        location: City, state, region, or country.
        broad: When true, broaden the location and title search.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return [{"error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY"}]

    country = infer_country(location)
    where = "" if broad else location
    query = title if broad else f"{title} {location}"
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"

    try:
        response = httpx.get(url, params={
            "app_id": app_id,
            "app_key": app_key,
            "results_per_page": 50,
            "what": query,
            "where": where,
            "content-type": "application/json",
        }, timeout=20)
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        return [{"error": f"Adzuna HTTP {exc.response.status_code}"}]
    except httpx.TimeoutException:
        return [{"error": "Adzuna request timed out"}]
    except httpx.HTTPError as exc:
        return [{"error": f"Adzuna request failed: {exc}"}]

    normalized = []
    for item in payload.get("results", []):
        identifier = str(item.get("id") or item.get("redirect_url") or "")
        normalized.append({
            "id": identifier,
            "title": item.get("title", ""),
            "company": (item.get("company") or {}).get("display_name", "Unknown") if isinstance(item.get("company"), dict) else str(item.get("company") or "Unknown"),
            "location": (item.get("location") or {}).get("display_name", location) if isinstance(item.get("location"), dict) else location,
            "url": item.get("redirect_url", ""),
            "created": item.get("created"),
            "salary_min": item.get("salary_min"),
            "salary_max": item.get("salary_max"),
            "currency": "USD" if country == "us" else "GBP" if country == "gb" else "CAD" if country == "ca" else "AUD" if country == "au" else "INR",
            "salary_period": "annual",
            "description": item.get("description", ""),
        })
    return normalized
