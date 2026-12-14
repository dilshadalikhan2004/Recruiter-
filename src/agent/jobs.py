import logging
import re
import time
from functools import lru_cache
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_PAGE_CACHE_TTL_SECONDS = 300
_PAGE_CACHE_EXPIRES_AT = 0.0
_ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
_MAX_ARBEITNOW_PAGES = 5
_RATE_LIMIT_COOLDOWN_SECONDS = 60
_RATE_LIMITED_UNTIL = 0.0
_RATE_LIMIT_MESSAGE = ""


class ArbeitnowRateLimitError(Exception):
    pass


TITLE_SYNONYMS = {
    "developer": "engineer",
    "developers": "engineer",
    "engineers": "engineer",
    "engineering": "engineer",
}


LOCATION_SYNONYMS = {
    "bangalore": {"bangalore", "bengaluru"},
    "bengaluru": {"bangalore", "bengaluru"},
}

CITY_COUNTRIES = {
    "bangalore": "india",
    "bengaluru": "india",
    "berlin": "germany",
    "austin": "united states",
}

ROLE_TITLE_ALIASES = {
    "analyst": {"analyst", "analytics"},
    "ai": {"ai", "artificial", "intelligence", "machine", "learning"},
    "ml": {"ml", "machine", "learning", "artificial", "intelligence"},
    "bi": {"bi", "business", "intelligence"},
}

SHORT_TITLE_TERMS = {"ai", "ml", "bi", "hr", "it", "qa", "ui", "ux"}


def _safe_next_url(current_url: str, next_link: object) -> str | None:
    if not isinstance(next_link, str) or not next_link.strip():
        return None
    candidate = urljoin(current_url, next_link.strip())
    parsed = urlsplit(candidate)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "www.arbeitnow.com"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != "/api/job-board-api"
    ):
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))


def _has_location_term(location: str, term: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
    return re.search(pattern, location) is not None


def _classify_location(item: dict, requested_location: str) -> str:
    advertised = str(item.get("location") or "").strip().lower()
    if not advertised:
        return "none"

    requested_parts = [
        part.strip().lower()
        for part in requested_location.split(",")
        if part.strip()
    ]
    if not requested_parts:
        return "none"

    primary = requested_parts[0]
    aliases = LOCATION_SYNONYMS.get(primary, {primary})
    is_remote = item.get("remote") is True
    requested_country = next(
        (
            part
            for part in reversed(requested_parts)
            if part in {"india", "germany", "united states"}
        ),
        None,
    )
    if (
        is_remote
        and requested_country == primary
        and _has_location_term(advertised, requested_country)
    ):
        return "countrywide_remote"
    matched_alias = next(
        (alias for alias in aliases if _has_location_term(advertised, alias)),
        None,
    )
    if matched_alias:
        if is_remote:
            return "regional_remote"
        return "exact" if matched_alias == primary else "known_variant"

    country = requested_country or CITY_COUNTRIES.get(primary)
    if (
        is_remote
        and country
        and _has_location_term(advertised, country)
    ):
        return "countrywide_remote"
    return "none"


def normalize_arbeitnow_postings(
    items: list,
    requested_location: str = "",
    broadening_level: int = 0,
) -> list:
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            continue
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
            "remote": item.get("remote") is True,
            "location_match": _classify_location(item, requested_location),
            "search_broadening_level": broadening_level,
        })
    return normalized


@lru_cache(maxsize=_MAX_ARBEITNOW_PAGES)
def _fetch_arbeitnow_items(url: str = _ARBEITNOW_API_URL) -> tuple[list, dict]:
    response = httpx.get(
        url,
        timeout=20,
    )
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Arbeitnow returned invalid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Arbeitnow returned an unexpected response shape")
    links = payload.get("links") or {}
    if not isinstance(links, dict):
        raise ValueError("Arbeitnow returned invalid pagination links")
    return payload["data"], links


def _get_arbeitnow_items() -> tuple[list, int, bool]:
    global _PAGE_CACHE_EXPIRES_AT, _RATE_LIMITED_UNTIL, _RATE_LIMIT_MESSAGE
    now = time.monotonic()
    if now < _RATE_LIMITED_UNTIL:
        logger.warning("Arbeitnow requests are cooling down after HTTP 429")
        raise ArbeitnowRateLimitError(_RATE_LIMIT_MESSAGE)
    _RATE_LIMITED_UNTIL = 0.0
    _RATE_LIMIT_MESSAGE = ""
    if now >= _PAGE_CACHE_EXPIRES_AT:
        _fetch_arbeitnow_items.cache_clear()
        _PAGE_CACHE_EXPIRES_AT = now + _PAGE_CACHE_TTL_SECONDS
    try:
        items = []
        url = _ARBEITNOW_API_URL
        visited_urls = set()
        pages = 0
        while pages < _MAX_ARBEITNOW_PAGES:
            if url in visited_urls:
                logger.warning("Arbeitnow returned a repeated pagination link; stopping pagination")
                return items, pages, True
            visited_urls.add(url)
            page_items, links = _fetch_arbeitnow_items(url)
            items.extend(page_items)
            pages += 1
            next_link = links.get("next")
            if not next_link:
                return items, pages, False
            next_url = _safe_next_url(url, next_link)
            if next_url is None:
                logger.warning("Arbeitnow returned an untrusted pagination link; stopping pagination")
                return items, pages, True
            url = next_url
        return items, pages, True
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            _RATE_LIMITED_UNTIL = now + _RATE_LIMIT_COOLDOWN_SECONDS
            _RATE_LIMIT_MESSAGE = "Arbeitnow HTTP 429"
        raise


def _raw_posting_key(item: dict) -> str:
    return str(item.get("slug") or item.get("url") or "").strip()


def search_arbeitnow(
    title: str,
    location: str,
    broad: bool = False,
    broadening_level: int = 0,
) -> list:
    try:
        items, pages, pagination_truncated = _get_arbeitnow_items()
    except ArbeitnowRateLimitError as exc:
        return [{"error": str(exc)}]
    except httpx.HTTPStatusError as exc:
        logger.warning("Arbeitnow API request failed with HTTP %s", exc.response.status_code)
        return [{"error": f"Arbeitnow HTTP {exc.response.status_code}"}]
    except httpx.TimeoutException:
        logger.warning("Arbeitnow API request timed out")
        return [{"error": "Arbeitnow request timed out"}]
    except httpx.HTTPError as exc:
        logger.warning("Arbeitnow API request failed: %s", exc)
        return [{"error": f"Arbeitnow request failed: {exc}"}]
    except ValueError as exc:
        logger.warning("Arbeitnow API response was invalid: %s", exc)
        return [{"error": str(exc)}]

    unique_items = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        key = _raw_posting_key(item)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique_items.append(item)

    level = min(max(broadening_level, 1 if broad else 0), 2)
    title_words = re.findall(r"[a-z0-9]+", title.lower())
    title_words = [word for word in title_words if len(word) >= 3 or word in SHORT_TITLE_TERMS]
    if level >= 1:
        title_words = [word for word in title_words if word not in {"senior", "junior", "lead", "principal"}]
    title_term_groups = []
    for word in title_words:
        normalized = TITLE_SYNONYMS.get(word, word)
        aliases = {normalized}
        if level >= 2:
            aliases.update(ROLE_TITLE_ALIASES.get(word, set()))
        title_term_groups.append({
            TITLE_SYNONYMS.get(alias, alias)
            for alias in aliases
        })

    filtered = []
    title_matches = 0
    location_matches = 0
    location_match_by_key = {}
    for item in unique_items:
        posting_title = str(item.get("title", "")).lower()
        posting_title_words = {
            TITLE_SYNONYMS.get(word, word)
            for word in re.findall(r"[a-z0-9]+", posting_title)
        }
        title_match = all(
            aliases.intersection(posting_title_words)
            for aliases in title_term_groups
        )
        location_match = _classify_location(item, location)
        has_location_match = location_match != "none"
        title_matches += int(title_match)
        location_matches += int(has_location_match)
        if title_match and has_location_match:
            filtered.append(item)
            location_match_by_key[_raw_posting_key(item)] = location_match

    logger.info(
        "Arbeitnow search title=%r location=%r broadening_level=%d pages=%d raw=%d "
        "unique=%d title_matches=%d location_matches=%d final_matches=%d",
        title,
        location,
        level,
        pages,
        len(items),
        len(unique_items),
        title_matches,
        location_matches,
        len(filtered),
    )
    logger.debug(
        "Arbeitnow raw posting sample: %s",
        [
            {
                "slug": item.get("slug"),
                "title": item.get("title"),
                "location": item.get("location"),
            }
            for item in items[:3]
            if isinstance(item, dict)
        ],
    )
    if pagination_truncated:
        logger.info("Arbeitnow pagination stopped before all linked pages were fetched")
    normalized = normalize_arbeitnow_postings(filtered, location, level)
    for posting in normalized:
        posting["location_match"] = location_match_by_key.get(posting["id"], "none")
    if pagination_truncated:
        normalized.append({"error": "Arbeitnow pagination stopped before all linked pages were fetched"})
    return normalized


@tool
def search_jobs(
    title: str,
    location: str,
    broad: bool = False,
    broadening_level: int = 0,
) -> list:
    """Search real public job postings through the free Arbeitnow API.

    Args:
        title: Job title or search variant.
        location: City, state, region, or country.
        broad: Legacy flag to apply the first title broadening.
        broadening_level: Search level from 0 (exact terms) to 2 (known role aliases).
    """
    return search_arbeitnow(title, location, broad, broadening_level)
