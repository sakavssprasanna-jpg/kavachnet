"""Async, Cached, Non-Blocking Multi-Source URL Reputation & Cross-Platform Lookup Engine."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
from html.parser import HTMLParser
import ipaddress
import json
import os
import re
import socket
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlparse, urlunparse

TRACKING_QUERY_EXACT = frozenset(
    {
        "fbclid",
        "gclid",
        "gbraid",
        "wbraid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "ref_src",
        "si",
        "spm",
        "_hsenc",
        "_hsmi",
        "mkt_tok",
        "yclid",
    }
)

KNOWN_EVENT_PLATFORMS = frozenset(
    {
        "konfhub.com",
        "townscript.com",
        "eventbrite.com",
        "lu.ma",
        "meetup.com",
        "allevents.in",
        "explara.com",
        "meraevents.com",
        "bookmyshow.com",
        "insider.in",
        "ticket9.in",
    }
)

ATS_HOSTED_PLATFORMS_REGISTRY = frozenset(
    {
        "eightfold.ai",
        "greenhouse.io",
        "lever.co",
        "myworkdayjobs.com",
        "workday.com",
        "icims.com",
        "smartrecruiters.com",
        "ashbyhq.com",
        "jobvite.com",
        "bamboohr.com",
        "taleo.net",
        "successfactors.com",
        "workable.com",
        "rippling.com",
        "unstop.com",
        "devfolio.co",
    }
)

OFFICIAL_PLATFORM_DOMAINS_REGISTRY = frozenset(
    {
        "whatsapp.com",
        "wa.me",
        "t.me",
        "telegram.me",
        "linkedin.com",
        "discord.com",
        "discord.gg",
        "forms.gle",
        "docs.google.com",
        "youtube.com",
        "youtu.be",
        "zoom.us",
        "meet.google.com",
    }
)


def _is_tracking_param(key: str) -> bool:
    low = (key or "").strip().lower()
    return low.startswith("utm_") or low in TRACKING_QUERY_EXACT


def normalize_url_for_reputation(
    raw_url: str, registered_domain: str = ""
) -> Dict[str, Any]:
    """Strips tracking parameters for cache/lookup keys while preserving raw URL & query audit."""
    trimmed = (raw_url or "").strip()
    has_scheme = "://" in trimmed
    candidate = trimmed if has_scheme else f"https://{trimmed}"
    parsed = urlparse(candidate)

    scheme = (parsed.scheme or "https").lower()
    hostname = (parsed.hostname or "").lower()
    port_suffix = f":{parsed.port}" if parsed.port else ""
    netloc = f"{hostname}{port_suffix}" if hostname else parsed.netloc.lower()
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    raw_params = parse_qsl(parsed.query, keep_blank_values=True)
    stripped_tracking: List[Dict[str, str]] = []
    kept_params: List[Tuple[str, str]] = []
    for k, v in raw_params:
        if _is_tracking_param(k):
            stripped_tracking.append({"key": k, "value": v})
        else:
            kept_params.append((k, v))

    kept_params_sorted = sorted(kept_params, key=lambda kv: (kv[0].lower(), kv[1]))
    normalized_query = urlencode(kept_params_sorted, doseq=True)
    normalized_url = urlunparse((scheme, netloc, path, "", normalized_query, ""))
    canonical_key = hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:24]

    return {
        "raw_url": trimmed,
        "normalized_url": normalized_url,
        "canonical_key": canonical_key,
        "scheme": scheme,
        "hostname": hostname,
        "registered_domain": (registered_domain or hostname).lower(),
        "path": path,
        "query_audit": {
            "raw_param_count": len(raw_params),
            "stripped_tracking_params": [item["key"] for item in stripped_tracking],
            "kept_params": [{"key": k, "value": v} for k, v in kept_params_sorted],
        },
    }


def _default_sqlite_path() -> Path:
    return Path(tempfile.gettempdir()) / "kavachnet_url_reputation_cache.sqlite"


AsyncProviderFn = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]


class UrlReputationClient:
    """Thread-safe async multi-source URL reputation client with TTL cache & single-flight dedup."""

    def __init__(
        self,
        *,
        ttl_sec: float = 900.0,
        max_memory_entries: int = 512,
        per_source_timeout_sec: float = 1.2,
        overall_timeout_sec: float = 1.8,
        cache_db_path: Optional[Path | str] = None,
        enable_remote: Optional[bool] = None,
        custom_tier2_providers: Optional[List[AsyncProviderFn]] = None,
        custom_tier3_providers: Optional[List[AsyncProviderFn]] = None,
    ) -> None:
        self.ttl_sec = float(ttl_sec)
        self.max_memory_entries = int(max_memory_entries)
        self.per_source_timeout_sec = float(per_source_timeout_sec)
        self.overall_timeout_sec = min(2.5, float(overall_timeout_sec))
        self.enable_remote = enable_remote
        self.custom_tier2_providers = custom_tier2_providers
        self.custom_tier3_providers = custom_tier3_providers

        self._lock = threading.Lock()
        self._mem_cache: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
        self._sync_inflight: Dict[str, threading.Event] = {}
        self._sync_inflight_results: Dict[str, Dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="kavach_url_rep"
        )

        if cache_db_path is None:
            self.cache_db_path: Optional[str] = str(_default_sqlite_path())
        elif str(cache_db_path) == ":memory:":
            self.cache_db_path = None
        else:
            self.cache_db_path = str(cache_db_path)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        if not self.cache_db_path:
            return
        try:
            db_path = Path(self.cache_db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.cache_db_path, timeout=0.5) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS url_rep_cache (
                        canonical_key TEXT PRIMARY KEY,
                        expires_at REAL NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
        except Exception:
            self.cache_db_path = None

    def clear_cache(self) -> None:
        with self._lock:
            self._mem_cache.clear()
            if self.cache_db_path:
                try:
                    with sqlite3.connect(self.cache_db_path, timeout=0.5) as conn:
                        conn.execute("DELETE FROM url_rep_cache")
                        conn.commit()
                except Exception:
                    pass

    def invalidate_url(self, raw_url: str) -> None:
        """Removes matching URL entries from memory LRU & SQLite cache after active-learning feedback."""
        trimmed = (raw_url or "").strip()
        if not trimmed:
            return
        norm = normalize_url_for_reputation(trimmed)
        keys = {norm["canonical_key"], norm["normalized_url"], trimmed}
        with self._lock:
            for k in keys:
                self._mem_cache.pop(k, None)
            if self.cache_db_path:
                try:
                    with sqlite3.connect(self.cache_db_path, timeout=0.5) as conn:
                        for k in keys:
                            conn.execute(
                                "DELETE FROM url_rep_cache WHERE canonical_key = ?",
                                (k,),
                            )
                        conn.commit()
                except Exception:
                    pass

    def _cache_get(self, canonical_key: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            entry = self._mem_cache.get(canonical_key)
            if entry is not None:
                exp, payload = entry
                if exp > now:
                    self._mem_cache.move_to_end(canonical_key)
                    return json.loads(json.dumps(payload))
                self._mem_cache.pop(canonical_key, None)

        if self.cache_db_path:
            try:
                with sqlite3.connect(self.cache_db_path, timeout=0.5) as conn:
                    row = conn.execute(
                        "SELECT expires_at, payload_json FROM url_rep_cache WHERE canonical_key = ?",
                        (canonical_key,),
                    ).fetchone()
                    if row:
                        exp, raw_json = float(row[0]), str(row[1])
                        if exp > now:
                            payload = json.loads(raw_json)
                            with self._lock:
                                self._mem_cache[canonical_key] = (exp, payload)
                                self._mem_cache.move_to_end(canonical_key)
                            return json.loads(raw_json)
                        conn.execute(
                            "DELETE FROM url_rep_cache WHERE canonical_key = ?",
                            (canonical_key,),
                        )
                        conn.commit()
            except Exception:
                pass
        return None

    def _cache_set(self, canonical_key: str, payload: Dict[str, Any]) -> None:
        exp = time.time() + self.ttl_sec
        copied = json.loads(json.dumps(payload))
        with self._lock:
            self._mem_cache[canonical_key] = (exp, copied)
            self._mem_cache.move_to_end(canonical_key)
            while len(self._mem_cache) > self.max_memory_entries:
                self._mem_cache.popitem(last=False)

        if self.cache_db_path:
            try:
                with sqlite3.connect(self.cache_db_path, timeout=0.5) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO url_rep_cache (canonical_key, expires_at, payload_json)
                        VALUES (?, ?, ?)
                        """,
                        (canonical_key, exp, json.dumps(copied)),
                    )
                    conn.commit()
            except Exception:
                pass

    def _remote_allowed(self) -> bool:
        if os.getenv("KAVACHNET_DISABLE_REMOTE_REPUTATION", "").strip() == "1":
            return False
        if self.enable_remote is not None:
            return bool(self.enable_remote)
        return True

    @staticmethod
    def _tier1_platform_check(norm: Dict[str, Any], detail: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        reg = norm["registered_domain"]
        host = norm["hostname"]
        is_official = bool(detail.get("is_official"))
        is_reserved = bool(detail.get("is_reserved"))

        if is_reserved:
            status = "RESERVED_DOMAIN"
            note = f"Reserved IANA documentation/local host ({host})."
        elif is_official:
            status = "VERIFIED_OFFICIAL_DOMAIN"
            note = f"Matched verified official allowlist ({reg})."
        elif reg in KNOWN_EVENT_PLATFORMS:
            status = "KNOWN_EVENT_PLATFORM"
            note = (
                f"Known event/ticketing platform ({reg}); organizer & listing verification "
                "recommended before paying fees."
            )
        elif reg in ATS_HOSTED_PLATFORMS_REGISTRY:
            status = "ATS_HOSTED_PORTAL"
            note = (
                f"Known enterprise ATS host ({reg}); confirm official employer careers link."
            )
        elif reg in OFFICIAL_PLATFORM_DOMAINS_REGISTRY:
            status = "OFFICIAL_PLATFORM_LINK"
            note = (
                f"Known messaging/collaboration platform ({reg}); verify sender or channel owner."
            )
        else:
            status = "UNLISTED_DOMAIN"
            note = f"Domain ({reg or host}) is not in KavachNet curated platform registries."

        return {
            "source": "kavachnet_platform_registry",
            "tier": 1,
            "status": status,
            "match": status != "UNLISTED_DOMAIN",
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": note,
        }

    async def _run_safebrowsing(self, norm: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        api_key = (
            os.getenv("GOOGLE_SAFE_BROWSING_API_KEY", "").strip()
            or os.getenv("SAFE_BROWSING_API_KEY", "").strip()
        )
        if not api_key:
            return {
                "source": "google_safe_browsing",
                "tier": 2,
                "status": "NOT_CONFIGURED",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "GOOGLE_SAFE_BROWSING_API_KEY not configured.",
            }
        try:
            import httpx  # type: ignore

            endpoint = (
                f"https://safebrowsing.googleapis.com/v4/threatMatches:find?key={api_key}"
            )
            body = {
                "client": {"clientId": "kavachnet", "clientVersion": "1.1.0"},
                "threatInfo": {
                    "threatTypes": [
                        "MALWARE",
                        "SOCIAL_ENGINEERING",
                        "UNWANTED_SOFTWARE",
                        "POTENTIALLY_HARMFUL_APPLICATION",
                    ],
                    "platformTypes": ["ANY_PLATFORM"],
                    "threatEntryTypes": ["URL"],
                    "threatEntries": [{"url": norm["normalized_url"]}],
                },
            }
            async with httpx.AsyncClient(timeout=self.per_source_timeout_sec) as client:
                resp = await client.post(endpoint, json=body)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                return {
                    "source": "google_safe_browsing",
                    "tier": 2,
                    "status": "OFFLINE_OR_ERROR",
                    "match": None,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"HTTP {resp.status_code} from Safe Browsing.",
                }
            data = resp.json() or {}
            matches = data.get("matches") or []
            if matches:
                threat_type = str(matches[0].get("threatType") or "SOCIAL_ENGINEERING")
                return {
                    "source": "google_safe_browsing",
                    "tier": 2,
                    "status": "MALICIOUS",
                    "match": True,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"Safe Browsing matched {threat_type}.",
                }
            return {
                "source": "google_safe_browsing",
                "tier": 2,
                "status": "CLEAN",
                "match": False,
                "cached": False,
                "latency_ms": ms,
                "note": "No Safe Browsing threat match.",
            }
        except asyncio.TimeoutError:
            return {
                "source": "google_safe_browsing",
                "tier": 2,
                "status": "TIMEOUT",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "Safe Browsing lookup timed out.",
            }
        except Exception:
            return {
                "source": "google_safe_browsing",
                "tier": 2,
                "status": "OFFLINE_OR_ERROR",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "Safe Browsing unreachable offline.",
            }

    async def _run_virustotal(self, norm: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        api_key = os.getenv("VIRUSTOTAL_API_KEY", "").strip()
        if not api_key:
            return {
                "source": "virustotal",
                "tier": 2,
                "status": "NOT_CONFIGURED",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "VIRUSTOTAL_API_KEY not configured.",
            }
        try:
            import httpx  # type: ignore

            url_id = (
                base64.urlsafe_b64encode(norm["normalized_url"].encode("utf-8"))
                .decode("ascii")
                .rstrip("=")
            )
            endpoint = f"https://www.virustotal.com/api/v3/urls/{url_id}"
            async with httpx.AsyncClient(timeout=self.per_source_timeout_sec) as client:
                resp = await client.get(endpoint, headers={"x-apikey": api_key})
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 404:
                return {
                    "source": "virustotal",
                    "tier": 2,
                    "status": "UNVERIFIED",
                    "match": None,
                    "cached": False,
                    "latency_ms": ms,
                    "note": "URL not previously scanned in VirusTotal.",
                }
            if resp.status_code != 200:
                return {
                    "source": "virustotal",
                    "tier": 2,
                    "status": "OFFLINE_OR_ERROR",
                    "match": None,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"HTTP {resp.status_code} from VirusTotal.",
                }
            stats = (
                (resp.json() or {})
                .get("data", {})
                .get("attributes", {})
                .get("last_analysis_stats", {})
            )
            mal = int(stats.get("malicious", 0) or 0)
            susp = int(stats.get("suspicious", 0) or 0)
            if mal > 0:
                return {
                    "source": "virustotal",
                    "tier": 2,
                    "status": "MALICIOUS",
                    "match": True,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"VirusTotal flagged malicious by {mal} engine(s).",
                }
            if susp > 0:
                return {
                    "source": "virustotal",
                    "tier": 2,
                    "status": "SUSPICIOUS",
                    "match": False,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"VirusTotal flagged suspicious by {susp} engine(s).",
                }
            return {
                "source": "virustotal",
                "tier": 2,
                "status": "CLEAN",
                "match": False,
                "cached": False,
                "latency_ms": ms,
                "note": "No VirusTotal detections.",
            }
        except asyncio.TimeoutError:
            return {
                "source": "virustotal",
                "tier": 2,
                "status": "TIMEOUT",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "VirusTotal lookup timed out.",
            }
        except Exception:
            return {
                "source": "virustotal",
                "tier": 2,
                "status": "OFFLINE_OR_ERROR",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "VirusTotal unreachable offline.",
            }

    async def _run_urlhaus(self, norm: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        enabled = os.getenv("KAVACHNET_ENABLE_URLHAUS", "").strip() == "1"
        auth_key = os.getenv("URLHAUS_AUTH_KEY", "").strip()
        if not enabled and not auth_key:
            return {
                "source": "urlhaus",
                "tier": 2,
                "status": "NOT_CONFIGURED",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "URLhaus remote check disabled (set KAVACHNET_ENABLE_URLHAUS=1 or URLHAUS_AUTH_KEY).",
            }
        try:
            import httpx  # type: ignore

            headers = {"Auth-Key": auth_key} if auth_key else {}
            async with httpx.AsyncClient(timeout=self.per_source_timeout_sec) as client:
                resp = await client.post(
                    "https://urlhaus-api.abuse.ch/v1/url/",
                    data={"url": norm["normalized_url"]},
                    headers=headers,
                )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                return {
                    "source": "urlhaus",
                    "tier": 2,
                    "status": "OFFLINE_OR_ERROR",
                    "match": None,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"HTTP {resp.status_code} from URLhaus.",
                }
            data = resp.json() or {}
            if data.get("query_status") == "ok":
                threat = str(data.get("threat") or "malware_download")
                return {
                    "source": "urlhaus",
                    "tier": 2,
                    "status": "MALICIOUS",
                    "match": True,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"URLhaus listed URL ({threat}).",
                }
            return {
                "source": "urlhaus",
                "tier": 2,
                "status": "CLEAN",
                "match": False,
                "cached": False,
                "latency_ms": ms,
                "note": "Not listed in URLhaus feed.",
            }
        except asyncio.TimeoutError:
            return {
                "source": "urlhaus",
                "tier": 2,
                "status": "TIMEOUT",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "URLhaus lookup timed out.",
            }
        except Exception:
            return {
                "source": "urlhaus",
                "tier": 2,
                "status": "OFFLINE_OR_ERROR",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "URLhaus unreachable offline.",
            }

    async def _run_search_presence(self, norm: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        serper_key = os.getenv("KAVACHNET_SEARCH_API_KEY", "").strip()
        if not serper_key:
            return {
                "source": "public_web_presence",
                "tier": 3,
                "status": "NOT_CONFIGURED",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "KAVACHNET_SEARCH_API_KEY not configured.",
            }
        try:
            import httpx  # type: ignore

            slug = norm["path"].strip("/").replace("-", " ")[:48]
            query = f'site:{norm["registered_domain"]} {slug}'.strip()
            async with httpx.AsyncClient(timeout=self.per_source_timeout_sec) as client:
                resp = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": query, "num": 3},
                )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                return {
                    "source": "public_web_presence",
                    "tier": 3,
                    "status": "OFFLINE_OR_ERROR",
                    "match": None,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"HTTP {resp.status_code} from search provider.",
                }
            organic = (resp.json() or {}).get("organic") or []
            if organic:
                return {
                    "source": "public_web_presence",
                    "tier": 3,
                    "status": "FOUND_PUBLIC_LISTING",
                    "match": True,
                    "cached": False,
                    "latency_ms": ms,
                    "note": f"Found {len(organic)} indexed public listing(s) on {norm['registered_domain']}.",
                }
            return {
                "source": "public_web_presence",
                "tier": 3,
                "status": "NO_PUBLIC_LISTING",
                "match": False,
                "cached": False,
                "latency_ms": ms,
                "note": "No public search listing matched.",
            }
        except asyncio.TimeoutError:
            return {
                "source": "public_web_presence",
                "tier": 3,
                "status": "TIMEOUT",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "Public listing check timed out.",
            }
        except Exception:
            return {
                "source": "public_web_presence",
                "tier": 3,
                "status": "OFFLINE_OR_ERROR",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": "Search listing API unreachable offline.",
            }

    async def _guarded_provider_call(
        self, fn: AsyncProviderFn, norm: Dict[str, Any], fallback_name: str, tier: int
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(fn(norm), timeout=self.per_source_timeout_sec)
            return res
        except asyncio.TimeoutError:
            return {
                "source": fallback_name,
                "tier": tier,
                "status": "TIMEOUT",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": f"{fallback_name} timed out after {self.per_source_timeout_sec:.1f}s.",
            }
        except Exception:
            return {
                "source": fallback_name,
                "tier": tier,
                "status": "OFFLINE_OR_ERROR",
                "match": None,
                "cached": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "note": f"{fallback_name} failed gracefully.",
            }

    async def lookup_async(
        self, raw_url: str, url_detail: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Runs TTL cache check + concurrent Tier 1/2/3 reputation lookup bounded by overall timeout."""
        detail = dict(url_detail or {})
        reg = str(detail.get("registered_domain") or "")
        norm = normalize_url_for_reputation(raw_url, registered_domain=reg)
        canonical_key = norm["canonical_key"]

        cached = self._cache_get(canonical_key)
        if cached is not None:
            cached["cached"] = True
            for src in cached.get("reputation_sources", []):
                src["cached"] = True
            return cached

        t_start = time.perf_counter()
        tier1 = self._tier1_platform_check(norm, detail)
        sources: List[Dict[str, Any]] = [tier1]

        skip_remote = (
            bool(detail.get("is_reserved"))
            or not self._remote_allowed()
            or not norm["hostname"]
        )

        if not skip_remote:
            tier2_fns = (
                list(self.custom_tier2_providers)
                if self.custom_tier2_providers is not None
                else [
                    self._run_safebrowsing,
                    self._run_virustotal,
                    self._run_urlhaus,
                ]
            )
            tier3_fns = (
                list(self.custom_tier3_providers)
                if self.custom_tier3_providers is not None
                else [self._run_search_presence]
            )
            coros = [
                self._guarded_provider_call(fn, norm, f"tier2_{i}", 2)
                for i, fn in enumerate(tier2_fns)
            ] + [
                self._guarded_provider_call(fn, norm, f"tier3_{i}", 3)
                for i, fn in enumerate(tier3_fns)
            ]
            if coros:
                try:
                    remote_results = await asyncio.wait_for(
                        asyncio.gather(*coros),
                        timeout=self.overall_timeout_sec,
                    )
                    sources.extend(remote_results)
                except asyncio.TimeoutError:
                    sources.append(
                        {
                            "source": "reputation_budget",
                            "tier": 2,
                            "status": "TIMEOUT",
                            "match": None,
                            "cached": False,
                            "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                            "note": f"Remote reputation lookup exceeded {self.overall_timeout_sec:.1f}s timeout budget.",
                        }
                    )
        else:
            sources.append(
                {
                    "source": "remote_threat_intel",
                    "tier": 2,
                    "status": "OFFLINE_OR_DISABLED",
                    "match": None,
                    "cached": False,
                    "latency_ms": 0.0,
                    "note": "Remote reputation lookup skipped (reserved domain or offline/disabled mode).",
                }
            )

        threat_intel_hit = any(
            s.get("tier") == 2 and s.get("status") == "MALICIOUS" and s.get("match") is True
            for s in sources
        )
        threat_intel_suspicious = any(
            s.get("tier") == 2 and s.get("status") == "SUSPICIOUS"
            for s in sources
        )
        threat_intel_clean = any(
            s.get("tier") == 2 and s.get("status") == "CLEAN"
            for s in sources
        )
        public_listing_found = any(
            s.get("tier") == 3 and s.get("status") == "FOUND_PUBLIC_LISTING"
            for s in sources
        )
        any_timeout = any(s.get("status") == "TIMEOUT" for s in sources)

        result = {
            "raw_url": norm["raw_url"],
            "normalized_url": norm["normalized_url"],
            "canonical_key": canonical_key,
            "query_audit": norm["query_audit"],
            "platform_tier_status": tier1["status"],
            "threat_intel_hit": threat_intel_hit,
            "threat_intel_suspicious": threat_intel_suspicious,
            "threat_intel_clean": threat_intel_clean,
            "public_listing_found": public_listing_found,
            "cached": False,
            "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "reputation_sources": sources,
        }

        # Cache deterministic non-timeout lookups cleanly
        if not any_timeout:
            self._cache_set(canonical_key, result)
        return result

    def lookup_sync(
        self, raw_url: str, url_detail: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Thread-safe single-flight synchronous wrapper bounded by overall_timeout_sec."""
        detail = dict(url_detail or {})
        reg = str(detail.get("registered_domain") or "")
        norm = normalize_url_for_reputation(raw_url, registered_domain=reg)
        canonical_key = norm["canonical_key"]

        cached = self._cache_get(canonical_key)
        if cached is not None:
            cached["cached"] = True
            for src in cached.get("reputation_sources", []):
                src["cached"] = True
            return cached

        leader = False
        with self._lock:
            inflight_ev = self._sync_inflight.get(canonical_key)
            if inflight_ev is None:
                inflight_ev = threading.Event()
                self._sync_inflight[canonical_key] = inflight_ev
                leader = True

        if not leader:
            inflight_ev.wait(timeout=self.overall_timeout_sec + 0.3)
            with self._lock:
                shared = self._sync_inflight_results.get(canonical_key)
                if shared is not None:
                    clone = json.loads(json.dumps(shared))
                    clone["cached"] = True
                    for src in clone.get("reputation_sources", []):
                        src["cached"] = True
                    return clone

        try:
            def _runner() -> Dict[str, Any]:
                return asyncio.run(self.lookup_async(raw_url, detail))

            # Always run inside dedicated event loop on worker thread so callers inside FastAPI/pytest loops never hit RuntimeError
            fut = self._executor.submit(_runner)
            res = fut.result(timeout=self.overall_timeout_sec + 0.35)
        except Exception:
            tier1 = self._tier1_platform_check(norm, detail)
            res = {
                "raw_url": norm["raw_url"],
                "normalized_url": norm["normalized_url"],
                "canonical_key": canonical_key,
                "query_audit": norm["query_audit"],
                "platform_tier_status": tier1["status"],
                "threat_intel_hit": False,
                "threat_intel_suspicious": False,
                "threat_intel_clean": False,
                "public_listing_found": False,
                "cached": False,
                "total_latency_ms": round(self.overall_timeout_sec * 1000.0, 2),
                "reputation_sources": [
                    tier1,
                    {
                        "source": "reputation_budget",
                        "tier": 2,
                        "status": "TIMEOUT",
                        "match": None,
                        "cached": False,
                        "latency_ms": round(self.overall_timeout_sec * 1000.0, 2),
                        "note": "Reputation lookup timed out safely without blocking request.",
                    },
                ],
            }
        finally:
            if leader:
                with self._lock:
                    if "res" in locals():
                        self._sync_inflight_results[canonical_key] = res
                    ev = self._sync_inflight.pop(canonical_key, None)
                    if ev is not None:
                        ev.set()

        return res

    def lookup_many(
        self, analyses: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Runs non-blocking lookups for multiple URLs concurrently within overall timeout."""
        if not analyses:
            return []
        if len(analyses) == 1:
            return [self.lookup_sync(analyses[0]["url"], analyses[0])]

        async def _batch() -> List[Dict[str, Any]]:
            return await asyncio.gather(
                *(
                    self.lookup_async(item["url"], item)
                    for item in analyses
                )
            )

        try:
            fut = self._executor.submit(lambda: asyncio.run(_batch()))
            return list(fut.result(timeout=self.overall_timeout_sec + 0.35))
        except Exception:
            return [
                self.lookup_sync(item["url"], item)
                for item in analyses[:1]
            ] + [
                {
                    "raw_url": item["url"],
                    "normalized_url": normalize_url_for_reputation(
                        item["url"], str(item.get("registered_domain") or "")
                    )["normalized_url"],
                    "canonical_key": normalize_url_for_reputation(
                        item["url"], str(item.get("registered_domain") or "")
                    )["canonical_key"],
                    "query_audit": normalize_url_for_reputation(
                        item["url"], str(item.get("registered_domain") or "")
                    )["query_audit"],
                    "platform_tier_status": "TIMEOUT",
                    "threat_intel_hit": False,
                    "threat_intel_suspicious": False,
                    "threat_intel_clean": False,
                    "public_listing_found": False,
                    "cached": False,
                    "total_latency_ms": round(self.overall_timeout_sec * 1000.0, 2),
                    "reputation_sources": [],
                }
                for item in analyses[1:]
            ]


url_reputation_client = UrlReputationClient()

_ATS_PLATFORM_LABELS: Dict[str, str] = {
    "myworkdayjobs.com": "Workday (myworkdayjobs.com)",
    "workday.com": "Workday (workday.com)",
    "eightfold.ai": "Eightfold AI (eightfold.ai)",
    "greenhouse.io": "Greenhouse (greenhouse.io)",
    "lever.co": "Lever (lever.co)",
    "icims.com": "iCIMS (icims.com)",
    "smartrecruiters.com": "SmartRecruiters (smartrecruiters.com)",
    "ashbyhq.com": "Ashby (ashbyhq.com)",
    "jobvite.com": "Jobvite (jobvite.com)",
    "bamboohr.com": "BambooHR (bamboohr.com)",
    "taleo.net": "Oracle Taleo (taleo.net)",
    "successfactors.com": "SAP SuccessFactors (successfactors.com)",
    "workable.com": "Workable (workable.com)",
    "rippling.com": "Rippling (rippling.com)",
    "unstop.com": "Unstop (unstop.com)",
    "devfolio.co": "Devfolio (devfolio.co)",
}

_EVENT_PLATFORM_LABELS: Dict[str, str] = {
    "konfhub.com": "KonfHub",
    "townscript.com": "Townscript",
    "eventbrite.com": "Eventbrite",
    "lu.ma": "Luma",
    "meetup.com": "Meetup",
    "allevents.in": "AllEvents",
    "explara.com": "Explara",
    "meraevents.com": "MeraEvents",
    "bookmyshow.com": "BookMyShow",
    "insider.in": "Insider.in",
    "ticket9.in": "Ticket9",
}

_MESSAGING_PLATFORM_LABELS: Dict[str, str] = {
    "whatsapp.com": "WhatsApp",
    "wa.me": "WhatsApp",
    "t.me": "Telegram",
    "telegram.me": "Telegram",
    "linkedin.com": "LinkedIn",
    "discord.com": "Discord",
    "discord.gg": "Discord",
    "forms.gle": "Google Forms",
    "docs.google.com": "Google Forms / Docs",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "zoom.us": "Zoom",
    "meet.google.com": "Google Meet",
}

_RESERVED_DOC_HOSTS = frozenset(
    {"example.com", "example.org", "example.net", "invalid", "test"}
)
_INTERNAL_SSRF_HOSTS = frozenset({"localhost", "metadata.google.internal", "metadata"})
_RESERVED_METADATA_HOSTS = _RESERVED_DOC_HOSTS | _INTERNAL_SSRF_HOSTS
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE | re.DOTALL)
_META_NAME_DESC_RE = re.compile(
    r"""\bname\s*=\s*(?:"description"|'description'|description\b)""",
    re.IGNORECASE,
)
_META_CONTENT_RE = re.compile(
    r"""\bcontent\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")

_LIVE_META_LOCK = threading.Lock()
_LIVE_META_CACHE: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
_LIVE_META_CACHE_MAX = 512
_LIVE_META_TTL_SEC = 480.0


def _sanitize_html_text(
    raw_text: str, max_len: int, *, word_boundary_ellipsis: bool = False
) -> Optional[str]:
    stripped = _HTML_TAG_STRIP_RE.sub(" ", raw_text or "")
    cleaned = " ".join(html.unescape(stripped).split()).strip()
    if not cleaned:
        return None
    if len(cleaned) <= max_len:
        return cleaned
    if word_boundary_ellipsis and max_len > 6:
        budget = max_len - 3
        clipped = cleaned[: budget + 1]
        if " " in clipped:
            head = clipped.rsplit(" ", 1)[0].rstrip(" ,;:-")
            if len(head) >= max(8, budget // 2):
                return f"{head}..."
        return f"{cleaned[:budget].rstrip()}..."
    return cleaned[:max_len].rstrip()


def _extract_title_and_description(html_text: str) -> Tuple[Optional[str], Optional[str]]:
    title_val: Optional[str] = None
    desc_val: Optional[str] = None

    class _HeadMetaParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.in_title = False
            self.title_chunks: List[str] = []
            self.description: Optional[str] = None

        def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            t = tag.lower()
            if t == "title":
                self.in_title = True
            elif t == "meta" and self.description is None:
                attr_map = {k.lower(): (v or "") for k, v in attrs if k}
                if attr_map.get("name", "").strip().lower() == "description":
                    raw_c = attr_map.get("content", "")
                    if raw_c:
                        self.description = raw_c

        def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            self.handle_starttag(tag, attrs)

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() == "title":
                self.in_title = False

        def handle_data(self, data: str) -> None:
            if self.in_title and data:
                self.title_chunks.append(data)

    try:
        parser = _HeadMetaParser()
        parser.feed(html_text or "")
        parser.close()
        if parser.title_chunks:
            title_val = _sanitize_html_text(" ".join(parser.title_chunks), 120)
        if parser.description:
            desc_val = _sanitize_html_text(
                parser.description, 200, word_boundary_ellipsis=True
            )
    except Exception:
        title_val = None
        desc_val = None

    if not title_val:
        m_title = _TITLE_TAG_RE.search(html_text or "")
        if m_title:
            title_val = _sanitize_html_text(m_title.group(1), 120)
    if not desc_val:
        for m_meta in _META_TAG_RE.finditer(html_text or ""):
            tag = m_meta.group(0)
            if _META_NAME_DESC_RE.search(tag):
                m_content = _META_CONTENT_RE.search(tag)
                if m_content:
                    raw_val = m_content.group(1) or m_content.group(2) or m_content.group(3) or ""
                    desc_val = _sanitize_html_text(
                        raw_val, 200, word_boundary_ellipsis=True
                    )
                    if desc_val:
                        break
    return title_val, desc_val


_HTML_META_REFRESH_URL_RE = re.compile(
    r"(?:^|;)\s*url\s*=\s*['\"]?([^'\"\s;>]+)", re.IGNORECASE
)
_HTML_SCRIPT_REDIRECT_RE = re.compile(
    r"(?:window\s*\.\s*location(?:\s*\.\s*href)?|top\s*\.\s*location(?:\s*\.\s*href)?|location\s*\.\s*href)\s*=\s*['\"]([^'\"]+)['\"]"
    r"|(?:window\s*\.\s*)?location\s*\.\s*(?:replace|assign)\s*\(\s*['\"]([^'\"]+)['\"]\s*\)",
    re.IGNORECASE,
)
_HTML_SAFE_WARNING_SENTENCE_RE = re.compile(
    r"\b(?:never\s+(?:share|enter|disclose|give|send|download|install|pay)|"
    r"do\s+not\s+(?:share|enter|disclose|give|send|download|install|pay)|"
    r"don't\s+(?:share|enter|disclose|give|send|download|install|pay)|"
    r"fraudsters?\b|scammers?\b|beware\b|awareness\b|eppudu\b|cheppakandi\b|evvariki\b)\b",
    re.IGNORECASE,
)
_HTML_OTP_PROMPT_RE = re.compile(
    r"\b(?:enter|verify|submit|confirm|share|provide|type|input)\b[^.!?\n]{0,45}\b(?:otp|one[- ]time[- ]password|cvv)\b"
    r"|\b(?:otp|cvv)\b[^.!?\n]{0,25}\b(?:required|verification|verify|needed)\b",
    re.IGNORECASE,
)
_HTML_UPI_PIN_OR_PAY_RE = re.compile(
    r"\b(?:enter|verify|confirm|submit|type)\b[^.!?\n]{0,45}\b(?:upi\s*pin|m-?pin|atm\s*pin)\b"
    r"|\b(?:upi\s*pin|m-?pin)\b[^.!?\n]{0,25}\b(?:required|to\s+claim|to\s+receive)\b"
    r"|\b(?:pay|send|transfer)\b[^.!?\n]{0,45}\b(?:registration\s+fee|verification\s+fee|processing\s+fee|security\s+deposit|₹\s*\d+|rs\.?\s*\d+)\b"
    r"|\bscan\s+(?:this\s+)?qr\b[^.!?\n]{0,45}\b(?:pay|pin|claim|cashback)\b",
    re.IGNORECASE,
)
_HTML_UPI_HANDLE_RE = re.compile(
    r"\b[a-zA-Z0-9._-]{2,}@(?:oksbi|okaxis|okicici|okhdfcbank|ybl|ibl|axl|paytm|upi|apl|sbi|icici|hdfc|axis|kotak)\b",
    re.IGNORECASE,
)
_HTML_APK_PROMPT_RE = re.compile(
    r"\b(?:download|install|update|get)\b[^.!?\n]{0,50}(?:\.apk\b|\bapk\b|\bandroid\s+app\b)"
    r"|[a-zA-Z0-9._-]+\.apk\b",
    re.IGNORECASE,
)
_HTML_CLAIM_BRAND_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("SBI", re.compile(r"\b(?:sbi|state\s+bank\s+of\s+india)\b", re.IGNORECASE)),
    ("HDFC", re.compile(r"\bhdfc(?:\s+bank)?\b", re.IGNORECASE)),
    ("ICICI", re.compile(r"\bicici(?:\s+bank)?\b", re.IGNORECASE)),
    ("AXIS", re.compile(r"\baxis\s+bank\b", re.IGNORECASE)),
    ("FLIPKART", re.compile(r"\bflipkart\b", re.IGNORECASE)),
    ("AMAZON", re.compile(r"\bamazon\b", re.IGNORECASE)),
    ("TCS", re.compile(r"\b(?:tcs|tata\s+consultancy\s+services)\b", re.IGNORECASE)),
    ("WIPRO", re.compile(r"\bwipro\b", re.IGNORECASE)),
    ("INFOSYS", re.compile(r"\binfosys\b", re.IGNORECASE)),
    ("MYNTRA", re.compile(r"\bmyntra\b", re.IGNORECASE)),
    ("NYKAA", re.compile(r"\bnykaa\b", re.IGNORECASE)),
    ("MEESHO", re.compile(r"\bmeesho\b", re.IGNORECASE)),
    ("ZOMATO", re.compile(r"\bzomato\b", re.IGNORECASE)),
    ("SWIGGY", re.compile(r"\bswiggy\b", re.IGNORECASE)),
    ("PAYTM", re.compile(r"\bpaytm\b", re.IGNORECASE)),
    ("PHONEPE", re.compile(r"\bphonepe\b", re.IGNORECASE)),
    ("GOOGLE", re.compile(r"\bgoogle\b", re.IGNORECASE)),
    ("UIDAI", re.compile(r"\b(?:uidai|aadhaar)\b", re.IGNORECASE)),
    ("EPFO", re.compile(r"\bepfo\b", re.IGNORECASE)),
    ("INDIA POST", re.compile(r"\bindia\s+post\b", re.IGNORECASE)),
    ("MICROSOFT", re.compile(r"\bmicrosoft\b", re.IGNORECASE)),
)
_HTML_TWO_LEVEL_SUFFIXES = {"co.in", "org.in", "net.in", "gov.in", "ac.in", "edu.in", "co.uk", "com.au"}


def _simple_reg_domain(hostname: str) -> str:
    host = (hostname or "").strip().lower().rstrip(".")
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return host
    last_two = ".".join(parts[-2:])
    if last_two in _HTML_TWO_LEVEL_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def _is_cross_domain_url(base_url: str, target_url: str) -> bool:
    try:
        base_host = (urlparse(base_url).hostname or "").lower()
        target_parsed = urlparse(target_url)
        target_scheme = (target_parsed.scheme or "").lower()
        if target_scheme not in {"http", "https"}:
            return False
        target_host = (target_parsed.hostname or "").lower()
        if not base_host or not target_host:
            return False
        return _simple_reg_domain(base_host) != _simple_reg_domain(target_host)
    except Exception:
        return False


def _extract_html_page_signals(html_text: str, base_url: str) -> Dict[str, Any]:
    """Bounded, zero-JS HTML signal extraction for forms, credentials, redirects, brands, and APK lures."""
    signals: Dict[str, Any] = {
        "has_password_input": False,
        "sensitive_field_hints": [],
        "form_actions": [],
        "cross_domain_form_actions": [],
        "meta_refresh_url": None,
        "script_redirect_url": None,
        "apk_links": [],
        "page_otp_prompt": False,
        "page_upi_pin_or_payment_prompt": False,
        "page_upi_handles": [],
        "page_apk_prompt": False,
        "claimed_brands": [],
    }
    if not html_text:
        return signals

    class _PageSignalParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.in_script = False
            self.in_style = False
            self.in_title = False
            self.has_password_input = False
            self.sensitive_hints: List[str] = []
            self.form_actions: List[str] = []
            self.meta_refresh_url: Optional[str] = None
            self.script_chunks: List[str] = []
            self.title_chunks: List[str] = []
            self.text_chunks: List[str] = []
            self.text_len = 0
            self.apk_links: List[str] = []

        def _add_hint(self, hint: str) -> None:
            if hint not in self.sensitive_hints:
                self.sensitive_hints.append(hint)

        def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            t = tag.lower()
            attr_map = {k.lower(): (v or "") for k, v in attrs if k}
            if t == "script":
                self.in_script = True
            elif t == "style":
                self.in_style = True
            elif t == "title":
                self.in_title = True
            elif t == "form":
                raw_action = attr_map.get("action", "").strip()
                if raw_action and not raw_action.startswith(("#", "javascript:", "mailto:")):
                    resolved = urljoin(base_url, raw_action)
                    if resolved not in self.form_actions and len(self.form_actions) < 5:
                        self.form_actions.append(resolved)
            elif t == "input":
                in_type = attr_map.get("type", "").strip().lower()
                hint_blob = " ".join(
                    [
                        attr_map.get("name", ""),
                        attr_map.get("id", ""),
                        attr_map.get("placeholder", ""),
                        attr_map.get("aria-label", ""),
                    ]
                ).lower()
                if in_type == "password" or re.search(r"\b(?:password|passcode|passwd)\b", hint_blob):
                    self.has_password_input = True
                    self._add_hint("password")
                if re.search(r"\b(?:otp|one.?time.?pass|verification.?code)\b", hint_blob):
                    self._add_hint("otp")
                if re.search(r"\b(?:upi.?pin|mpin|m-pin|atm.?pin)\b", hint_blob):
                    self._add_hint("upi_pin")
                if re.search(r"\b(?:cvv|cvc)\b", hint_blob):
                    self._add_hint("cvv")
                if re.search(r"\b(?:emp.?id|employee.?id|staff.?id|corp.?id)\b", hint_blob):
                    self._add_hint("emp_id")
            elif t == "meta" and self.meta_refresh_url is None:
                if attr_map.get("http-equiv", "").strip().lower() == "refresh":
                    content = attr_map.get("content", "")
                    m_ref = _HTML_META_REFRESH_URL_RE.search(content)
                    if m_ref:
                        raw_target = m_ref.group(1).strip()
                        if raw_target and not raw_target.startswith(("#", "javascript:")):
                            self.meta_refresh_url = urljoin(base_url, raw_target)
            elif t == "a":
                href = attr_map.get("href", "").strip()
                if href and not href.startswith(("#", "javascript:", "mailto:")):
                    resolved_href = urljoin(base_url, href)
                    path_low = (urlparse(resolved_href).path or "").lower()
                    if path_low.endswith(".apk") and resolved_href not in self.apk_links and len(self.apk_links) < 5:
                        self.apk_links.append(resolved_href)

        def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            self.handle_starttag(tag, attrs)

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t == "script":
                self.in_script = False
            elif t == "style":
                self.in_style = False
            elif t == "title":
                self.in_title = False

        def handle_data(self, data: str) -> None:
            if not data:
                return
            if self.in_script:
                if sum(len(c) for c in self.script_chunks) < 6000:
                    self.script_chunks.append(data[:1500])
                return
            if self.in_style:
                return
            if self.in_title:
                self.title_chunks.append(data[:200])
            if self.text_len < 4000:
                piece = data[: 4000 - self.text_len]
                self.text_chunks.append(piece)
                self.text_len += len(piece)

    try:
        parser = _PageSignalParser()
        parser.feed(html_text)
        parser.close()
    except Exception:
        return signals

    signals["has_password_input"] = bool(parser.has_password_input)
    signals["sensitive_field_hints"] = list(parser.sensitive_hints)
    signals["form_actions"] = list(parser.form_actions)
    signals["cross_domain_form_actions"] = [
        act for act in parser.form_actions if _is_cross_domain_url(base_url, act)
    ]
    signals["meta_refresh_url"] = parser.meta_refresh_url
    signals["apk_links"] = list(parser.apk_links)

    if parser.meta_refresh_url and (urlparse(parser.meta_refresh_url).path or "").lower().endswith(".apk"):
        if parser.meta_refresh_url not in signals["apk_links"]:
            signals["apk_links"].append(parser.meta_refresh_url)

    script_blob = "\n".join(parser.script_chunks)
    if script_blob:
        m_js = _HTML_SCRIPT_REDIRECT_RE.search(script_blob)
        if m_js:
            raw_js_target = (m_js.group(1) or m_js.group(2) or "").strip()
            if raw_js_target and not raw_js_target.startswith(("#", "javascript:")):
                resolved_js = urljoin(base_url, raw_js_target)
                signals["script_redirect_url"] = resolved_js
                if (urlparse(resolved_js).path or "").lower().endswith(".apk") and resolved_js not in signals["apk_links"]:
                    signals["apk_links"].append(resolved_js)

    visible_text = " ".join(" ".join(parser.text_chunks).split())
    title_text = " ".join(" ".join(parser.title_chunks).split())
    brand_source = f"{title_text} {visible_text}".strip()
    claimed: List[str] = []
    for brand_name, pat in _HTML_CLAIM_BRAND_PATTERNS:
        if pat.search(brand_source):
            claimed.append(brand_name)
    signals["claimed_brands"] = claimed[:6]

    if visible_text:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", visible_text) if s.strip()]
        active_sentences = [s for s in sentences if not _HTML_SAFE_WARNING_SENTENCE_RE.search(s)]
        active_text = " ".join(active_sentences)
        if active_text:
            signals["page_otp_prompt"] = bool(_HTML_OTP_PROMPT_RE.search(active_text))
            upi_handles = sorted({m.group(0).lower() for m in _HTML_UPI_HANDLE_RE.finditer(active_text)})
            signals["page_upi_handles"] = upi_handles[:5]
            signals["page_upi_pin_or_payment_prompt"] = bool(
                _HTML_UPI_PIN_OR_PAY_RE.search(active_text) or upi_handles
            )
            signals["page_apk_prompt"] = bool(
                signals["apk_links"] or _HTML_APK_PROMPT_RE.search(active_text)
            )
    elif signals["apk_links"]:
        signals["page_apk_prompt"] = True

    return signals


_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


class _SsrfBlockedError(Exception):
    """Raised fail-closed when a socket connection attempts a disallowed or unpinned IP."""


def _is_ip_disallowed(ip_obj: Any) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj in _NAT64_WELL_KNOWN_PREFIX:
            embedded_v4 = ipaddress.IPv4Address(ip_obj.packed[-4:])
            return _is_ip_disallowed(embedded_v4)
        if ip_obj.ipv4_mapped is not None:
            return _is_ip_disallowed(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or (hasattr(ip_obj, "is_global") and not ip_obj.is_global)
    )


def _resolve_and_validate_host_ips(
    host: str, port: Optional[int] = None
) -> Tuple[bool, str, str, List[str]]:
    clean_host = (host or "").strip().strip("[]").lower()
    if not clean_host:
        return False, "ERROR", "Missing hostname", []
    if clean_host in _INTERNAL_SSRF_HOSTS or clean_host.endswith(
        (".local", ".internal", ".localhost")
    ):
        return False, "SSRF_BLOCKED", f"Blocked internal hostname: {clean_host}", []
    if clean_host in _RESERVED_DOC_HOSTS or clean_host.endswith(".example"):
        return False, "SKIPPED", f"Reserved documentation host: {clean_host}", []

    try:
        ip_literal = ipaddress.ip_address(clean_host)
        if _is_ip_disallowed(ip_literal):
            return False, "SSRF_BLOCKED", f"Blocked non-public IP: {clean_host}", []
        return True, "OK", "OK", [str(ip_literal)]
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
        if not infos:
            return False, "UNAVAILABLE", f"DNS resolution returned no records for {clean_host}", []
        validated_ips: List[str] = []
        seen_ips = set()
        for info in infos:
            addr = info[4][0]
            ip_str = str(addr).split("%", 1)[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if _is_ip_disallowed(ip_obj):
                return (
                    False,
                    "SSRF_BLOCKED",
                    f"DNS resolved to blocked non-public IP ({ip_str})",
                    [],
                )
            norm_ip = str(ip_obj)
            if norm_ip not in seen_ips:
                seen_ips.add(norm_ip)
                validated_ips.append(norm_ip)
        if not validated_ips:
            return False, "UNAVAILABLE", f"DNS resolution returned no usable IPs for {clean_host}", []
        return True, "OK", "OK", validated_ips
    except Exception:
        return False, "UNAVAILABLE", f"DNS lookup failed or network offline for {clean_host}", []


def _validate_hop_target_with_ips(raw_url: str) -> Tuple[bool, str, str, List[str]]:
    """SSRF validator returning `(allowed, status_code_or_ok, reason, validated_ips)`."""
    trimmed = (raw_url or "").strip()
    if not trimmed:
        return False, "ERROR", "Empty URL", []
    parsed = urlparse(trimmed if "://" in trimmed else f"https://{trimmed}")
    if parsed.scheme.lower() not in {"http", "https"}:
        return False, "SSRF_BLOCKED", f"Blocked non-HTTP(S) scheme: {parsed.scheme}", []
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "ERROR", "Missing hostname", []
    return _resolve_and_validate_host_ips(host, parsed.port)


def _validate_hop_target(raw_url: str) -> Tuple[bool, str, str]:
    """SSRF validator returning `(allowed, status_code_or_ok, reason)`."""
    allowed, status, reason, _ips = _validate_hop_target_with_ips(raw_url)
    return allowed, status, reason


def _build_pinned_httpx_transport(
    timeout_sec: float,
) -> Tuple[Any, Any]:
    """Creates an httpx transport backed by a fail-closed IP-pinned httpcore SyncBackend."""
    import httpcore  # type: ignore
    import httpx  # type: ignore

    class _PinnedPublicNetworkBackend(httpcore.SyncBackend):
        def __init__(self) -> None:
            self._pinned_lock = threading.Lock()
            self._pinned_by_host: Dict[str, List[str]] = {}
            self.last_connected_ip: Optional[str] = None

        def pin_host(self, host: str, ips: List[str]) -> None:
            clean = (host or "").strip().strip("[]").lower()
            with self._pinned_lock:
                self._pinned_by_host[clean] = list(ips)

        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: Optional[float] = None,
            local_address: Optional[str] = None,
            socket_options: Any = None,
        ) -> Any:
            clean = (host or "").strip().strip("[]").lower()
            with self._pinned_lock:
                pinned_ips = list(self._pinned_by_host.get(clean) or [])

            if not pinned_ips:
                ok, _st, reason, resolved_ips = _resolve_and_validate_host_ips(clean, port)
                if not ok or not resolved_ips:
                    raise _SsrfBlockedError(reason)
                pinned_ips = resolved_ips
                with self._pinned_lock:
                    self._pinned_by_host[clean] = list(pinned_ips)

            validated_candidates: List[str] = []
            for ip_str in pinned_ips:
                try:
                    ip_obj = ipaddress.ip_address(str(ip_str).split("%", 1)[0])
                except ValueError as exc:
                    raise _SsrfBlockedError(f"Invalid pinned IP address: {ip_str}") from exc
                if _is_ip_disallowed(ip_obj):
                    raise _SsrfBlockedError(f"Blocked non-public pinned IP: {ip_obj}")
                validated_candidates.append(str(ip_obj))

            if not validated_candidates:
                raise _SsrfBlockedError(f"No validated public IP candidates for {clean}")

            last_exc: Optional[Exception] = None
            for target_ip in validated_candidates:
                try:
                    # Connect directly to the validated IP while preserving Host header & TLS SNI on the origin
                    stream = super().connect_tcp(
                        target_ip,
                        port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                    self.last_connected_ip = target_ip
                    return stream
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
            raise _SsrfBlockedError(f"Failed to connect to validated IPs for {clean}")

    class _PinnedPublicTransport(httpx.HTTPTransport):
        def __init__(self, backend: _PinnedPublicNetworkBackend) -> None:
            super().__init__(
                verify=True,
                trust_env=False,
                http1=True,
                http2=False,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=0),
                retries=0,
            )
            ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
            self._pool.close()
            self._pool = httpcore.ConnectionPool(
                ssl_context=ssl_context,
                max_connections=4,
                max_keepalive_connections=0,
                keepalive_expiry=0.0,
                http1=True,
                http2=False,
                retries=0,
                network_backend=backend,
            )

    backend = _PinnedPublicNetworkBackend()
    transport = _PinnedPublicTransport(backend)
    return transport, backend


_APK_MIME_TYPES = frozenset(
    {
        "application/vnd.android.package-archive",
        "application/x-apk",
    }
)
_CD_FILENAME_STAR_RE = re.compile(
    r"filename\*\s*=\s*(?:[a-zA-Z0-9_-]+'')?([^;]+)",
    re.IGNORECASE,
)
_CD_FILENAME_RE = re.compile(
    r'filename\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|([^;\s]+))',
    re.IGNORECASE,
)


def _extract_download_metadata(
    url: str, headers: Any
) -> Dict[str, Any]:
    """Inspects Content-Type and Content-Disposition headers safely without reading binary bodies."""
    raw_ctype = (headers.get("content-type") or "").strip()
    mime_type = raw_ctype.split(";", 1)[0].strip().lower()
    raw_cdisp = (headers.get("content-disposition") or "").strip()

    cdisp_filename = ""
    if raw_cdisp:
        m_star = _CD_FILENAME_STAR_RE.search(raw_cdisp)
        if m_star:
            cdisp_filename = unquote(m_star.group(1).strip().strip("\"'"))
        else:
            m_fn = _CD_FILENAME_RE.search(raw_cdisp)
            if m_fn:
                cdisp_filename = (
                    m_fn.group(1) or m_fn.group(2) or m_fn.group(3) or ""
                ).strip()
    if cdisp_filename:
        cdisp_filename = cdisp_filename.replace("\\", "/").rsplit("/", 1)[-1].strip()

    path_segment = (urlparse(url).path or "").rsplit("/", 1)[-1].strip()
    url_filename = unquote(path_segment) if "." in path_segment else ""
    suggested_filename = cdisp_filename or url_filename

    apk_indicators: List[str] = []
    if mime_type in _APK_MIME_TYPES:
        apk_indicators.append("APK_MIME_TYPE")
    if cdisp_filename.lower().endswith(".apk"):
        apk_indicators.append("APK_CONTENT_DISPOSITION")
    elif (
        url_filename.lower().endswith(".apk")
        and mime_type
        and "text/html" not in mime_type
        and "application/xhtml" not in mime_type
    ):
        apk_indicators.append("APK_URL_EXTENSION")

    is_apk_download = bool(
        "APK_MIME_TYPE" in apk_indicators
        or "APK_CONTENT_DISPOSITION" in apk_indicators
        or "APK_URL_EXTENSION" in apk_indicators
    )
    return {
        "content_type": mime_type or None,
        "content_disposition": raw_cdisp or None,
        "download_filename": suggested_filename or None,
        "is_apk_download": is_apk_download,
        "apk_indicators": apk_indicators,
    }


def _redirect_visit_key(raw_url: str) -> str:
    parsed = urlparse((raw_url or "").strip())
    scheme = (parsed.scheme or "https").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    netloc = host if (port is None or port == default_port) else f"{host}:{port}"
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def is_safe_public_target(raw_url: str) -> Tuple[bool, str]:
    """Strict SSRF guard: blocks non-HTTP(S), reserved hosts, and private/loopback/link-local IPs."""
    allowed, _status, reason = _validate_hop_target(raw_url)
    return allowed, reason


def invalidate_live_url_metadata(raw_url: str) -> None:
    """Clears cached live HTML metadata for a URL (used after active-learning retraining)."""
    trimmed = (raw_url or "").strip()
    if not trimmed:
        return
    norm = normalize_url_for_reputation(trimmed)
    keys = {norm["normalized_url"], norm["canonical_key"], trimmed}
    with _LIVE_META_LOCK:
        for k in keys:
            _LIVE_META_CACHE.pop(k, None)


def inspect_live_url_metadata(
    raw_url: str,
    *,
    timeout_sec: float = 1.8,
    max_bytes: int = 51200,
    max_redirects: int = 4,
    cache_ttl_sec: float = _LIVE_META_TTL_SEC,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """SSRF-safe, no-JS live metadata & hop-validated redirect inspector (<=50KB text/html, TTL cached)."""
    base_url = (raw_url or "").strip()
    if not base_url:
        return {
            "fetch_status": "ERROR",
            "http_status": None,
            "final_url": base_url,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "HOST_PATH_RULE",
            "reason": "Empty URL",
            "cross_domain_redirect": False,
        }

    bounded_timeout = min(2.0, max(0.2, float(timeout_sec)))
    fetch_start_mono = time.monotonic()

    # Check SSRF guard BEFORE env-skip so localhost / 169.254.169.254 are always explicitly flagged SSRF_BLOCKED
    initial_allowed, initial_status, initial_reason, initial_ips = _validate_hop_target_with_ips(
        base_url
    )
    if not initial_allowed and initial_status == "SSRF_BLOCKED":
        return {
            "fetch_status": "SSRF_BLOCKED",
            "http_status": None,
            "final_url": base_url,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "HOST_PATH_RULE",
            "reason": initial_reason,
            "cross_domain_redirect": False,
        }

    if (
        os.getenv("KAVACHNET_DISABLE_REMOTE_REPUTATION", "").strip() == "1"
        or os.getenv("KAVACHNET_DISABLE_LIVE_METADATA", "").strip() == "1"
    ):
        return {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": base_url,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "HOST_PATH_RULE",
            "reason": "Live HTTP metadata fetch disabled by configuration.",
            "cross_domain_redirect": False,
        }

    if not initial_allowed:
        return {
            "fetch_status": initial_status,
            "http_status": None,
            "final_url": base_url,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "HOST_PATH_RULE",
            "reason": initial_reason,
            "cross_domain_redirect": False,
        }

    cache_key = normalize_url_for_reputation(base_url)["normalized_url"]
    now_mono = time.monotonic()
    if use_cache:
        with _LIVE_META_LOCK:
            cached_entry = _LIVE_META_CACHE.get(cache_key)
            if cached_entry is not None:
                exp_ts, payload = cached_entry
                if now_mono < exp_ts:
                    _LIVE_META_CACHE.move_to_end(cache_key)
                    return deepcopy(payload)
                _LIVE_META_CACHE.pop(cache_key, None)

    def _store_cache(res: Dict[str, Any]) -> Dict[str, Any]:
        if use_cache and cache_ttl_sec > 0:
            with _LIVE_META_LOCK:
                _LIVE_META_CACHE[cache_key] = (time.monotonic() + float(cache_ttl_sec), deepcopy(res))
                _LIVE_META_CACHE.move_to_end(cache_key)
                while len(_LIVE_META_CACHE) > _LIVE_META_CACHE_MAX:
                    _LIVE_META_CACHE.popitem(last=False)
        return res

    bounded_bytes = min(51200, max(1024, int(max_bytes)))
    bounded_hops = min(4, max(0, int(max_redirects)))
    current_url = base_url if "://" in base_url else f"https://{base_url}"
    redirect_hops: List[str] = []
    visited_keys = {_redirect_visit_key(current_url)}
    deadline_mono = fetch_start_mono + bounded_timeout

    transport = None
    pinned_backend = None
    try:
        import httpx  # type: ignore

        is_real_httpx_client = getattr(httpx.Client, "__module__", "").startswith("httpx")
        if is_real_httpx_client:
            try:
                transport, pinned_backend = _build_pinned_httpx_transport(bounded_timeout)
            except Exception:
                return _store_cache(
                    {
                        "fetch_status": "ERROR",
                        "http_status": None,
                        "final_url": current_url,
                        "redirect_hops": redirect_hops,
                        "page_title": None,
                        "meta_description": None,
                        "source": "HOST_PATH_RULE",
                        "reason": "Fail-closed: unable to initialize IP-pinned HTTP transport.",
                        "cross_domain_redirect": False,
                    }
                )

        client_kwargs: Dict[str, Any] = {
            "timeout": bounded_timeout,
            "follow_redirects": False,
            "trust_env": False,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        with httpx.Client(**client_kwargs) as client:
            for hop_idx in range(bounded_hops + 1):
                remaining_budget = deadline_mono - time.monotonic()
                if remaining_budget <= 0.01:
                    return _store_cache(
                        {
                            "fetch_status": "TIMEOUT",
                            "http_status": None,
                            "final_url": current_url,
                            "redirect_hops": redirect_hops,
                            "page_title": None,
                            "meta_description": None,
                            "source": "HOST_PATH_RULE",
                            "reason": "Live URL fetch exceeded cumulative timeout budget.",
                            "cross_domain_redirect": False,
                        }
                    )

                if hop_idx == 0:
                    hop_ips = initial_ips
                else:
                    hop_ok, hop_status, hop_reason, hop_ips = _validate_hop_target_with_ips(
                        current_url
                    )
                    if not hop_ok:
                        return _store_cache(
                            {
                                "fetch_status": hop_status,
                                "http_status": None,
                                "final_url": current_url,
                                "redirect_hops": redirect_hops,
                                "page_title": None,
                                "meta_description": None,
                                "source": "HOST_PATH_RULE",
                                "reason": f"Redirect target blocked/unreachable: {hop_reason}",
                                "cross_domain_redirect": False,
                            }
                        )

                if pinned_backend is not None and hop_ips:
                    cur_host = (urlparse(current_url).hostname or "").strip().lower()
                    pinned_backend.pin_host(cur_host, hop_ips)

                remaining_budget = deadline_mono - time.monotonic()
                if remaining_budget <= 0.01:
                    return _store_cache(
                        {
                            "fetch_status": "TIMEOUT",
                            "http_status": None,
                            "final_url": current_url,
                            "redirect_hops": redirect_hops,
                            "page_title": None,
                            "meta_description": None,
                            "source": "HOST_PATH_RULE",
                            "reason": "Live URL fetch exceeded cumulative timeout budget.",
                            "cross_domain_redirect": False,
                        }
                    )

                hop_timeout = httpx.Timeout(
                    remaining_budget, connect=min(remaining_budget, 1.2)
                )
                with client.stream(
                    "GET",
                    current_url,
                    timeout=hop_timeout,
                    headers={
                        "User-Agent": "KavachNetInspector/1.2 (+no-js-safe)",
                        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                    },
                ) as resp:
                    status_code = int(resp.status_code)
                    if status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            return _store_cache(
                                {
                                    "fetch_status": "ERROR",
                                    "http_status": status_code,
                                    "final_url": current_url,
                                    "redirect_hops": redirect_hops,
                                    "page_title": None,
                                    "meta_description": None,
                                    "source": "HOST_PATH_RULE",
                                    "reason": f"HTTP {status_code} redirect missing Location header.",
                                    "cross_domain_redirect": False,
                                }
                            )
                        next_url = urljoin(current_url, location.strip())
                        redirect_hops.append(current_url)
                        current_url = next_url
                        next_key = _redirect_visit_key(next_url)
                        if next_key in visited_keys:
                            return _store_cache(
                                {
                                    "fetch_status": "ERROR",
                                    "http_status": status_code,
                                    "final_url": current_url,
                                    "redirect_hops": redirect_hops,
                                    "redirect_loop": True,
                                    "page_title": None,
                                    "meta_description": None,
                                    "source": "HOST_PATH_RULE",
                                    "reason": f"Redirect loop detected targeting previously visited URL ({next_url}).",
                                    "cross_domain_redirect": False,
                                }
                            )
                        visited_keys.add(next_key)
                        if hop_idx == bounded_hops:
                            return _store_cache(
                                {
                                    "fetch_status": "ERROR",
                                    "http_status": status_code,
                                    "final_url": current_url,
                                    "redirect_hops": redirect_hops,
                                    "page_title": None,
                                    "meta_description": None,
                                    "source": "HOST_PATH_RULE",
                                    "reason": f"Exceeded maximum redirect hops ({bounded_hops}).",
                                    "cross_domain_redirect": False,
                                }
                            )
                        continue

                    if status_code in {401, 403, 429}:
                        return _store_cache(
                            {
                                "fetch_status": "BLOCKED",
                                "http_status": status_code,
                                "final_url": current_url,
                                "redirect_hops": redirect_hops,
                                "page_title": None,
                                "meta_description": None,
                                "source": "HOST_PATH_RULE",
                                "reason": f"Target blocked automated metadata inspection (HTTP {status_code}).",
                                "cross_domain_redirect": False,
                            }
                        )

                    if status_code in {404, 410}:
                        return _store_cache(
                            {
                                "fetch_status": "NOT_FOUND",
                                "http_status": status_code,
                                "final_url": current_url,
                                "redirect_hops": redirect_hops,
                                "page_title": None,
                                "meta_description": None,
                                "source": "HOST_PATH_RULE",
                                "reason": f"Target page returned HTTP {status_code} Not Found.",
                                "cross_domain_redirect": False,
                            }
                        )

                    if status_code >= 500:
                        return _store_cache(
                            {
                                "fetch_status": "UNAVAILABLE",
                                "http_status": status_code,
                                "final_url": current_url,
                                "redirect_hops": redirect_hops,
                                "page_title": None,
                                "meta_description": None,
                                "source": "HOST_PATH_RULE",
                                "reason": f"Target server returned HTTP {status_code}.",
                                "cross_domain_redirect": False,
                            }
                        )

                    if status_code >= 400:
                        return _store_cache(
                            {
                                "fetch_status": "ERROR",
                                "http_status": status_code,
                                "final_url": current_url,
                                "redirect_hops": redirect_hops,
                                "page_title": None,
                                "meta_description": None,
                                "source": "HOST_PATH_RULE",
                                "reason": f"Target returned client error HTTP {status_code}.",
                                "cross_domain_redirect": False,
                            }
                        )

                    dl_meta = _extract_download_metadata(current_url, resp.headers)
                    ctype = str(dl_meta.get("content_type") or "")
                    if dl_meta.get("is_apk_download") or (
                        ctype and "text/html" not in ctype and "application/xhtml" not in ctype
                    ):
                        if dl_meta.get("is_apk_download"):
                            fname = dl_meta.get("download_filename") or "unknown.apk"
                            mime_note = ctype or "unspecified"
                            reason_msg = (
                                f"Android APK download detected (filename={fname}, "
                                f"content-type={mime_note}); binary body read skipped."
                            )
                        else:
                            reason_msg = f"Non-HTML response ({ctype}); body read skipped."
                        non_html_payload: Dict[str, Any] = {
                            "fetch_status": "OK",
                            "http_status": status_code,
                            "final_url": current_url,
                            "redirect_hops": redirect_hops,
                            "page_title": None,
                            "meta_description": None,
                            "source": "LIVE_METADATA",
                            "reason": reason_msg,
                            "cross_domain_redirect": False,
                            "content_type": dl_meta.get("content_type"),
                            "content_disposition": dl_meta.get("content_disposition"),
                            "download_filename": dl_meta.get("download_filename"),
                            "is_apk_download": bool(dl_meta.get("is_apk_download")),
                            "apk_indicators": list(dl_meta.get("apk_indicators") or []),
                        }
                        if pinned_backend is not None and pinned_backend.last_connected_ip:
                            non_html_payload["resolved_ip"] = pinned_backend.last_connected_ip
                        return _store_cache(non_html_payload)

                    collected = bytearray()
                    for chunk in resp.iter_bytes():
                        if time.monotonic() > deadline_mono:
                            return _store_cache(
                                {
                                    "fetch_status": "TIMEOUT",
                                    "http_status": None,
                                    "final_url": current_url,
                                    "redirect_hops": redirect_hops,
                                    "page_title": None,
                                    "meta_description": None,
                                    "source": "HOST_PATH_RULE",
                                    "reason": "Live URL fetch exceeded cumulative timeout budget.",
                                    "cross_domain_redirect": False,
                                }
                            )
                        if not chunk:
                            continue
                        remaining = bounded_bytes - len(collected)
                        if remaining <= 0:
                            break
                        collected.extend(chunk[:remaining])
                        if len(collected) >= bounded_bytes:
                            break

                    html_chunk = bytes(collected).decode("utf-8", errors="ignore")
                    title, desc = _extract_title_and_description(html_chunk)
                    page_signals = _extract_html_page_signals(html_chunk, current_url)
                    ok_payload: Dict[str, Any] = {
                        "fetch_status": "OK",
                        "http_status": status_code,
                        "final_url": current_url,
                        "redirect_hops": redirect_hops,
                        "page_title": title,
                        "meta_description": desc,
                        "source": "LIVE_METADATA",
                        "reason": "Fetched live HTML metadata safely.",
                        "cross_domain_redirect": False,
                        "content_type": dl_meta.get("content_type"),
                        "content_disposition": dl_meta.get("content_disposition"),
                        "download_filename": dl_meta.get("download_filename"),
                        "is_apk_download": False,
                        "apk_indicators": [],
                        "page_signals": page_signals,
                    }
                    if pinned_backend is not None and pinned_backend.last_connected_ip:
                        ok_payload["resolved_ip"] = pinned_backend.last_connected_ip
                    return _store_cache(ok_payload)
    except _SsrfBlockedError as exc:
        return _store_cache(
            {
                "fetch_status": "SSRF_BLOCKED",
                "http_status": None,
                "final_url": current_url,
                "redirect_hops": redirect_hops,
                "page_title": None,
                "meta_description": None,
                "source": "HOST_PATH_RULE",
                "reason": str(exc) or "Blocked SSRF connection to non-public or unpinned IP.",
                "cross_domain_redirect": False,
            }
        )
    except Exception as exc:
        cls_name = type(exc).__name__.lower()
        if "timeout" in cls_name or isinstance(exc, TimeoutError):
            return _store_cache(
                {
                    "fetch_status": "TIMEOUT",
                    "http_status": None,
                    "final_url": current_url,
                    "redirect_hops": redirect_hops,
                    "page_title": None,
                    "meta_description": None,
                    "source": "HOST_PATH_RULE",
                    "reason": "Live URL fetch timed out.",
                    "cross_domain_redirect": False,
                }
            )
        return _store_cache(
            {
                "fetch_status": "UNAVAILABLE",
                "http_status": None,
                "final_url": current_url,
                "redirect_hops": redirect_hops,
                "page_title": None,
                "meta_description": None,
                "source": "HOST_PATH_RULE",
                "reason": "Target unreachable or connection failed offline.",
                "cross_domain_redirect": False,
            }
        )

    finally:
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass

    return _store_cache(
        {
            "fetch_status": "ERROR",
            "http_status": None,
            "final_url": current_url,
            "redirect_hops": redirect_hops,
            "page_title": None,
            "meta_description": None,
            "source": "HOST_PATH_RULE",
            "reason": "Unable to complete live HTTP inspection.",
            "cross_domain_redirect": False,
        }
    )


def safe_fetch_page_title(
    raw_url: str, timeout_sec: float = 1.5, max_bytes: int = 51200
) -> Optional[str]:
    """Optional SSRF-guarded metadata fetch (max 50KB, <=1.5s timeout, zero JS execution)."""
    if (
        os.getenv("KAVACHNET_DISABLE_REMOTE_REPUTATION", "").strip() == "1"
        or os.getenv("KAVACHNET_ENABLE_LIVE_PREVIEW", "").strip() != "1"
    ):
        return None
    meta = inspect_live_url_metadata(raw_url, timeout_sec=timeout_sec, max_bytes=max_bytes)
    if meta.get("fetch_status") == "OK":
        return meta.get("page_title")
    return None


def _format_tenant_label(hostname: str, registered_domain: str) -> str:
    host_l = (hostname or "").lower()
    reg_l = (registered_domain or "").lower()
    if not host_l or not reg_l or not host_l.endswith(reg_l):
        return ""
    prefix = host_l[: -len(reg_l)].rstrip(".")
    if not prefix:
        return ""
    labels = [
        lbl
        for lbl in prefix.split(".")
        if lbl and not re.match(r"^(?:www|wd\d+|jobs|careers|apply)$", lbl)
    ]
    if not labels:
        return ""
    raw_brand = labels[0].replace("-", " ").strip()
    special = {"paypal": "PayPal", "ibm": "IBM", "tcs": "TCS", "sbi": "SBI", "aws": "AWS"}
    return special.get(raw_brand.lower(), raw_brand.title())


def build_destination_preview(
    url_item: Dict[str, Any],
    page_title: Optional[str] = None,
    live_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds plain-English URL destination preview grounded in host/path or live fetched title."""
    host = str(url_item.get("hostname") or url_item.get("url") or "external-site").lower()
    reg = str(url_item.get("registered_domain") or host).lower()
    path = str(url_item.get("path") or "/")
    scheme = str(url_item.get("scheme") or "https").lower()
    u_class = str(url_item.get("url_classification") or "UNKNOWN")
    rep = str(url_item.get("reputation") or "UNVERIFIED_EXTERNAL_DOMAIN")
    risk_score = float(url_item.get("risk_score") or 0.0)
    threat_hit = bool(url_item.get("threat_intel_hit"))

    lm = live_metadata or url_item.get("live_metadata") or {}
    fetch_ok = lm.get("fetch_status") == "OK"
    resolved_title = page_title or (lm.get("page_title") if fetch_ok else None)
    final_url = str(lm.get("final_url") or "")
    final_host = (urlparse(final_url).hostname or "").lower() if final_url else host
    has_redirect = bool(lm.get("redirect_hops"))
    source = "LIVE_METADATA" if (fetch_ok or resolved_title) else "HOST_PATH_RULE"

    if threat_hit or u_class == "MALICIOUS":
        preview: Dict[str, Any] = {
            "summary": (
                f"High-risk destination on {host} flagged for phishing or malicious indicators — "
                "do not open or submit OTPs, passwords, or payments."
            ),
            "category": "SUSPICIOUS_LINK",
            "open_safety": "DO_NOT_OPEN",
            "source": source,
        }
    elif lm.get("fetch_status") == "SSRF_BLOCKED":
        target_label = final_host or host
        preview = {
            "summary": (
                f"Blocked unsafe redirect from {host} targeting restricted private/internal network ({target_label}) — "
                "do not open."
                if has_redirect
                else f"Blocked unsafe destination on {host} targeting restricted private/internal network — do not open."
            ),
            "category": "SUSPICIOUS_LINK",
            "open_safety": "DO_NOT_OPEN",
            "source": source,
        }
    elif lm.get("is_apk_download"):
        fname = str(lm.get("download_filename") or "Android package (.apk)")
        target_label = final_host or host
        if url_item.get("is_official") and scheme == "https" and not has_redirect:
            preview = {
                "summary": (
                    f"Verified official HTTPS domain {host} serves an Android APK download ({fname}) — "
                    "verify package authenticity before installing."
                ),
                "category": "OFFICIAL_SITE",
                "open_safety": "VERIFY_FIRST",
                "source": source,
            }
        else:
            preview = {
                "summary": (
                    f"Delivers an Android .apk download ({fname}) from an unverified destination ({target_label}) — "
                    "do not install unverified APK files."
                ),
                "category": "SUSPICIOUS_LINK",
                "open_safety": "DO_NOT_OPEN",
                "source": source,
            }
    elif u_class == "BENIGN" or (url_item.get("is_official") and scheme == "https" and u_class not in {"SUSPICIOUS", "MALICIOUS"}):
        preview = {
            "summary": f"Opens the verified official HTTPS portal on {host} (path: {path}).",
            "category": "OFFICIAL_SITE",
            "open_safety": "SAFE_TO_OPEN",
            "source": source,
        }
    elif rep == "LIKELY_CAREERS_PORTAL":
        preview = {
            "summary": (
                f"Likely corporate careers portal on {host} ({path}) — "
                "verify the job listing directly on the employer's main website before entering details."
            ),
            "category": "OFFICIAL_JOB_PORTAL",
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }
    elif rep == "ATS_HOSTED_PORTAL":
        ats_name = _ATS_PLATFORM_LABELS.get(reg, reg)
        tenant = _format_tenant_label(host, reg)
        tenant_phrase = f"{tenant} " if tenant else ""
        summary = (
            f"Opens a {tenant_phrase}job application portal hosted on {ats_name}."
            if scheme == "https"
            else f"Opens an unencrypted HTTP job portal on {host} ({ats_name}) — verify via company careers site."
        )
        preview = {
            "summary": summary,
            "category": "OFFICIAL_JOB_PORTAL",
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }
    elif rep == "KNOWN_EVENT_PLATFORM":
        ev_name = _EVENT_PLATFORM_LABELS.get(reg, reg)
        preview = {
            "summary": (
                f"Opens a {ev_name} event/hackathon registration page on {reg}"
                + (f" ({path})." if path and path != "/" else ".")
            ),
            "category": "EVENT_PLATFORM",
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }
    elif rep == "OFFICIAL_PLATFORM_LINK":
        plat_name = _MESSAGING_PLATFORM_LABELS.get(reg, reg)
        is_chat_invite = (
            "/channel" in path.lower()
            or "/invite" in path.lower()
            or reg in {"whatsapp.com", "wa.me", "t.me", "telegram.me", "discord.com", "discord.gg"}
        )
        if is_chat_invite:
            summary = f"Opens a {plat_name} channel/invite link — verify the sender before joining."
            category = "CHAT_INVITE"
        elif reg in {"forms.gle", "docs.google.com"}:
            summary = f"Opens a {plat_name} submission form on {host} — confirm who created the form."
            category = "UNVERIFIED_SITE"
        else:
            summary = f"Opens a {plat_name} page on {host} — verify the sender before acting."
            category = "UNVERIFIED_SITE"
        preview = {
            "summary": summary,
            "category": category,
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }
    elif rep == "NON_STANDARD_BRAND_DOMAIN":
        summary = (
            f"Opens a non-standard brand/internal portal on {host} ({path}) — "
            "verify this link directly on the company's official careers portal before entering details."
            if scheme == "https"
            else f"Opens an unencrypted HTTP link on brand/internal TLD {host} — verify via the company's official portal."
        )
        preview = {
            "summary": summary,
            "category": "UNVERIFIED_SITE",
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }
    elif u_class == "SUSPICIOUS" or scheme == "http":
        open_safety = "DO_NOT_OPEN" if risk_score >= 45.0 else "VERIFY_FIRST"
        preview = {
            "summary": (
                f"Opens an unencrypted HTTP or structurally risky destination on {host} (path: {path}) — "
                "avoid entering logins or payment details."
            ),
            "category": "SUSPICIOUS_LINK",
            "open_safety": open_safety,
            "source": source,
        }
    else:
        preview = {
            "summary": (
                f"Opens an unverified external page on {host} (path: {path}); "
                "domain ownership could not be verified automatically."
            ),
            "category": "UNVERIFIED_SITE",
            "open_safety": "VERIFY_FIRST",
            "source": source,
        }

    if resolved_title:
        preview["page_title"] = resolved_title
        if not threat_hit and u_class not in {"MALICIOUS", "SUSPICIOUS"} and preview.get("open_safety") != "DO_NOT_OPEN":
            redirect_suffix = (
                f" (redirected from {host} to {final_host})"
                if has_redirect and final_host and final_host != host
                else ""
            )
            preview["summary"] = (
                f"Opens live page \"{resolved_title}\" on {final_host or host}{redirect_suffix}."
            )
    elif fetch_ok and has_redirect and final_host and final_host != host and not threat_hit and u_class not in {"MALICIOUS", "SUSPICIOUS"} and preview.get("open_safety") != "DO_NOT_OPEN" and not lm.get("is_apk_download"):
        preview["summary"] = (
            f"Redirects from {host} to {final_host} (HTTP {lm.get('http_status')}); verify the final destination."
        )
    if (
        not threat_hit
        and u_class != "MALICIOUS"
        and lm.get("fetch_status") != "SSRF_BLOCKED"
        and not lm.get("is_apk_download")
        and (u_class == "SUSPICIOUS" or not (url_item.get("is_official") and scheme == "https"))
    ):
        ps = lm.get("page_signals") or {}
        l_flags = set(url_item.get("lexical_flags") or [])
        if (
            "PAGE_OTP_HARVEST" in l_flags
            or "PAGE_UPI_PIN_OR_PAYMENT" in l_flags
            or "PAGE_BRAND_MISMATCH" in l_flags
            or "CROSS_DOMAIN_FORM_ACTION" in l_flags
            or "HTML_APK_DOWNLOAD_LURE" in l_flags
            or "HTML_CLIENT_REDIRECT" in l_flags
            or "PAGE_PASSWORD_FORM" in l_flags
        ):
            preview["category"] = "SUSPICIOUS_LINK"
            if (
                "PAGE_OTP_HARVEST" in l_flags
                or "PAGE_UPI_PIN_OR_PAYMENT" in l_flags
                or "PAGE_BRAND_MISMATCH" in l_flags
                or "CROSS_DOMAIN_FORM_ACTION" in l_flags
                or "HTML_APK_DOWNLOAD_LURE" in l_flags
                or risk_score >= 45.0
            ):
                preview["open_safety"] = "DO_NOT_OPEN"
            if "HTML_APK_DOWNLOAD_LURE" in l_flags or ps.get("apk_links"):
                preview["summary"] = (
                    f"Page on {host} promotes or links to an unverified Android .apk download — "
                    "do not download or install."
                )
            elif "PAGE_BRAND_MISMATCH" in l_flags:
                brands = ", ".join(ps.get("claimed_brands") or ["a trusted brand"])
                preview["summary"] = (
                    f"Page on {host} claims to represent {brands} despite an unverified domain — "
                    "do not enter credentials or OTPs."
                )
            elif "CROSS_DOMAIN_FORM_ACTION" in l_flags:
                preview["summary"] = (
                    f"Page on {host} submits form data to an external domain — "
                    "do not enter passwords or sensitive details."
                )
            elif "PAGE_OTP_HARVEST" in l_flags or "PAGE_UPI_PIN_OR_PAYMENT" in l_flags:
                preview["summary"] = (
                    f"Page on {host} requests OTP, UPI PIN, or payment details on an unverified site — "
                    "do not open or submit."
                )
            elif "HTML_CLIENT_REDIRECT" in l_flags:
                preview["summary"] = (
                    f"Page on {host} triggers an automatic client-side redirect to another destination — "
                    "verify before opening."
                )
            elif "PAGE_PASSWORD_FORM" in l_flags:
                preview["summary"] = (
                    f"Page on {host} presents a password login form on an unverified domain — "
                    "do not enter credentials."
                )
    return preview


def build_url_matter_recommendations(
    *,
    verdict: str,
    url_analyses: List[Dict[str, Any]],
    has_active_cred_or_pin: bool = False,
    has_payment_or_coercion: bool = False,
    has_threat_combo: bool = False,
    trap_type: str = "",
) -> List[str]:
    """Builds 2-3 concise, context-aware recommendations without contradicting indicator audits."""
    previews = [u.get("destination_preview") or {} for u in url_analyses]
    categories = {str(p.get("category") or "") for p in previews}
    reputations = {str(u.get("reputation") or "") for u in url_analyses}
    open_safeties = {str(p.get("open_safety") or "") for p in previews}

    recs: List[str] = []

    has_urls = bool(url_analyses)

    if (
        verdict == "SCAM_TRAP"
        or has_active_cred_or_pin
        or (has_payment_or_coercion and has_threat_combo)
        or (verdict != "SAFE" and verdict != "VERIFY_FIRST" and "DO_NOT_OPEN" in open_safeties)
    ):
        if has_urls:
            recs = [
                "Do NOT open the link or share any OTP, UPI PIN, CVV, or banking password.",
                "Verify account alerts only inside the organization's official mobile app or bookmarked portal.",
                "Block the sender and report fraud on Chakshu (sancharsaathi.gov.in) or 1930 / cybercrime.gov.in.",
            ]
        else:
            recs = [
                "Verify the sender's identity inside the organization's official mobile app or helpline before responding.",
                "Do NOT reply or share any OTP, UPI PIN, CVV, or banking password over SMS, WhatsApp, or calls.",
                "Block the sender and report fraud on Chakshu (sancharsaathi.gov.in) or 1930 / cybercrime.gov.in.",
            ]
    elif "NON_STANDARD_BRAND_DOMAIN" in reputations:
        recs = [
            "Verify this link directly on the company's official careers portal before entering details.",
            "Never share OTPs, banking passwords, or pay fees on unverified external redirects.",
        ]
    elif "OFFICIAL_JOB_PORTAL" in categories:
        recs = [
            "Cross-check the job ID directly on the company's official careers page before applying.",
            "Never pay registration/training fees or share OTPs or bank PINs for a job or internship.",
            "Verify the recruiter's official corporate email domain before sharing personal ID documents.",
        ]
    elif "EVENT_PLATFORM" in categories:
        recs = [
            "Confirm the event listing on the organizer's official site or verified social channels before paying fees.",
            "Check refund policy and organizer contact details carefully inside the event page.",
        ]
    elif "CHAT_INVITE" in categories:
        recs = [
            "Verify who sent the invite before joining or sharing resumes, phone numbers, or personal details.",
            "Exit immediately if group admins ask for upfront deposits, friend referrals, or remote-access apps.",
        ]
    elif verdict == "SAFE":
        recs = [
            "Continue accessing official portals over HTTPS and verify exact domain spelling before signing in.",
            "Never share OTPs or UPI PINs if later requested unexpectedly.",
        ]
    elif verdict == "NEEDS_CONTEXT" and trap_type == "unverified_gift_or_bonus_link":
        recs = [
            "Verify the sender and festival gift, voucher, or payroll bonus link directly on the company's official HR portal or verified brand app before opening.",
            "Never enter Employee IDs, passwords, OTPs, or UPI PINs on unverified external pages.",
        ]
    elif verdict == "VERIFY_FIRST" and trap_type == "official_domain_apk_verify_first":
        recs = [
            "Domain identity is verified via the official HTTPS allowlist, but authorized APK distribution and package signing cannot be verified automatically.",
            "Install mobile apps via official app stores (e.g., Google Play) or verify the official SHA-256 checksum on the vendor's website before installing.",
        ]
    elif verdict == "VERIFY_FIRST" and url_analyses and all(
        u.get("url_classification") == "BENIGN" or u.get("reputation") == "VERIFIED_OFFICIAL"
        for u in url_analyses
    ):
        recs = [
            "Verify the request directly inside the organization's official mobile app or website before responding.",
            "Never share OTPs, UPI PINs, CVV, or banking passwords even when a message includes an official link.",
        ]
    elif not url_analyses:
        recs = [
            "Confirm the sender's identity independently via the organization's official mobile app or verified helpline before responding.",
            "Never share OTPs, UPI PINs, CVV, or banking passwords even when no web link appears in the message.",
        ]
    else:
        recs = [
            "Verify domain ownership and HTTPS details independently before entering personal information or paying.",
            "Do not reuse passwords or upload sensitive KYC documents on unverified external pages.",
        ]

    # Deduplicate preserving order cleanly
    deduped: List[str] = []
    seen = set()
    for item in recs:
        k = item.strip().lower()
        if k and k not in seen:
            seen.add(k)
            deduped.append(item.strip())
    return deduped[:3]

