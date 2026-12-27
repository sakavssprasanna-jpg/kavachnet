"""URL Lexical, Hostname Shannon Entropy & WHOIS Domain Age Engine."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from engines.url_reputation_engine import (
    ATS_HOSTED_PLATFORMS_REGISTRY,
    KNOWN_EVENT_PLATFORMS,
    OFFICIAL_PLATFORM_DOMAINS_REGISTRY,
    UrlReputationClient,
    build_destination_preview,
    inspect_live_url_metadata,
    normalize_url_for_reputation,
    safe_fetch_page_title,
    url_reputation_client,
)

SUSPICIOUS_TLDS = (".xyz", ".top", ".click", ".tk", ".gq", ".zip", ".club")
RESERVED_DOCUMENTATION_DOMAINS = frozenset(
    {"example.com", "example.org", "example.net", "localhost", "invalid", "test"}
)
AUTH_PATH_KEYWORDS = ("login", "signin", "sign-in", "verify", "account", "auth", "password", "reset")
_WHOIS_CACHE: Dict[str, Optional[int]] = {}
BRAND_TOKENS = (
    "sbi",
    "onlinesbi",
    "hdfc",
    "icici",
    "axis",
    "trai",
    "indiapost",
    "epfo",
    "uidai",
    "npci",
    "incometax",
    "google",
    "microsoft",
    "amazon",
    "paypal",
    "paytm",
    "phonepe",
    "gpay",
    "iitb",
    "iitm",
    "iitd",
    "nitw",
    "jntuh",
    "nptel",
    "aicte",
    "swayam",
)

# ATS / enterprise recruiting platforms (tenant subdomains should not be treated as raw brand impersonation)
ATS_HOSTED_PLATFORMS = ATS_HOSTED_PLATFORMS_REGISTRY

# Known closed ICANN Brand gTLDs / internal corporate brand TLDs (e.g., atoz.amazon)
NON_STANDARD_BRAND_TLDS = frozenset(
    {
        "amazon",
        "google",
        "microsoft",
        "sbi",
        "hdfc",
        "icici",
        "axis",
        "apple",
        "ibm",
        "aws",
        "cisco",
        "walmart",
        "oracle",
    }
)

# Known official messaging, social & collaboration platforms (verify sender/channel independently)
OFFICIAL_PLATFORM_DOMAINS = OFFICIAL_PLATFORM_DOMAINS_REGISTRY

# Exact registrable domains allowed as verified official Indian/platform domains
ALLOWLISTED_DOMAINS = frozenset(
    {
        "onlinesbi.com",
        "onlinesbi.sbi",
        "sbi.co.in",
        "hdfcbank.com",
        "icicibank.com",
        "axisbank.com",
        "npci.org.in",
        "cybercrime.gov.in",
        "sancharsaathi.gov.in",
        "uidai.gov.in",
        "indiapost.gov.in",
        "trai.gov.in",
        "incometax.gov.in",
        "epfindia.gov.in",
        "rbi.org.in",
        "github.com",
        "hackerrank.com",
        "leetcode.com",
        "codechef.com",
        "codeforces.com",
        "unstop.com",
        "kaggle.com",
        "coursera.org",
        "google.com",
        "amazon.jobs",
        "amazon.com",
        "amazon.in",
        "aws.amazon.com",
        "microsoft.com",
        "servicenow.com",
        "walmart.com",
        "ibm.com",
        "zscaler.com",
        "tcs.com",
        "infosys.com",
        "cisco.com",
        "accenture.com",
        "python.org",
        "fastapi.tiangolo.com",
        "wikipedia.org",
        "iitb.ac.in",
        "iitm.ac.in",
        "iitd.ac.in",
        "nitw.ac.in",
        "jntuh.ac.in",
        "osmania.ac.in",
        "nptel.ac.in",
        "swayam.gov.in",
        "aicte-india.org",
        "ugc.gov.in",
        "nta.ac.in",
        "kluniversity.in",
    }
)

URL_EXTRACT_REGEX = re.compile(
    r"(?:https?://[^\s<>'\"]+|(?:[a-zA-Z0-9-]+\.)+(?:com|in|org|net|jobs|top|xyz|click|tk|gq|zip|club|co|gov|sbi|gle|dev|io|example)(?:/[^\s<>'\"]*)?)",
    re.IGNORECASE,
)


def _split_domain_parts(hostname: str) -> Dict[str, str]:
    """Extracts subdomain, domain, suffix, and exact registrable domain."""
    try:
        import tldextract  # type: ignore

        extractor = tldextract.TLDExtract(suffix_list_urls=None)
        ext = extractor(hostname)
        registered = (
            getattr(ext, "top_domain_under_public_suffix", "")
            or (f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain)
        ).lower()
        return {
            "subdomain": ext.subdomain.lower(),
            "domain": ext.domain.lower(),
            "suffix": f".{ext.suffix.lower()}" if ext.suffix else "",
            "registered_domain": registered,
        }
    except Exception:
        parts = [p for p in hostname.lower().split(".") if p]
        if len(parts) >= 2:
            if (
                len(parts) >= 3
                and parts[-1] == "in"
                and parts[-2] in {"co", "gov", "org", "nic", "ac", "res"}
            ):
                suffix = f".{parts[-2]}.{parts[-1]}"
                domain = parts[-3]
                subdomain = ".".join(parts[:-3])
                registered = f"{domain}{suffix}"
            else:
                suffix = f".{parts[-1]}"
                domain = parts[-2]
                subdomain = ".".join(parts[:-2])
                registered = f"{domain}{suffix}"
        else:
            suffix = ""
            domain = hostname.lower()
            subdomain = ""
            registered = hostname.lower()
        return {
            "subdomain": subdomain,
            "domain": domain,
            "suffix": suffix,
            "registered_domain": registered,
        }


_SAME_OWNER_ECOSYSTEMS: List[frozenset] = [
    frozenset({"forms.gle", "docs.google.com", "google.com", "g.co"}),
    frozenset({"youtu.be", "youtube.com"}),
    frozenset({"amzn.in", "amzn.to", "amazon.in", "amazon.com"}),
    frozenset({"lnkd.in", "linkedin.com"}),
]


def _is_same_owner_redirect(
    orig_host: str, orig_reg: str, final_host: str, final_reg: str
) -> bool:
    orig_candidates = {orig_host.lower(), orig_reg.lower()} - {""}
    final_candidates = {final_host.lower(), final_reg.lower()} - {""}
    if orig_reg and final_reg and orig_reg.lower() == final_reg.lower():
        return True
    for eco in _SAME_OWNER_ECOSYSTEMS:
        if (orig_candidates & eco) and (final_candidates & eco):
            return True
    return False


class UrlEntropyEngine:
    """Inspects URLs for allowlisted official domains, DGA entropy, lexical flags, and WHOIS age."""

    def __init__(
        self,
        whois_timeout_sec: float = 1.0,
        enable_whois: bool = True,
        enable_reputation: bool = True,
        reputation_client: Optional[UrlReputationClient] = None,
    ) -> None:
        self.whois_timeout_sec = whois_timeout_sec
        self.enable_whois = enable_whois
        self.enable_reputation = enable_reputation
        self.reputation_client = reputation_client or url_reputation_client

    @staticmethod
    def shannon_entropy(value: str) -> float:
        clean = value.strip()
        if not clean:
            return 0.0
        counts = Counter(clean)
        length = len(clean)
        entropy = -sum((c / length) * math.log2(c / length) for c in counts.values())
        return round(entropy, 2)

    @staticmethod
    def extract_urls(text: str = "", explicit_url: str = "") -> List[str]:
        candidates: List[str] = []
        if explicit_url.strip():
            candidates.append(explicit_url.strip())
        if text.strip():
            candidates.extend(URL_EXTRACT_REGEX.findall(text))

        deduped: List[str] = []
        seen = set()
        for raw in candidates:
            cleaned = raw.rstrip(".,;:!?)")
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                deduped.append(cleaned)
        return deduped

    def _safe_whois_age_days(self, domain: str) -> Optional[int]:
        """Safely queries python-whois with cache & strict timeout; returns None if offline."""
        if (
            not self.enable_whois
            or not domain
            or domain in RESERVED_DOCUMENTATION_DOMAINS
            or os.getenv("KAVACHNET_DISABLE_WHOIS", "0") == "1"
        ):
            return None
        if domain in _WHOIS_CACHE:
            return _WHOIS_CACHE[domain]

        def _query() -> Optional[int]:
            try:
                import whois  # type: ignore

                record = whois.whois(domain)
                creation = record.creation_date
                if isinstance(creation, list):
                    creation = creation[0] if creation else None
                if not isinstance(creation, datetime):
                    return None
                if creation.tzinfo is None:
                    creation = creation.replace(tzinfo=timezone.utc)
                delta = datetime.now(timezone.utc) - creation
                return max(0, int(delta.days))
            except Exception:
                return None

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_query)
        try:
            age = future.result(timeout=self.whois_timeout_sec)
        except Exception:
            age = None
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        _WHOIS_CACHE[domain] = age
        return age

    @staticmethod
    def _is_ip_host(hostname: str) -> bool:
        host = hostname.strip("[]")
        try:
            ipaddress.ip_address(host)
            return True
        except ValueError:
            return False

    def _inspect_single_url(self, raw_url: str) -> Dict[str, Any]:
        has_explicit_https = raw_url.strip().lower().startswith("https://")
        has_explicit_http = raw_url.strip().lower().startswith("http://")
        normalized = raw_url if "://" in raw_url else f"https://{raw_url}"
        parsed = urlparse(normalized)
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc
        hostname = (parsed.hostname or "").lower()
        path = parsed.path or "/"
        path_tokens = [tok for tok in re.split(r"[/._-]+", path.lower()) if tok]
        auth_path_tokens = [tok for tok in path_tokens if tok in AUTH_PATH_KEYWORDS]

        entropy = self.shannon_entropy(hostname)
        parts = _split_domain_parts(hostname)
        registered = parts["registered_domain"]
        norm_meta = normalize_url_for_reputation(raw_url, registered_domain=registered)
        has_at_redirect = "@" in netloc or "@" in raw_url
        is_ip = bool(hostname) and self._is_ip_host(hostname)
        is_reserved = (
            registered in RESERVED_DOCUMENTATION_DOMAINS
            or hostname in RESERVED_DOCUMENTATION_DOMAINS
            or parts["suffix"] == ".example"
        )

        # Strict exact-registrable-domain allowlist check (rejects onlinesbi.com.xyz, sbi-kyc.top, @ spoofs)
        sub_lower = parts["subdomain"]
        has_punycode = "xn--" in hostname or any(ord(ch) > 127 for ch in hostname)
        has_suspicious_tld = any(hostname.endswith(tld) for tld in SUSPICIOUS_TLDS)
        has_sub_tld_spoof = bool(
            sub_lower
            and re.search(
                r"(?:^|\.)(?:com|org|net|in|co|gov|sbi)(?:\.|$)", sub_lower
            )
        )

        is_allowlisted = (
            not has_at_redirect
            and not is_ip
            and not has_punycode
            and registered in ALLOWLISTED_DOMAINS
            and (hostname == registered or hostname.endswith(f".{registered}"))
        )

        if is_allowlisted and (scheme == "https" or has_explicit_https):
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": True,
                "is_reserved": False,
                "url_classification": "BENIGN",
                "reputation": "VERIFIED_OFFICIAL",
                "threat_intel_status": "OFFICIAL_ALLOWLIST",
                "hostname_entropy": entropy,
                "domain_age_days": 3650,
                "lexical_flags": ["VERIFIED_OFFICIAL_DOMAIN"],
                "context_note": "Verified official HTTPS domain (allowlisted).",
                "risk_score": 4.0,
            }

        if is_allowlisted and scheme != "https":
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": True,
                "is_reserved": False,
                "url_classification": "SUSPICIOUS",
                "reputation": "VERIFIED_OFFICIAL_INSECURE_HTTP",
                "threat_intel_status": "OFFICIAL_ALLOWLIST",
                "hostname_entropy": entropy,
                "domain_age_days": 3650,
                "lexical_flags": ["VERIFIED_OFFICIAL_DOMAIN", "INSECURE_HTTP_SCHEME"],
                "context_note": "Official allowlisted domain accessed over unencrypted http://.",
                "risk_score": 28.0,
            }

        # Known ATS / enterprise recruiting hosts (<brand>.<ats-host> like paypal.eightfold.ai)
        is_ats_host = (
            not has_at_redirect
            and not is_ip
            and not has_punycode
            and not has_suspicious_tld
            and not has_sub_tld_spoof
            and registered in ATS_HOSTED_PLATFORMS
        )
        if is_ats_host:
            ats_flags = ["ATS_HOSTED_PORTAL", "VERIFICATION_NEEDED"]
            if sub_lower:
                ats_flags.append(f"ATS_TENANT ({sub_lower})")
            if has_explicit_http or scheme != "https":
                ats_flags.append("INSECURE_HTTP_SCHEME")
                return {
                    "url": raw_url,
                    "normalized_url": norm_meta["normalized_url"],
                    "query_audit": norm_meta["query_audit"],
                    "scheme": scheme,
                    "hostname": hostname,
                    "registered_domain": registered,
                    "path": path,
                    "auth_path_tokens": auth_path_tokens,
                    "is_official": False,
                    "is_reserved": False,
                    "url_classification": "SUSPICIOUS",
                    "reputation": "ATS_HOSTED_PORTAL",
                    "threat_intel_status": "ATS_HOSTED_PORTAL",
                    "hostname_entropy": entropy,
                    "domain_age_days": None,
                    "lexical_flags": ats_flags,
                    "context_note": (
                        f"ATS-hosted recruiting portal ({registered}) using non-HTTPS transport; "
                        "confirm employer ownership directly."
                    ),
                    "risk_score": 32.0,
                }
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": False,
                "is_reserved": False,
                "url_classification": "UNKNOWN",
                "reputation": "ATS_HOSTED_PORTAL",
                "threat_intel_status": "ATS_HOSTED_PORTAL",
                "hostname_entropy": entropy,
                "domain_age_days": None,
                "lexical_flags": ats_flags,
                "context_note": (
                    f"ATS-hosted recruiting portal ({registered})"
                    + (f" for tenant '{sub_lower}'" if sub_lower else "")
                    + "; verify official company careers link independently."
                ),
                "risk_score": 18.0,
            }

        # Known event / ticketing hosts (e.g. konfhub.com, townscript.com, lu.ma)
        is_event_platform = (
            not has_at_redirect
            and not is_ip
            and not has_punycode
            and not has_suspicious_tld
            and not has_sub_tld_spoof
            and registered in KNOWN_EVENT_PLATFORMS
        )
        if is_event_platform:
            ev_flags = ["KNOWN_EVENT_PLATFORM", "LISTING_VERIFICATION_NEEDED"]
            if has_explicit_http or scheme != "https":
                ev_flags.append("INSECURE_HTTP_SCHEME")
                return {
                    "url": raw_url,
                    "normalized_url": norm_meta["normalized_url"],
                    "query_audit": norm_meta["query_audit"],
                    "scheme": scheme,
                    "hostname": hostname,
                    "registered_domain": registered,
                    "path": path,
                    "auth_path_tokens": auth_path_tokens,
                    "is_official": False,
                    "is_reserved": False,
                    "url_classification": "SUSPICIOUS",
                    "reputation": "KNOWN_EVENT_PLATFORM",
                    "threat_intel_status": "KNOWN_EVENT_PLATFORM",
                    "hostname_entropy": entropy,
                    "domain_age_days": None,
                    "lexical_flags": ev_flags,
                    "context_note": (
                        f"Known event/ticketing platform ({registered}) accessed over non-HTTPS; "
                        "verify organizer legitimacy."
                    ),
                    "risk_score": 32.0,
                }
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": False,
                "is_reserved": False,
                "url_classification": "UNKNOWN",
                "reputation": "KNOWN_EVENT_PLATFORM",
                "threat_intel_status": "KNOWN_EVENT_PLATFORM",
                "hostname_entropy": entropy,
                "domain_age_days": None,
                "lexical_flags": ev_flags,
                "context_note": (
                    f"Known event/ticketing platform ({registered}); organizer & listing verification "
                    "recommended before paying registration fees."
                ),
                "risk_score": 16.0,
            }

        # Known official messaging/channel/collaboration platforms (e.g. whatsapp.com/channel/...)
        is_official_platform = (
            not has_at_redirect
            and not is_ip
            and not has_punycode
            and not has_suspicious_tld
            and not has_sub_tld_spoof
            and registered in OFFICIAL_PLATFORM_DOMAINS
        )
        if is_official_platform:
            is_channel_or_invite = (
                "/channel" in path.lower()
                or "/invite" in path.lower()
                or hostname.startswith(("chat.whatsapp.", "wa.me", "t.me", "discord.gg"))
            )
            channel_note = (
                "Channel/invite link inside job/internship text; verify sender"
                if is_channel_or_invite
                else f"Official platform link ({registered}); verify sender and destination independently."
            )
            plat_flags = ["OFFICIAL_PLATFORM_LINK", "VERIFICATION_NEEDED"]
            if has_explicit_http or scheme != "https":
                plat_flags.append("INSECURE_HTTP_SCHEME")
                return {
                    "url": raw_url,
                    "normalized_url": norm_meta["normalized_url"],
                    "query_audit": norm_meta["query_audit"],
                    "scheme": scheme,
                    "hostname": hostname,
                    "registered_domain": registered,
                    "path": path,
                    "auth_path_tokens": auth_path_tokens,
                    "is_official": False,
                    "is_reserved": False,
                    "url_classification": "SUSPICIOUS",
                    "reputation": "OFFICIAL_PLATFORM_LINK",
                    "threat_intel_status": "OFFICIAL_PLATFORM_CHANNEL",
                    "hostname_entropy": entropy,
                    "domain_age_days": None,
                    "lexical_flags": plat_flags,
                    "context_note": f"{channel_note} (non-HTTPS scheme).",
                    "risk_score": 32.0,
                }
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": False,
                "is_reserved": False,
                "url_classification": "UNKNOWN",
                "reputation": "OFFICIAL_PLATFORM_LINK",
                "threat_intel_status": "OFFICIAL_PLATFORM_CHANNEL",
                "hostname_entropy": entropy,
                "domain_age_days": None,
                "lexical_flags": plat_flags,
                "context_note": channel_note,
                "risk_score": 20.0,
            }

        # Non-standard brand/internal TLD (e.g., atoz.amazon, blog.google) without phishing structure
        suffix_token = parts["suffix"].lstrip(".").lower()
        non_suffix_labels = set(re.split(r"[.-]+", hostname[: -len(parts["suffix"])].strip("."))) if parts["suffix"] else set()
        other_brand_spoof = any(
            b in non_suffix_labels for b in BRAND_TOKENS if b != suffix_token
        )
        is_non_standard_brand_tld = (
            not has_at_redirect
            and not is_ip
            and not has_punycode
            and not has_suspicious_tld
            and not has_sub_tld_spoof
            and not other_brand_spoof
            and bool(suffix_token)
            and suffix_token in NON_STANDARD_BRAND_TLDS
            and not is_allowlisted
            and not is_reserved
        )
        if is_non_standard_brand_tld:
            brand_tld_flags = ["NON_STANDARD_BRAND_DOMAIN", "VERIFICATION_NEEDED"]
            if has_explicit_http or scheme != "https":
                brand_tld_flags.append("INSECURE_HTTP_SCHEME")
                return {
                    "url": raw_url,
                    "normalized_url": norm_meta["normalized_url"],
                    "query_audit": norm_meta["query_audit"],
                    "scheme": scheme,
                    "hostname": hostname,
                    "registered_domain": registered,
                    "path": path,
                    "auth_path_tokens": auth_path_tokens,
                    "is_official": False,
                    "is_reserved": False,
                    "url_classification": "SUSPICIOUS",
                    "reputation": "NON_STANDARD_BRAND_DOMAIN",
                    "threat_intel_status": "NON_STANDARD_BRAND_DOMAIN",
                    "hostname_entropy": entropy,
                    "domain_age_days": None,
                    "lexical_flags": brand_tld_flags,
                    "context_note": (
                        f"Non-standard brand/internal TLD ({registered}) over non-HTTPS; "
                        "verify directly on the company's official careers portal before entering details."
                    ),
                    "risk_score": 32.0,
                }
            return {
                "url": raw_url,
                "normalized_url": norm_meta["normalized_url"],
                "query_audit": norm_meta["query_audit"],
                "scheme": scheme,
                "hostname": hostname,
                "registered_domain": registered,
                "path": path,
                "auth_path_tokens": auth_path_tokens,
                "is_official": False,
                "is_reserved": False,
                "url_classification": "UNKNOWN",
                "reputation": "NON_STANDARD_BRAND_DOMAIN",
                "threat_intel_status": "NON_STANDARD_BRAND_DOMAIN",
                "hostname_entropy": entropy,
                "domain_age_days": None,
                "lexical_flags": brand_tld_flags,
                "context_note": (
                    f"Non-standard brand/internal top-level domain ({registered}); "
                    "verify this link directly on the company's official careers portal before entering details."
                ),
                "risk_score": 18.0,
            }

        flags: List[str] = []
        score = 0.0

        if is_reserved:
            flags.append("RESERVED_DOCUMENTATION_DOMAIN")

        # 1. @ redirect / credential-userinfo obfuscation
        if has_at_redirect:
            flags.append("AT_SYMBOL_REDIRECT")
            score += 34.0

        # 2. Raw IP address host
        if is_ip:
            flags.append("RAW_IP_URL")
            score += 38.0

        # 3. Suspicious TLD
        if has_suspicious_tld:
            flags.append(f"SUSPICIOUS_TLD ({parts['suffix']})")
            score += 28.0

        # 4. Lookalike brand token on non-allowlisted domain + subdomain domain spoof check
        host_labels = set(re.split(r"[.-]+", hostname))
        matched_brands = [
            b
            for b in BRAND_TOKENS
            if (b in host_labels if len(b) <= 5 else b in hostname)
        ]
        if matched_brands:
            flags.append(
                f"BRAND_IMPERSONATION ({', '.join(b.upper() for b in matched_brands)})"
            )
            score += 38.0

        if has_sub_tld_spoof:
            flags.append(f"SUBDOMAIN_DOMAIN_SPOOF ({sub_lower})")
            score += 28.0

        # 5. Excessive subdomains (skip for raw IPv4 hosts)
        sub_labels = [s for s in sub_lower.split(".") if s]
        if not is_ip and (len(sub_labels) >= 2 or hostname.count(".") >= 3):
            flags.append("EXCESSIVE_SUBDOMAINS")
            score += 14.0

        # 6. Hostname Shannon Entropy (DGA / randomized string detection)
        if entropy >= 4.15:
            flags.append(f"HIGH_HOSTNAME_ENTROPY ({entropy})")
            score += 22.0
        elif entropy >= 3.75:
            flags.append(f"MODERATE_HOSTNAME_ENTROPY ({entropy})")
            score += 6.0

        # 7. Transport security & auth path context (never classified malicious from keywords alone)
        if has_explicit_http and auth_path_tokens:
            flags.append(f"UNENCRYPTED_HTTP_AUTH_PATH ({'/'.join(auth_path_tokens)})")
            score += 24.0
        elif has_explicit_http:
            flags.append("INSECURE_HTTP_SCHEME")
            score += 10.0

        # 8. Safe WHOIS domain age lookup (skipped for raw IPs and reserved hosts)
        domain_age_days: Optional[int] = None
        if registered and not is_ip and not is_reserved:
            domain_age_days = self._safe_whois_age_days(registered)
            if domain_age_days is not None and domain_age_days < 30:
                flags.append(f"NEWLY_REGISTERED_DOMAIN ({domain_age_days}d)")
                score += 30.0

        capped_score = round(min(99.0, score), 1)
        has_high_risk_struct = any(
            f.startswith(("AT_SYMBOL_REDIRECT", "RAW_IP_URL", "BRAND_IMPERSONATION", "SUBDOMAIN_DOMAIN_SPOOF", "SUSPICIOUS_TLD", "NEWLY_REGISTERED_DOMAIN"))
            for f in flags
        )
        if capped_score >= 65.0 or (matched_brands and has_high_risk_struct):
            url_class = "MALICIOUS"
            reputation = "CONFIRMED_PHISHING_INDICATORS"
        elif has_high_risk_struct or (has_explicit_http and bool(auth_path_tokens)) or capped_score >= 24.0:
            url_class = "SUSPICIOUS"
            reputation = (
                "RESERVED_DOC_INSECURE_AUTH"
                if is_reserved
                else "UNVERIFIED_WITH_STRUCTURAL_RISKS"
            )
        else:
            is_likely_careers = (
                not is_reserved
                and scheme == "https"
                and (
                    bool(
                        re.search(
                            r"(?:^|\.)(?:careers?|jobs?|jobsearch|searchjobs|recruiting|talent|hiring)\.",
                            hostname,
                            re.IGNORECASE,
                        )
                    )
                    or bool(
                        re.search(
                            r"/(?:careers?|jobs?|searchjobs|jobsearch|openings?|talent)(?:/|$)",
                            path,
                            re.IGNORECASE,
                        )
                    )
                )
            )
            url_class = "UNKNOWN"
            if is_likely_careers:
                reputation = "LIKELY_CAREERS_PORTAL"
                if "LIKELY_CAREERS_PORTAL" not in flags:
                    flags.append("LIKELY_CAREERS_PORTAL")
                if "VERIFICATION_NEEDED" not in flags:
                    flags.append("VERIFICATION_NEEDED")
                capped_score = max(capped_score, 18.0)
            else:
                reputation = (
                    "RESERVED_DOCUMENTATION_DOMAIN"
                    if is_reserved
                    else "INSUFFICIENT_REPUTATION_DATA"
                    if domain_age_days is None
                    else "UNVERIFIED_EXTERNAL_DOMAIN"
                )
                if "INSUFFICIENT_REPUTATION_DATA" not in flags and reputation == "INSUFFICIENT_REPUTATION_DATA":
                    flags.append("INSUFFICIENT_REPUTATION_DATA")

        return {
            "url": raw_url,
            "normalized_url": norm_meta["normalized_url"],
            "query_audit": norm_meta["query_audit"],
            "scheme": scheme,
            "hostname": hostname,
            "registered_domain": registered,
            "path": path,
            "auth_path_tokens": auth_path_tokens,
            "is_official": False,
            "is_reserved": is_reserved,
            "url_classification": url_class,
            "reputation": reputation,
            "threat_intel_status": (
                "RESERVED_IANA_DOMAIN" if is_reserved else "NO_EXTERNAL_THREAT_INTEL_MATCH"
            ),
            "hostname_entropy": entropy,
            "domain_age_days": domain_age_days,
            "lexical_flags": flags,
            "context_note": (
                f"Likely corporate career portal ({hostname}); verify opening directly on the employer's main website."
                if reputation == "LIKELY_CAREERS_PORTAL"
                else ""
            ),
            "risk_score": capped_score,
        }

    def analyze(self, text: str = "", url: str = "") -> Dict[str, Any]:
        extracted = self.extract_urls(text=text, explicit_url=url)
        if not extracted:
            return {
                "urls_analyzed": [],
                "max_entropy": 0.0,
                "domain_age_days": None,
                "lexical_flags": [],
                "url_risk_score": 0.0,
                "reputation_sources": [],
            }

        analyses = [self._inspect_single_url(u) for u in extracted]

        all_reputation_sources: List[Dict[str, Any]] = []
        if self.enable_reputation and self.reputation_client is not None:
            rep_results = self.reputation_client.lookup_many(analyses)
            for item, rep_res in zip(analyses, rep_results):
                sources = list(rep_res.get("reputation_sources", []))
                item["normalized_url"] = rep_res.get("normalized_url", item.get("normalized_url"))
                item["query_audit"] = rep_res.get("query_audit", item.get("query_audit"))
                item["reputation_sources"] = sources
                item["reputation_cached"] = bool(rep_res.get("cached", False))
                item["threat_intel_hit"] = bool(rep_res.get("threat_intel_hit", False))
                item["public_listing_found"] = bool(rep_res.get("public_listing_found", False))
                all_reputation_sources.extend(sources)

                if rep_res.get("threat_intel_hit"):
                    matched_names = [
                        str(s.get("source"))
                        for s in sources
                        if s.get("tier") == 2 and s.get("status") == "MALICIOUS" and s.get("match") is True
                    ]
                    hit_note = "; ".join(
                        str(s.get("note") or "")
                        for s in sources
                        if s.get("tier") == 2 and s.get("status") == "MALICIOUS" and s.get("match") is True
                    )
                    item["url_classification"] = "MALICIOUS"
                    item["reputation"] = "THREAT_INTEL_MALICIOUS"
                    item["threat_intel_status"] = "CONFIRMED_THREAT_INTEL_MATCH"
                    item["risk_score"] = max(float(item.get("risk_score", 0.0)), 92.0)
                    item["context_note"] = hit_note or f"Confirmed malicious by external threat intel ({', '.join(matched_names)})."
                    for m_name in matched_names:
                        item["lexical_flags"].append(f"THREAT_INTEL_HIT ({m_name})")
                elif rep_res.get("threat_intel_suspicious") and item.get("url_classification") == "UNKNOWN":
                    item["url_classification"] = "SUSPICIOUS"
                    item["risk_score"] = max(float(item.get("risk_score", 0.0)), 42.0)
                    item["lexical_flags"].append("THREAT_INTEL_SUSPICIOUS")
                elif item.get("reputation") in {"KNOWN_EVENT_PLATFORM", "ATS_HOSTED_PORTAL", "OFFICIAL_PLATFORM_LINK"}:
                    if rep_res.get("public_listing_found"):
                        item["risk_score"] = min(float(item.get("risk_score", 16.0)), 12.0)
                        item["lexical_flags"].append("PUBLIC_LISTING_FOUND")
                        item["context_note"] = (
                            f"{item.get('context_note', '')} Checked public search returned matching domain listing(s)."
                        ).strip()
                    elif rep_res.get("threat_intel_clean"):
                        item["risk_score"] = min(float(item.get("risk_score", 16.0)), 14.0)
                        item["context_note"] = (
                            f"{item.get('context_note', '')} External threat-intel feeds returned clean."
                        ).strip()

        for item in analyses:
            if not item.get("is_reserved") and not item.get("threat_intel_hit"):
                live_meta = inspect_live_url_metadata(
                    item["url"], timeout_sec=1.8, max_bytes=51200, max_redirects=4
                )
            else:
                live_meta = {
                    "fetch_status": "SKIPPED",
                    "http_status": None,
                    "final_url": item["url"],
                    "redirect_hops": [],
                    "page_title": None,
                    "meta_description": None,
                    "source": "HOST_PATH_RULE",
                    "reason": "Reserved host or known threat-intel hit; live fetch skipped.",
                    "cross_domain_redirect": False,
                }

            if live_meta.get("redirect_hops") and live_meta.get("final_url"):
                final_url = str(live_meta["final_url"])
                final_parsed = urlparse(final_url if "://" in final_url else f"https://{final_url}")
                final_host = (final_parsed.hostname or "").lower()
                final_parts = _split_domain_parts(final_host)
                final_reg = final_parts["registered_domain"] or final_host
                orig_reg = str(item.get("registered_domain") or "").lower()
                orig_host = str(item.get("hostname") or "").lower()
                if final_reg and orig_reg and final_reg != orig_reg:
                    same_owner = _is_same_owner_redirect(
                        orig_host, orig_reg, final_host, final_reg
                    )
                    both_allowlisted = bool(
                        item.get("is_official") and final_reg in ALLOWLISTED_DOMAINS
                    )
                    if same_owner or both_allowlisted:
                        live_meta["cross_domain_redirect"] = False
                        live_meta["official_redirect"] = True
                        live_meta["original_domain"] = orig_reg
                        live_meta["final_domain"] = final_reg
                        if "OFFICIAL_SHORTENER_REDIRECT" not in item["lexical_flags"]:
                            item["lexical_flags"].append("OFFICIAL_SHORTENER_REDIRECT")
                        if not item.get("context_note"):
                            item["context_note"] = (
                                f"Verified same-owner redirect ({orig_host} -> {final_host})."
                            )
                    else:
                        live_meta["cross_domain_redirect"] = True
                        live_meta["original_domain"] = orig_reg
                        live_meta["final_domain"] = final_reg
                        redirect_flag = f"CROSS_DOMAIN_REDIRECT ({orig_reg} -> {final_reg})"
                        if redirect_flag not in item["lexical_flags"]:
                            item["lexical_flags"].append(redirect_flag)
                        final_check = self._inspect_single_url(final_url)
                        for fl in final_check.get("lexical_flags", []):
                            if (
                                fl.startswith(
                                    (
                                        "SUSPICIOUS_TLD",
                                        "BRAND_IMPERSONATION",
                                        "RAW_IP_URL",
                                        "AT_SYMBOL_REDIRECT",
                                        "UNENCRYPTED_HTTP_AUTH_PATH",
                                        "SUBDOMAIN_DOMAIN_SPOOF",
                                        "HIGH_HOSTNAME_ENTROPY",
                                    )
                                )
                                and fl not in item["lexical_flags"]
                            ):
                                item["lexical_flags"].append(fl)
                        if final_check.get("url_classification") == "MALICIOUS":
                            item["url_classification"] = "MALICIOUS"
                            item["reputation"] = "CROSS_DOMAIN_REDIRECT_MALICIOUS"
                            item["risk_score"] = max(
                                float(item.get("risk_score", 0.0)),
                                float(final_check.get("risk_score", 78.0)),
                                78.0,
                            )
                        elif item.get("url_classification") != "MALICIOUS":
                            item["url_classification"] = "SUSPICIOUS"
                            if item.get("reputation") in {
                                "INSUFFICIENT_REPUTATION_DATA",
                                "UNVERIFIED_EXTERNAL_DOMAIN",
                                "NON_STANDARD_BRAND_DOMAIN",
                                "ATS_HOSTED_PORTAL",
                                "OFFICIAL_PLATFORM_LINK",
                                "KNOWN_EVENT_PLATFORM",
                            }:
                                item["reputation"] = "CROSS_DOMAIN_REDIRECT"
                            item["risk_score"] = max(
                                float(item.get("risk_score", 0.0)),
                                float(final_check.get("risk_score", 0.0)),
                                42.0,
                            )

            item["live_metadata"] = live_meta
            item["destination_preview"] = build_destination_preview(
                item, page_title=live_meta.get("page_title"), live_metadata=live_meta
            )

        max_entropy = max(a["hostname_entropy"] for a in analyses)
        url_risk_score = max(a["risk_score"] for a in analyses)

        ages = [a["domain_age_days"] for a in analyses if a["domain_age_days"] is not None]
        min_age = min(ages) if ages else None

        seen_flags = set()
        combined_flags: List[str] = []
        for item in analyses:
            for fl in item["lexical_flags"]:
                if fl not in seen_flags:
                    seen_flags.add(fl)
                    combined_flags.append(fl)

        return {
            "urls_analyzed": analyses,
            "max_entropy": round(max_entropy, 2),
            "domain_age_days": min_age,
            "lexical_flags": combined_flags,
            "url_risk_score": round(url_risk_score, 1),
            "reputation_sources": all_reputation_sources,
        }
