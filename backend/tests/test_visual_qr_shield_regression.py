"""Comprehensive regression tests for KavachNet Feature #3 (Visual & QR Shield)."""

from __future__ import annotations

import concurrent.futures
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("KAVACHNET_DISABLE_WHOIS", "1")
os.environ.setdefault("KAVACHNET_DISABLE_WHISPER", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from engines.vision_qr_engine import VisualQrEngine


def _make_qr_array(text: str, box_size: int = 240, border: int = 30) -> np.ndarray:
    encoder = cv2.QRCodeEncoder_create()
    mat = encoder.encode(text)
    module_scale = max(6, box_size // max(1, mat.shape[0]))
    target_dim = mat.shape[0] * module_scale
    scaled = cv2.resize(mat, (target_dim, target_dim), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(
        scaled, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )


def _encode_png(gray_or_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", gray_or_bgr)
    if not ok:
        raise RuntimeError("Failed to encode test PNG.")
    return buf.tobytes()


def _make_qr_with_banner_png(qr_text: str, banner_lines: list[str]) -> bytes:
    qr = _make_qr_array(qr_text, box_size=240, border=28)
    qr_bgr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    h_q, w_q = qr_bgr.shape[:2]
    banner_w = max(w_q, 1180)
    banner_h = max(145, 48 * len(banner_lines) + 44)
    canvas = np.full((h_q + banner_h, banner_w, 3), 255, dtype=np.uint8)
    x_off = (banner_w - w_q) // 2
    canvas[10 : 10 + h_q, x_off : x_off + w_q] = qr_bgr

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = None
    for candidate in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 24)
            break
    if font is None:
        font = ImageFont.load_default()

    y = h_q + 28
    for line in banner_lines:
        draw.text((28, y), line, fill=(15, 15, 15), font=font)
        y += 42
    out = io.BytesIO()
    pil_img.save(out, format="PNG")
    return out.getvalue()


class VisualQrShieldRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VisualQrEngine(ocr_timeout_sec=12.0)

    def test_a_direct_google_https_qr_is_safe_and_deterministic(self) -> None:
        img = _encode_png(_make_qr_array("https://www.google.com"))
        res1 = self.engine.analyze(image_bytes=img, file_name="google.png")
        res2 = self.engine.analyze(image_bytes=img, file_name="google.png")

        self.assertEqual(res1["verdict"], "SAFE")
        self.assertEqual(res1["ml_verdict"], "SAFE")
        self.assertLess(res1["risk_score"], 20.0)
        self.assertGreaterEqual(res1["confidence"], 0.85)
        self.assertEqual(res1["ocr_status"], "SUCCESS")
        self.assertEqual(res1["ocr_evidence"]["safety_disclaimers"], [])

        qr_ev = res1["qr_evidence"]
        self.assertEqual(qr_ev["qr_detection_status"], "DETECTED")
        self.assertEqual(qr_ev["qr_count"], 1)
        item = qr_ev["items"][0]
        self.assertEqual(item["payload"], "https://www.google.com")
        self.assertEqual(item["payload_type"], "url")
        self.assertEqual(item["registered_domain"], "google.com")
        self.assertEqual(item["https_status"], "HTTPS")
        self.assertFalse(item["redirect_followed"])
        self.assertEqual(item["domain_reputation"], "VERIFIED_OFFICIAL")
        self.assertEqual(item["risk_indicators"], [])

        self.assertEqual(len(res1["url_evidence"]), 1)
        self.assertTrue(res1["url_evidence"][0]["ownership_reputation_verified"])
        self.assertEqual(len(res1["image_forensics"]["sha256_hash"]), 64)
        self.assertEqual(res1["verdict"], res2["verdict"])
        self.assertEqual(res1["risk_score"], res2["risk_score"])
        self.assertEqual(res1["reasons"], res2["reasons"])

    def test_b_unknown_domain_qr_never_treated_as_safe(self) -> None:
        img = _encode_png(_make_qr_array("https://unknown-portal-check.example/info"))
        res = self.engine.analyze(image_bytes=img, file_name="unknown.png")

        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotEqual(res["verdict"], "SAFE")
        self.assertEqual(res["url_evidence"][0]["url_classification"], "UNKNOWN")
        self.assertFalse(res["url_evidence"][0]["ownership_reputation_verified"])
        self.assertFalse(res["url_evidence"][0]["redirect_followed"])
        self.assertTrue(
            any(
                "unknown" in m.lower() or "unverified" in m.lower()
                for m in res["verdict_explanation"]["missing_information"]
            )
        )

    def test_c_brand_impersonation_url_qr_detected_with_rag_contradiction(self) -> None:
        img = _encode_png(_make_qr_array("https://google.com.fake-site.xyz/verify"))
        res = self.engine.analyze(image_bytes=img, file_name="spoof.png")

        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "SCAM_TRAP")
        self.assertGreaterEqual(res["risk_score"], 70.0)
        flags = " ".join(res["qr_evidence"]["items"][0]["risk_indicators"])
        self.assertIn("BRAND_IMPERSONATION", flags)
        self.assertIn("SUSPICIOUS_TLD", flags)
        self.assertTrue(res["url_evidence"][0]["brand_impersonation_indicators"])
        self.assertFalse(res["url_evidence"][0]["redirect_followed"])
        self.assertEqual(res["company_check"]["link_alignment"], "MISMATCH")
        self.assertEqual(res["company_check"]["claim_support_status"], "CONTRADICTS")
        self.assertEqual(res["company_check"]["source_freshness"], "2026-12-13")

    def test_d_plain_text_qr_returns_needs_context_with_transparent_audit(self) -> None:
        img = _encode_png(_make_qr_array("Event Pass: Hall B Seat 42"))
        res = self.engine.analyze(image_bytes=img, file_name="plain.png")

        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(res["qr_evidence"]["qr_detection_status"], "DETECTED")
        item = res["qr_evidence"]["items"][0]
        self.assertEqual(item["payload"], "Event Pass: Hall B Seat 42")
        self.assertEqual(item["payload_type"], "text")
        self.assertEqual(item["https_status"], "NOT_APPLICABLE")
        self.assertEqual(item["risk_indicators"], [])
        self.assertEqual(res["url_evidence"], [])
        self.assertTrue(res["verdict_explanation"]["missing_information"])

    def test_e_multiple_qr_codes_in_one_image_uses_strictest_risk(self) -> None:
        q1 = _make_qr_array("https://www.google.com", box_size=220, border=25)
        q2 = _make_qr_array("https://sbi-kyc-verify.xyz/login", box_size=220, border=25)
        q3 = _make_qr_array("https://unknown-vendor.example/menu", box_size=220, border=25)
        max_h = max(q1.shape[0], q2.shape[0], q3.shape[0])

        def _pad_h(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] >= max_h:
                return arr
            return cv2.copyMakeBorder(
                arr, 0, max_h - arr.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=255
            )

        q1p, q2p, q3p = _pad_h(q1), _pad_h(q2), _pad_h(q3)
        spacer = np.full((max_h, 45), 255, dtype=np.uint8)
        multi_scam = _encode_png(np.hstack([q1p, spacer, q2p]))
        res_scam = self.engine.analyze(image_bytes=multi_scam, file_name="multi_scam.png")

        self.assertEqual(res_scam["qr_evidence"]["qr_count"], 2)
        self.assertEqual(len(res_scam["url_evidence"]), 2)
        self.assertEqual(res_scam["verdict"], "CRITICAL SCAM")

        multi_unk = _encode_png(np.hstack([q1p, spacer, q3p]))
        res_unk = self.engine.analyze(image_bytes=multi_unk, file_name="multi_unk.png")
        self.assertEqual(res_unk["qr_evidence"]["qr_count"], 2)
        self.assertEqual(res_unk["verdict"], "NEEDS_CONTEXT")

    def test_f_qr_image_with_safety_disclaimer_not_flagged_as_scam(self) -> None:
        safe_banner_img = _make_qr_with_banner_png(
            "https://www.google.com",
            ["Security Reminder: Never share your OTP or UPI PIN with anyone."],
        )
        res_safe = self.engine.analyze(image_bytes=safe_banner_img, file_name="disclaimer_safe.png")
        self.assertEqual(res_safe["ocr_status"], "SUCCESS")
        self.assertEqual(res_safe["verdict"], "SAFE")
        self.assertLess(res_safe["risk_score"], 20.0)
        self.assertTrue(res_safe["ocr_evidence"]["safety_disclaimers"])
        self.assertEqual(res_safe["ocr_evidence"]["suspicious_phrases"], [])

        unk_banner_img = _make_qr_with_banner_png(
            "https://unknown-portal-check.example/info",
            ["Do not disclose your OTP or banking password to callers."],
        )
        res_unk = self.engine.analyze(image_bytes=unk_banner_img, file_name="disclaimer_unk.png")
        self.assertEqual(res_unk["verdict"], "NEEDS_CONTEXT")
        self.assertTrue(res_unk["ocr_evidence"]["safety_disclaimers"])
        self.assertEqual(res_unk["ocr_evidence"]["suspicious_phrases"], [])

    def test_g_ocr_timeout_with_valid_qr_reports_incomplete_ocr_honestly(self) -> None:
        google_img = _encode_png(_make_qr_array("https://www.google.com"))
        scam_img = _encode_png(_make_qr_array("https://google.com.fake-site.xyz/verify"))

        class _TimeoutFuture:
            def result(self, timeout=None):  # noqa: ANN001, ARG002
                raise concurrent.futures.TimeoutError()

        with patch.object(self.engine._executor, "submit", return_value=_TimeoutFuture()):
            res_g = self.engine.analyze(image_bytes=google_img, file_name="timeout_google.png")
            res_s = self.engine.analyze(image_bytes=scam_img, file_name="timeout_scam.png")

        self.assertEqual(res_g["ocr_status"], "TIMEOUT")
        self.assertEqual(res_g["extracted_text"], "")
        self.assertFalse(res_g["ocr_evidence"]["text_analysis_complete"])
        self.assertEqual(res_g["qr_evidence"]["qr_detection_status"], "DETECTED")
        self.assertEqual(res_g["verdict"], "NEEDS_CONTEXT")
        self.assertTrue(
            any("timed out" in m.lower() for m in res_g["verdict_explanation"]["missing_information"])
        )

        self.assertEqual(res_s["ocr_status"], "TIMEOUT")
        self.assertEqual(res_s["verdict"], "CRITICAL SCAM")
        self.assertTrue(
            any("timed out" in m.lower() for m in res_s["verdict_explanation"]["missing_information"])
        )

    def test_h_undecodable_qr_invalid_image_and_unestablished_rag_claim(self) -> None:
        damaged = _make_qr_array("https://www.google.com", box_size=240, border=30)
        damaged[80:200, 80:200] = 128
        res_undecodable = self.engine.analyze(
            image_bytes=_encode_png(damaged), file_name="damaged.png"
        )
        self.assertEqual(res_undecodable["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(res_undecodable["qr_evidence"]["qr_detection_status"], "UNKNOWN")
        self.assertGreaterEqual(res_undecodable["qr_evidence"]["undecodable_count"], 1)

        res_corrupt = self.engine.analyze(
            image_bytes=b"not-a-valid-png", file_name="corrupt.png"
        )
        self.assertEqual(res_corrupt["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(res_corrupt["ocr_status"], "FAILED")
        self.assertEqual(
            res_corrupt["image_forensics"]["image_integrity_status"],
            "CORRUPT_OR_UNSUPPORTED",
        )

        unverified_poster = _make_qr_with_banner_png(
            "Hall 4 Desk 9",
            ["Apex Horizon Institute Official Scholarship Drive 2026"],
        )
        res_unverified = self.engine.analyze(
            image_bytes=unverified_poster, file_name="unverified_claim.png"
        )
        self.assertEqual(res_unverified["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(
            res_unverified["company_check"]["claim_support_status"],
            "DOES_NOT_ESTABLISH",
        )

    def test_i_safe_signature_match_with_verified_official_source(self) -> None:
        img = _make_qr_with_banner_png(
            "https://careers.microsoft.com/us/en",
            ["Microsoft University Recruiting Official Application Portal"],
        )
        fake_user_match = {
            "matched": True,
            "label": 0,
            "similarity": 1.0,
            "trap_type": "safe_official_resource",
            "text": "Microsoft careers portal",
        }
        with patch(
            "engines.vision_qr_engine.find_user_trained_match",
            return_value=fake_user_match,
        ):
            res = self.engine.analyze(image_bytes=img, file_name="msft_verified.png")

        self.assertEqual(res["verdict"], "SAFE")
        self.assertGreaterEqual(res["confidence"], 0.85)
        self.assertEqual(res["ml_classification"]["ml_verdict"], "SAFE")
        self.assertEqual(res["ml_classification"]["training_sample_similarity"], 1.0)
        self.assertFalse(res["ml_classification"]["similarity_is_proof"])
        self.assertTrue(res["verification_result"]["official_source_verified"])
        self.assertEqual(res["verification_result"]["claim_support_status"], "SUPPORTS")

    def test_j_safe_signature_match_without_official_verification_returns_needs_context(
        self,
    ) -> None:
        img = _make_qr_with_banner_png(
            "Event Pass Desk 7",
            ["Apex Vertex Labs Campus Internship Drive 2026"],
        )
        fake_user_match = {
            "matched": True,
            "label": 0,
            "similarity": 1.0,
            "trap_type": "safe_official_resource",
            "text": "Apex Vertex Labs Campus Internship Drive 2026",
        }
        with patch(
            "engines.vision_qr_engine.find_user_trained_match",
            return_value=fake_user_match,
        ):
            res = self.engine.analyze(image_bytes=img, file_name="safe_unverified.png")

        # SAFE training similarity (100%) must NEVER override DOES_NOT_ESTABLISH / UNVERIFIED_NO_OFFICIAL_LINK
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotEqual(res["verdict"], "SAFE")
        self.assertLess(res["risk_score"], 35.0)
        self.assertEqual(res["ml_classification"]["ml_verdict"], "SAFE")
        self.assertEqual(res["ml_classification"]["training_sample_similarity"], 1.0)
        self.assertFalse(res["ml_classification"]["similarity_is_proof"])
        self.assertLessEqual(res["confidence"], 0.55)
        self.assertFalse(res["verification_result"]["official_source_verified"])
        self.assertEqual(
            res["company_check"]["claim_support_status"], "DOES_NOT_ESTABLISH"
        )
        self.assertEqual(
            res["company_check"]["link_alignment"], "UNVERIFIED_NO_OFFICIAL_LINK"
        )
        self.assertIsNotNone(res["verification_result"]["limitation"])
        self.assertTrue(res["verdict_explanation"]["missing_information"])

    def test_k_suspicious_signature_match_with_benign_content_not_marked_malicious(
        self,
    ) -> None:
        img = _make_qr_with_banner_png(
            "Welcome to Annual Tech Symposium",
            ["Student Volunteer Schedule for Friday Auditorium Session"],
        )
        mock_ml = {
            "verdict": "SUSPICIOUS",
            "scam_probability": 0.52,
            "detected_trap_type": "fake_job_internship_trap",
            "top_learned_signals": ["session"],
            "metrics": None,
        }
        with patch(
            "engines.vision_qr_engine.predict_url_matter",
            return_value=mock_ml,
        ):
            res = self.engine.analyze(image_bytes=img, file_name="suspicious_benign.png")

        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertLess(res["risk_score"], 35.0)
        self.assertEqual(res["ml_classification"]["ml_verdict"], "SUSPICIOUS")
        self.assertFalse(res["verification_result"]["official_source_verified"])

    def test_l_unknown_company_with_benign_content_returns_needs_context(self) -> None:
        img = _make_qr_with_banner_png(
            "Booth 14 Career Fair",
            ["NovaSpark Systems Graduate Trainee Walk-in Notice"],
        )
        res = self.engine.analyze(image_bytes=img, file_name="unknown_company.png")

        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertLess(res["risk_score"], 35.0)
        self.assertEqual(
            res["company_check"]["claim_support_status"], "DOES_NOT_ESTABLISH"
        )
        self.assertIsNotNone(res["verification_result"]["limitation"])

    def test_n_official_college_urls_verified_safe(self) -> None:
        iitb_img = _make_qr_with_banner_png(
            "https://www.iitb.ac.in/en/events/techfest",
            ["IIT Bombay TechFest Workshop Registration Notice"],
        )
        res_iitb = self.engine.analyze(image_bytes=iitb_img, file_name="iitb_official.png")
        self.assertEqual(res_iitb["verdict"], "SAFE")
        self.assertLess(res_iitb["risk_score"], 15.0)
        self.assertEqual(
            res_iitb["url_evidence"][0]["domain_category"], "OFFICIAL_COLLEGE_DOMAIN"
        )
        self.assertTrue(res_iitb["url_evidence"][0]["ownership_reputation_verified"])
        self.assertEqual(res_iitb["company_check"]["claim_support_status"], "SUPPORTS")
        self.assertIn("IIT Bombay", res_iitb["institutional_verification"]["verified_institutions"])
        self.assertIn("event", res_iitb["institutional_verification"]["context_types"])

        nitw_qr = _encode_png(_make_qr_array("https://www.nitw.ac.in/exams"))
        res_nitw = self.engine.analyze(image_bytes=nitw_qr, file_name="nitw_official.png")
        self.assertEqual(res_nitw["verdict"], "SAFE")
        self.assertEqual(
            res_nitw["url_evidence"][0]["domain_category"], "OFFICIAL_COLLEGE_DOMAIN"
        )
        self.assertIn("NIT Warangal", res_nitw["institutional_verification"]["verified_institutions"])

    def test_o_legitimate_third_party_college_registrations_not_marked_fraud(self) -> None:
        unstop_img = _make_qr_with_banner_png(
            "https://unstop.com/hackathons/iitb-techfest",
            ["IIT Bombay TechFest Hackathon Registration"],
        )
        res_unstop = self.engine.analyze(image_bytes=unstop_img, file_name="unstop_event.png")
        self.assertEqual(res_unstop["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res_unstop["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertLess(res_unstop["risk_score"], 30.0)
        self.assertEqual(
            res_unstop["url_evidence"][0]["domain_category"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )
        self.assertEqual(
            res_unstop["company_check"]["link_alignment"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )
        self.assertEqual(
            res_unstop["company_check"]["claim_support_status"], "DOES_NOT_ESTABLISH"
        )
        self.assertEqual(
            res_unstop["institutional_verification"]["ownership_status"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )

        forms_img = _make_qr_with_banner_png(
            "https://forms.gle/campusWorkshop2026",
            ["NIT Warangal Annual Robotics Workshop Event"],
        )
        res_forms = self.engine.analyze(image_bytes=forms_img, file_name="college_forms.png")
        self.assertEqual(res_forms["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res_forms["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertEqual(
            res_forms["url_evidence"][0]["domain_category"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )

    def test_p_unknown_college_links_return_needs_context_never_safe(self) -> None:
        unk_college_img = _make_qr_with_banner_png(
            "https://deccan-horizon-exam.example/schedule",
            ["Deccan Horizon College Examination Hall Ticket Portal"],
        )
        res = self.engine.analyze(image_bytes=unk_college_img, file_name="unknown_college.png")
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotEqual(res["verdict"], "SAFE")
        self.assertNotIn(res["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertIn("examination", res["institutional_verification"]["context_types"])
        self.assertTrue(res["institutional_verification"]["extracted_institutions"])
        self.assertEqual(res["institutional_verification"]["verified_institutions"], [])
        self.assertEqual(
            res["company_check"]["claim_support_status"], "DOES_NOT_ESTABLISH"
        )

        # Unlisted .ac.in domain must NOT fabricate KB verification
        unlisted_ac = _make_qr_with_banner_png(
            "https://greenfield-inst.ac.in/scholarship",
            ["Greenfield Institute Merit Scholarship Notice"],
        )
        res_ac = self.engine.analyze(image_bytes=unlisted_ac, file_name="unlisted_ac.png")
        self.assertEqual(res_ac["verdict"], "NEEDS_CONTEXT")
        self.assertIn("scholarship", res_ac["institutional_verification"]["context_types"])
        self.assertEqual(res_ac["institutional_verification"]["verified_institutions"], [])

    def test_q_college_impersonation_urls_detected_as_scam(self) -> None:
        spoof1 = _make_qr_with_banner_png(
            "https://iitb.ac.in.verify-fee.xyz/pay",
            ["IIT Bombay Merit Scholarship Portal"],
        )
        res1 = self.engine.analyze(image_bytes=spoof1, file_name="iitb_spoof.png")
        self.assertEqual(res1["verdict"], "CRITICAL SCAM")
        self.assertEqual(res1["company_check"]["claim_support_status"], "CONTRADICTS")
        self.assertEqual(res1["company_check"]["link_alignment"], "MISMATCH")

        spoof2 = _encode_png(_make_qr_array("https://nitw-scholarship-claim.xyz/verify"))
        res2 = self.engine.analyze(image_bytes=spoof2, file_name="nitw_spoof.png")
        self.assertEqual(res2["verdict"], "CRITICAL SCAM")
        self.assertEqual(res2["company_check"]["link_alignment"], "MISMATCH")
        self.assertTrue(res2["url_evidence"][0]["brand_impersonation_indicators"])

    def test_r_active_learning_scam_safe_restart_and_qr_inference(self) -> None:
        import contextlib
        import shutil
        import tempfile
        from unittest import mock
        import engines.url_matter_classifier as umc_mod
        from engines.url_matter_classifier import (
            UrlMatterClassifier,
            train_on_url_matter_feedback,
            url_matter_classifier,
        )

        @contextlib.contextmanager
        def _isolated_umc():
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
                    return orig_load_rows(tmp_data if path == orig_data else path)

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
                        yield tmp_model
                finally:
                    url_matter_classifier.model_path = orig_inst_model
                    url_matter_classifier.reload()

        test_scam_url = "https://probe-scam-qr-demo.example/claim-now"
        test_safe_url = "https://probe-safe-qr-demo.example/poster"
        with _isolated_umc() as tmp_model:
            # 1) Train QR URL as SCAM -> verify training_status, version bump, and next QR prediction
            scam_res = train_on_url_matter_feedback(text=test_scam_url, label=1)
            self.assertEqual(scam_res["status"], "retrained")
            ts_scam = scam_res["training_status"]
            self.assertTrue(ts_scam["feedback_received"])
            self.assertTrue(ts_scam["feedback_saved"])
            self.assertTrue(ts_scam["model_retrained"])
            self.assertTrue(ts_scam["model_version_updated"])
            self.assertTrue(ts_scam["updated_model_loaded"])
            self.assertEqual(ts_scam["total_samples"], ts_scam["unique_samples"])
            self.assertEqual(ts_scam["duplicate_count"], 0)

            scam_qr_banner = _make_qr_with_banner_png(
                test_scam_url,
                ["Campus Tech Summit Registration"],
            )
            after_scam = self.engine.analyze(image_bytes=scam_qr_banner, file_name="trained_scam.png")
            self.assertEqual(after_scam["verdict"], "CRITICAL SCAM")
            self.assertEqual(after_scam["ml_classification"]["ml_verdict"], "SCAM_TRAP")
            self.assertEqual(after_scam["ml_classification"]["training_sample_label"], "SCAM")
            self.assertEqual(
                after_scam["ml_classification"]["model_version"], ts_scam["model_version"]
            )
            self.assertTrue(after_scam["ml_classification"]["updated_model_used"])

            # 2) Train unverified QR URL as SAFE -> updated model predicts SAFE, while NEEDS_CONTEXT stays honest
            safe_res = train_on_url_matter_feedback(text=test_safe_url, label=0)
            ts_safe = safe_res["training_status"]
            self.assertTrue(ts_safe["model_version_updated"])
            self.assertNotEqual(ts_safe["model_version"], ts_scam["model_version"])

            safe_qr = _encode_png(_make_qr_array(test_safe_url))
            after_safe = self.engine.analyze(image_bytes=safe_qr, file_name="trained_safe.png")
            self.assertEqual(after_safe["ml_classification"]["ml_verdict"], "SAFE")
            self.assertEqual(after_safe["ml_classification"]["training_sample_label"], "SAFE")
            self.assertEqual(
                after_safe["ml_classification"]["model_version"], ts_safe["model_version"]
            )
            self.assertTrue(after_safe["ml_classification"]["updated_model_used"])
            # Unverified external domain still stays NEEDS_CONTEXT rather than forcing SAFE
            self.assertEqual(after_safe["verdict"], "NEEDS_CONTEXT")

            # 3) Simulate backend restart: fresh classifier loads persisted .joblib + dataset from temp disk
            restarted_clf = UrlMatterClassifier(model_path=tmp_model)
            self.assertEqual(
                restarted_clf.get_stats()["model_version"], ts_safe["model_version"]
            )
            restarted_pred = restarted_clf.predict(text=test_scam_url)
            self.assertEqual(restarted_pred["verdict"], "SCAM_TRAP")
            self.assertEqual(restarted_pred["model_version"], ts_safe["model_version"])

    def test_s_two_qrs_google_and_forms_gle_no_mismatch_no_inferred_hiring(self) -> None:
        # Mixed-scale 2-QR poster: Google root + forms.gle link (exact user-reported scenario)
        q1 = _make_qr_array("https://www.google.com/", box_size=180, border=24)
        q2 = _make_qr_array("https://forms.gle/P5LgtPZEpkM5ZK377", box_size=260, border=28)
        max_h = max(q1.shape[0], q2.shape[0])

        def _pad_v(arr: np.ndarray, h_target: int) -> np.ndarray:
            if arr.shape[0] >= h_target:
                return arr
            return cv2.copyMakeBorder(
                arr, 0, h_target - arr.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=255
            )

        spacer = np.full((max_h, 60), 255, dtype=np.uint8)
        poster_2qr = _encode_png(np.hstack([_pad_v(q1, max_h), spacer, _pad_v(q2, max_h)]))
        res = self.engine.analyze(image_bytes=poster_2qr, file_name="google_plus_forms.png")

        self.assertEqual(res["qr_evidence"]["decoded_count"], 2)
        self.assertEqual(res["qr_evidence"]["total_detected_count"], 2)
        self.assertEqual(len(res["url_evidence"]), 2)

        by_host = {ue["hostname"]: ue for ue in res["url_evidence"]}
        self.assertEqual(by_host["www.google.com"]["domain_category"], "VERIFIED_OFFICIAL_DOMAIN")
        self.assertTrue(by_host["www.google.com"]["ownership_reputation_verified"])
        self.assertEqual(
            by_host["forms.gle"]["domain_category"], "THIRD_PARTY_REGISTRATION_PLATFORM"
        )
        self.assertEqual(
            by_host["forms.gle"]["platform_owner"], "Google Forms (Google LLC)"
        )
        self.assertFalse(by_host["forms.gle"]["ownership_reputation_verified"])

        # Neither Google brand mismatch nor inferred Google hiring claim may appear
        self.assertNotEqual(res["company_check"]["link_alignment"], "MISMATCH")
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        joined = " ".join(res["reasons"] + res["company_check"].get("retrieved_notes", [])).lower()
        self.assertNotIn("brand/domain mismatch", joined)
        self.assertNotIn("brand/institution mismatch", joined)
        self.assertNotIn("careers.google.com", joined)

        # College event context with Google Forms must also stay NEEDS_CONTEXT (never scam/mismatch)
        res_college = self.engine.analyze(
            image_bytes=poster_2qr,
            file_name="college_forms.png",
            context_text="IIT Bombay Symposium Event Registration via Google Forms",
        )
        self.assertEqual(res_college["qr_evidence"]["decoded_count"], 2)
        self.assertEqual(res_college["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res_college["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertNotEqual(res_college["company_check"]["link_alignment"], "MISMATCH")

    def test_t_three_and_four_qr_codes_detected_and_decoded_independently(self) -> None:
        q1 = _make_qr_array("https://www.google.com/", box_size=180, border=24)
        q2 = _make_qr_array("https://www.iitb.ac.in/", box_size=220, border=24)
        q3 = _make_qr_array("https://forms.gle/P5LgtPZEpkM5ZK377", box_size=260, border=26)
        max_h = max(q1.shape[0], q2.shape[0], q3.shape[0])

        def _pad_v(arr: np.ndarray, h_target: int) -> np.ndarray:
            if arr.shape[0] >= h_target:
                return arr
            return cv2.copyMakeBorder(
                arr, 0, h_target - arr.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=255
            )

        gap = np.full((max_h, 45), 255, dtype=np.uint8)
        three_qr_img = _encode_png(
            np.hstack([_pad_v(q1, max_h), gap, _pad_v(q2, max_h), gap, _pad_v(q3, max_h)])
        )
        res3 = self.engine.analyze(image_bytes=three_qr_img, file_name="three_qrs.png")
        self.assertEqual(res3["qr_evidence"]["decoded_count"], 3)
        self.assertEqual(res3["qr_evidence"]["total_detected_count"], 3)
        self.assertEqual(len(res3["qr_codes"]), 3)
        self.assertEqual(len(res3["url_evidence"]), 3)

        # 2x2 grid of 4 distinct QRs (URL, official college URL, plain text, UPI URI)
        q4 = _make_qr_array("Booth 42 Pass", box_size=220, border=24)
        max_w = max(q1.shape[1], q2.shape[1], q3.shape[1], q4.shape[1])
        max_h2 = max(q1.shape[0], q2.shape[0], q3.shape[0], q4.shape[0])

        def _pad_box(arr: np.ndarray) -> np.ndarray:
            return cv2.copyMakeBorder(
                arr,
                0,
                max_h2 - arr.shape[0],
                0,
                max_w - arr.shape[1],
                cv2.BORDER_CONSTANT,
                value=255,
            )

        row_top = np.hstack([_pad_box(q1), np.full((max_h2, 40), 255, dtype=np.uint8), _pad_box(q2)])
        row_bot = np.hstack([_pad_box(q3), np.full((max_h2, 40), 255, dtype=np.uint8), _pad_box(q4)])
        v_gap = np.full((40, row_top.shape[1]), 255, dtype=np.uint8)
        four_qr_img = _encode_png(np.vstack([row_top, v_gap, row_bot]))
        res4 = self.engine.analyze(image_bytes=four_qr_img, file_name="four_qrs.png")
        self.assertEqual(res4["qr_evidence"]["decoded_count"], 4)
        self.assertEqual(res4["qr_evidence"]["total_detected_count"], 4)
        self.assertEqual(len(res4["qr_codes"]), 4)

    def test_m_fastapi_visual_qr_route_registered_and_payload_contract(self) -> None:
        # Verify the /api/scan/visual-qr route handler in main.py delegates cleanly without breaking schema
        import ast

        main_src = (BACKEND_DIR / "main.py").read_text(encoding="utf-8")
        tree = ast.parse(main_src)
        found_route = False
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "scan_visual_qr":
                found_route = True
                break
        self.assertTrue(found_route, "/api/scan/visual-qr handler missing from main.py")

        img = _encode_png(_make_qr_array("https://www.google.com"))
        body = self.engine.analyze(image_bytes=img, file_name="google.png")
        self.assertEqual(body["verdict"], "SAFE")
        self.assertIn("qr_evidence", body)
        self.assertIn("url_evidence", body)
        self.assertIn("ocr_evidence", body)
        self.assertIn("image_forensics", body)
        self.assertIn("verdict_explanation", body)
        self.assertIn("ml_classification", body)
        self.assertIn("verification_result", body)
        self.assertIn("evidence_items", body)

    def test_u_visual_retrain_accepts_aligned_fields_and_sha256_fallback(self) -> None:
        import contextlib
        import shutil
        import tempfile
        from unittest import mock
        from fastapi.testclient import TestClient  # type: ignore

        import engines.url_matter_classifier as umc_mod
        from engines.url_matter_classifier import url_matter_classifier
        from main import app

        @contextlib.contextmanager
        def _isolated_umc():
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
                    return orig_load_rows(tmp_data if path == orig_data else path)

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
                        yield
                finally:
                    url_matter_classifier.model_path = orig_inst_model
                    url_matter_classifier.reload()

        client = TestClient(app)
        with _isolated_umc():
            before_stats = client.get("/api/ml/url-matter-stats").json()
            before_total = int(before_stats["total_samples"])

            # 1) No `text` and no OCR/QR — sha256 fallback must NOT return 422 and must increment count
            r1 = client.post(
                "/api/ml/train-url-matter",
                json={
                    "label": 1,
                    "modality": "visual_qr_shield",
                    "source": "user_feedback",
                    "ocr_text": "",
                    "qr_payload": "",
                    "sha256": "deadbeef00112233445566778899aabbccddeeff",
                    "file_name": "blank_qr.png",
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            body1 = r1.json()
            self.assertTrue(body1["sample_added"])
            self.assertEqual(body1["metrics"]["total_samples"], before_total + 1)

            after_stats = client.get("/api/ml/url-matter-stats").json()
            self.assertEqual(after_stats["total_samples"], before_total + 1)

            # 2) Aligned ocr_text + qr_payload/url without `text` field must also persist without 422
            r2 = client.post(
                "/api/ml/train-url-matter",
                json={
                    "label": 0,
                    "modality": "visual_qr_shield",
                    "source": "user_feedback",
                    "ocr_text": "Official workshop pass verification",
                    "qr_payload": "https://visual-qr-feedback-unit.example/pass",
                    "url": "https://visual-qr-feedback-unit.example/pass",
                    "sha256": "feedface99887766554433221100aabbccddeeff",
                },
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            body2 = r2.json()
            self.assertEqual(body2["metrics"]["total_samples"], before_total + 2)

    def test_visual_qr_oversized_image_caps_working_resolution_and_decodes_qr(self) -> None:
        qr = _make_qr_array("https://www.google.com", box_size=420, border=40)
        qr_bgr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
        canvas = np.full((2800, 3600, 3), 248, dtype=np.uint8)
        qh, qw = qr_bgr.shape[:2]
        canvas[200 : 200 + qh, 300 : 300 + qw] = qr_bgr
        raw = _encode_png(canvas)

        capped, orig_dims = self.engine._cap_working_image(canvas)
        self.assertEqual(orig_dims, (3600, 2800))
        self.assertLessEqual(max(capped.shape[:2]), 1800)

        with patch.object(
            self.engine,
            "_extract_text_bounded",
            return_value=("Official scan notice", "OCR mocked", "SUCCESS"),
        ):
            res = self.engine.analyze(image_bytes=raw, file_name="oversized_4k.png")

        self.assertEqual(res["image_forensics"]["dimensions"], {"width": 3600, "height": 2800})
        self.assertEqual(res["qr_evidence"]["decoded_count"], 1)
        self.assertEqual(res["qr_codes"][0]["payload"], "https://www.google.com")
        self.assertEqual(res["verdict"], "SAFE")

    def test_visual_qr_rapidocr_inference_serialized_no_concurrent_overlap(self) -> None:
        import threading
        import time

        engine = VisualQrEngine(ocr_timeout_sec=5.0)
        state_lock = threading.Lock()
        active = 0
        max_active = 0

        def _fake_ocr(_img: np.ndarray):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.06)
                return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Official notice", 0.99)], None
            finally:
                with state_lock:
                    active -= 1

        img = _encode_png(_make_qr_array("https://www.google.com"))
        with patch.object(engine, "_get_ocr_engine", return_value=_fake_ocr):
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results = list(
                    pool.map(
                        lambda idx: engine.analyze(image_bytes=img, file_name=f"c{idx}.png"),
                        range(3),
                    )
                )

        self.assertEqual(max_active, 1)
        for body in results:
            self.assertEqual(body["ocr_status"], "SUCCESS")
            self.assertEqual(body["verdict"], "SAFE")

    def test_visual_qr_ocr_timeout_busy_guard_prevents_queue_buildup(self) -> None:
        import threading
        import time

        engine = VisualQrEngine(ocr_timeout_sec=0.1)
        started = threading.Event()
        release = threading.Event()
        call_count = 0
        count_lock = threading.Lock()

        def _slow_then_fast_ocr(_img: np.ndarray):
            nonlocal call_count
            with count_lock:
                call_count += 1
                idx = call_count
            if idx == 1:
                started.set()
                release.wait(timeout=2.0)
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Recovered OCR", 0.99)], None

        img = _encode_png(_make_qr_array("https://www.google.com"))
        with patch.object(engine, "_get_ocr_engine", return_value=_slow_then_fast_ocr):
            res1 = engine.analyze(image_bytes=img, file_name="slow1.png")
            self.assertTrue(started.wait(timeout=1.0))
            self.assertEqual(res1["ocr_status"], "TIMEOUT")
            self.assertEqual(res1["qr_evidence"]["decoded_count"], 1)
            self.assertEqual(res1["verdict"], "NEEDS_CONTEXT")

            t0 = time.monotonic()
            res2 = engine.analyze(image_bytes=img, file_name="retry_while_busy.png")
            elapsed = time.monotonic() - t0
            self.assertEqual(res2["ocr_status"], "TIMEOUT")
            self.assertIn("busy", res2["ocr_note"].lower())
            self.assertLess(elapsed, 0.8)
            self.assertEqual(call_count, 1)

            release.set()
            time.sleep(0.1)
            res3 = engine.analyze(image_bytes=img, file_name="after_recovery.png")
            self.assertEqual(res3["ocr_status"], "SUCCESS")
            self.assertEqual(call_count, 2)

    def test_ela_skip_visuals_preserves_exact_scores_and_skips_heatmap(self) -> None:
        from engines.vision_ela_engine import VisionElaEngine

        ela = VisionElaEngine(ela_quality=90)
        receipt_bytes, _ = ela.generate_synthetic_tampered_receipt()

        score1, prob1, heatmap1, regions1, bgr1 = ela._compute_ela(
            receipt_bytes, include_visuals=True
        )
        score2, prob2, heatmap2, regions2, bgr2 = ela._compute_ela(
            receipt_bytes, include_visuals=False
        )

        self.assertEqual(score1, score2)
        self.assertEqual(prob1, prob2)
        self.assertEqual(regions1, regions2)
        self.assertTrue(len(heatmap1) > 0)
        self.assertIsNotNone(bgr1)
        self.assertEqual(heatmap2, "")
        self.assertIsNone(bgr2)

        analyzed = ela.analyze(image_bytes=receipt_bytes, file_name="check.png", preset=None)
        self.assertEqual(analyzed["original_image_base64"], "")
        self.assertTrue(len(analyzed["ela_heatmap_base64"]) > 0)

    def test_visual_qr_multi_qr_lazy_roi_scales_preserve_all_payloads(self) -> None:
        q1 = _make_qr_array("https://www.google.com/", box_size=220, border=24)
        q2 = _make_qr_array("https://forms.gle/P5LgtPZEpkM5ZK377", box_size=220, border=24)
        poster = np.full((620, 960, 3), 255, dtype=np.uint8)
        q1_bgr = cv2.cvtColor(q1, cv2.COLOR_GRAY2BGR)
        q2_bgr = cv2.cvtColor(q2, cv2.COLOR_GRAY2BGR)
        poster[60 : 60 + q1_bgr.shape[0], 50 : 50 + q1_bgr.shape[1]] = q1_bgr
        poster[60 : 60 + q2_bgr.shape[0], 500 : 500 + q2_bgr.shape[1]] = q2_bgr
        raw = _encode_png(poster)

        with patch.object(
            self.engine,
            "_extract_text_bounded",
            return_value=("Workshop Registration Poster", "OCR mocked", "SUCCESS"),
        ):
            r1 = self.engine.analyze(image_bytes=raw, file_name="multi_qr_lazy.png")
            r2 = self.engine.analyze(image_bytes=raw, file_name="multi_qr_lazy.png")

        payloads1 = [q["payload"] for q in r1["qr_codes"]]
        payloads2 = [q["payload"] for q in r2["qr_codes"]]
        self.assertEqual(r1["qr_evidence"]["decoded_count"], 2)
        self.assertEqual(payloads1, payloads2)
        self.assertIn("https://www.google.com/", payloads1)
        self.assertIn("https://forms.gle/P5LgtPZEpkM5ZK377", payloads1)

    def test_visual_qr_rejects_oversized_upload_bytes_with_413(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        oversized = b"x" * (app_main.MAX_IMAGE_UPLOAD_BYTES + 1024)
        client = TestClient(app_main.app)
        with patch.object(app_main.visual_qr_engine, "analyze") as mock_analyze:
            resp = client.post(
                "/api/scan/visual-qr",
                files={"file": ("huge.png", oversized, "image/png")},
            )
            self.assertEqual(resp.status_code, 413)
            self.assertIn("exceeds", resp.json()["detail"].lower())
            mock_analyze.assert_not_called()

    def test_image_qr_rejects_oversized_upload_bytes_with_413(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        oversized = b"y" * (app_main.MAX_IMAGE_UPLOAD_BYTES + 1024)
        client = TestClient(app_main.app)
        with patch.object(app_main.vision_engine, "analyze") as mock_analyze:
            resp = client.post(
                "/api/scan/image-qr",
                files={"file": ("huge_receipt.png", oversized, "image/png")},
            )
            self.assertEqual(resp.status_code, 413)
            self.assertIn("exceeds", resp.json()["detail"].lower())
            mock_analyze.assert_not_called()

    def test_visual_qr_rejects_decompression_bomb_pixel_dimensions_before_imdecode(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        bomb_img = Image.new("L", (6000, 5000), color=255)  # 30,000,000 px > 24 MP
        buf = io.BytesIO()
        bomb_img.save(buf, format="PNG", compress_level=9)
        bomb_bytes = buf.getvalue()
        self.assertLess(len(bomb_bytes), app_main.MAX_IMAGE_UPLOAD_BYTES)

        with patch("cv2.imdecode") as mock_imdecode:
            with self.assertRaises(ValueError):
                self.engine.analyze(image_bytes=bomb_bytes, file_name="bomb.png")
            mock_imdecode.assert_not_called()

            client = TestClient(app_main.app)
            resp = client.post(
                "/api/scan/visual-qr",
                files={"file": ("bomb.png", bomb_bytes, "image/png")},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("pixel", resp.json()["detail"].lower())
            mock_imdecode.assert_not_called()

    def test_visual_scan_semaphore_serializes_concurrent_http_requests(self) -> None:
        import asyncio
        import threading
        import time

        import httpx  # type: ignore

        import main as app_main

        tiny_png = _encode_png(_make_qr_array("https://www.google.com"))
        sample_resp = self.engine.analyze(image_bytes=tiny_png, file_name="base.png")

        state_lock = threading.Lock()
        active = 0
        max_active = 0
        first_entered = threading.Event()
        release_first = threading.Event()

        def _slow_analyze(**_kwargs):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            first_entered.set()
            try:
                release_first.wait(timeout=1.5)
                time.sleep(0.03)
                return dict(sample_resp)
            finally:
                with state_lock:
                    active -= 1

        async def _run() -> None:
            transport = httpx.ASGITransport(app=app_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                with patch.object(app_main.visual_qr_engine, "analyze", side_effect=_slow_analyze):
                    t1 = asyncio.create_task(
                        ac.post("/api/scan/visual-qr", files={"file": ("a.png", tiny_png, "image/png")})
                    )
                    await asyncio.to_thread(first_entered.wait, 1.0)
                    t2 = asyncio.create_task(
                        ac.post("/api/scan/visual-qr", files={"file": ("b.png", tiny_png, "image/png")})
                    )
                    # Let t2 enter sem.acquire() with the full 20s timeout before testing 0.05s 503 timeout
                    await asyncio.sleep(0.05)

                    # Verify bounded semaphore wait returns HTTP 503 cleanly on timeout
                    with patch.object(app_main, "VISUAL_SCAN_QUEUE_TIMEOUT_SEC", 0.05):
                        r_timeout = await ac.post(
                            "/api/scan/visual-qr",
                            files={"file": ("c.png", tiny_png, "image/png")},
                        )
                        self.assertEqual(r_timeout.status_code, 503)

                    release_first.set()
                    r1, r2 = await asyncio.gather(t1, t2)
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)

        asyncio.run(_run())
        self.assertEqual(max_active, 1)

    def test_non_visual_endpoints_unblocked_during_active_visual_scan(self) -> None:
        import asyncio
        import threading
        import time

        import httpx  # type: ignore

        import main as app_main

        tiny_png = _encode_png(_make_qr_array("https://www.google.com"))
        sample_resp = self.engine.analyze(image_bytes=tiny_png, file_name="base.png")
        entered = threading.Event()
        release = threading.Event()

        def _blocking_analyze(**_kwargs):
            entered.set()
            release.wait(timeout=2.0)
            return dict(sample_resp)

        async def _run() -> None:
            transport = httpx.ASGITransport(app=app_main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                with patch.object(app_main.visual_qr_engine, "analyze", side_effect=_blocking_analyze):
                    scan_task = asyncio.create_task(
                        ac.post("/api/scan/visual-qr", files={"file": ("slow.png", tiny_png, "image/png")})
                    )
                    ok = await asyncio.to_thread(entered.wait, 1.0)
                    self.assertTrue(ok)

                    t0 = time.monotonic()
                    health_resp, url_resp = await asyncio.gather(
                        ac.get("/api/health"),
                        ac.post("/api/scan/url-matter", json={"text": "https://www.google.com"}),
                    )
                    elapsed = time.monotonic() - t0
                    self.assertEqual(health_resp.status_code, 200)
                    self.assertEqual(url_resp.status_code, 200)
                    self.assertLess(elapsed, 0.8)

                    release.set()
                    scan_resp = await scan_task
                    self.assertEqual(scan_resp.status_code, 200)

        asyncio.run(_run())

    def test_unstop_event_registration_classified_as_third_party_platform(self) -> None:
        unstop_img = _make_qr_with_banner_png(
            "https://unstop.com/hackathons/iitb-techfest",
            ["IIT Bombay TechFest Hackathon Registration"],
        )
        res = self.engine.analyze(image_bytes=unstop_img, file_name="unstop_iitb.png")
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(
            res["url_evidence"][0]["domain_category"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )
        self.assertFalse(res["url_evidence"][0]["ownership_reputation_verified"])
        self.assertEqual(
            res["company_check"]["link_alignment"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )
        self.assertEqual(
            res["company_check"]["claim_support_status"],
            "DOES_NOT_ESTABLISH",
        )

    def test_college_event_on_third_party_platform_konfhub_not_marked_fraud(self) -> None:
        konfhub_img = _make_qr_with_banner_png(
            "https://konfhub.com/nitw-ai-symposium-2026",
            ["NIT Warangal AI Symposium Registration"],
        )
        res = self.engine.analyze(image_bytes=konfhub_img, file_name="konfhub_nitw.png")
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertNotIn(res["verdict"], ("CRITICAL SCAM", "SUSPICIOUS"))
        self.assertEqual(
            res["url_evidence"][0]["domain_category"],
            "THIRD_PARTY_REGISTRATION_PLATFORM",
        )
        self.assertFalse(res["url_evidence"][0]["ownership_reputation_verified"])

    def test_official_college_website_remains_official_college_domain(self) -> None:
        iitb_img = _make_qr_with_banner_png(
            "https://www.iitb.ac.in/en/events/techfest",
            ["IIT Bombay TechFest Workshop Registration Notice"],
        )
        res = self.engine.analyze(image_bytes=iitb_img, file_name="iitb_workshop.png")
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(
            res["url_evidence"][0]["domain_category"],
            "OFFICIAL_COLLEGE_DOMAIN",
        )
        self.assertTrue(res["url_evidence"][0]["ownership_reputation_verified"])
        self.assertEqual(res["company_check"]["claim_support_status"], "SUPPORTS")

    def test_unknown_suspicious_registration_domain_flagged_impersonation(self) -> None:
        spoof_img = _make_qr_with_banner_png(
            "https://iitb-fest-register.xyz/pay",
            ["IIT Bombay TechFest Hackathon Registration"],
        )
        res = self.engine.analyze(image_bytes=spoof_img, file_name="iitb_spoof_reg.png")
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(
            res["url_evidence"][0]["domain_category"],
            "SUSPICIOUS_IMPERSONATION_DOMAIN",
        )
        self.assertFalse(res["url_evidence"][0]["ownership_reputation_verified"])
        self.assertEqual(res["company_check"]["link_alignment"], "MISMATCH")
        self.assertEqual(res["company_check"]["claim_support_status"], "CONTRADICTS")

    def test_existing_verified_official_domains_unchanged(self) -> None:
        google_qr = _encode_png(_make_qr_array("https://www.google.com/"))
        res_g = self.engine.analyze(image_bytes=google_qr, file_name="google_root.png")
        self.assertEqual(res_g["verdict"], "SAFE")
        self.assertEqual(
            res_g["url_evidence"][0]["domain_category"],
            "VERIFIED_OFFICIAL_DOMAIN",
        )
        self.assertTrue(res_g["url_evidence"][0]["ownership_reputation_verified"])

        hr_qr = _encode_png(
            _make_qr_array("https://www.hackerrank.com/3rd-year-coding-assessment")
        )
        res_hr = self.engine.analyze(image_bytes=hr_qr, file_name="hackerrank_qr.png")
        self.assertEqual(res_hr["verdict"], "SAFE")
        self.assertEqual(
            res_hr["url_evidence"][0]["domain_category"],
            "VERIFIED_OFFICIAL_DOMAIN",
        )
        self.assertTrue(res_hr["url_evidence"][0]["ownership_reputation_verified"])

    def test_ela_rejects_image_exceeding_24mp_before_full_decode(self) -> None:
        from engines.vision_ela_engine import VisionElaEngine

        bomb_img = Image.new("L", (6000, 5000), color=255)  # 30,000,000 px > 24 MP
        buf = io.BytesIO()
        bomb_img.save(buf, format="PNG", compress_level=9)
        bomb_bytes = buf.getvalue()

        ela = VisionElaEngine(ela_quality=90)
        with patch.object(Image.Image, "convert") as mock_convert:
            with self.assertRaises(ValueError):
                ela._compute_ela(bomb_bytes)
            with self.assertRaises(ValueError):
                ela.analyze(image_bytes=bomb_bytes, file_name="bomb_ela.png")
            mock_convert.assert_not_called()

    def test_ela_accepts_image_within_24mp_pixel_limit(self) -> None:
        from engines.vision_ela_engine import VisionElaEngine

        valid_img = Image.new("RGB", (2000, 1500), color=(242, 245, 248))  # 3 MP <= 24 MP
        buf = io.BytesIO()
        valid_img.save(buf, format="PNG")
        valid_bytes = buf.getvalue()

        ela = VisionElaEngine(ela_quality=90)
        score, prob, heatmap_b64, regions, orig_bgr = ela._compute_ela(valid_bytes)
        self.assertGreaterEqual(score, 4.0)
        self.assertGreaterEqual(prob, 0.04)
        self.assertTrue(len(heatmap_b64) > 0)
        self.assertIsInstance(regions, list)
        self.assertIsNotNone(orig_bgr)
        self.assertLessEqual(max(orig_bgr.shape[:2]), 960)

    def test_ela_handles_malformed_image_headers_safely(self) -> None:
        from engines.vision_ela_engine import VisionElaEngine

        ela = VisionElaEngine(ela_quality=90)
        for bad_bytes in (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRcorrupt",
            b"not-a-valid-image-payload",
        ):
            ela._validate_pixel_limit(bad_bytes)
            score, prob, heatmap_b64, regions, orig_bgr = ela._compute_ela(bad_bytes)
            self.assertEqual((score, prob, heatmap_b64, regions, orig_bgr), (0.0, 0.0, "", [], None))
            res = ela.analyze(image_bytes=bad_bytes, file_name="malformed.png")
            self.assertEqual(res["file_name"], "malformed.png")
            self.assertEqual(res["qr_intent_type"], "NO QR DETECTED")
            self.assertEqual(res["ela_heatmap_base64"], "")

    def test_ela_existing_behavior_unchanged_for_valid_images(self) -> None:
        from engines.vision_ela_engine import VisionElaEngine

        ela = VisionElaEngine(ela_quality=90)
        preset_res = ela.analyze(preset="edited-gpay-receipt")
        self.assertGreaterEqual(preset_res["ela_anomaly_score"], 65.0)
        self.assertTrue(len(preset_res["ela_heatmap_base64"]) > 0)
        self.assertTrue(len(preset_res["original_image_base64"]) > 0)
        self.assertTrue(len(preset_res["tamper_regions"]) >= 1)

        receipt_bytes, _ = ela.generate_synthetic_tampered_receipt()
        direct_res = ela.analyze(image_bytes=receipt_bytes, file_name="receipt.png")
        self.assertGreaterEqual(direct_res["ela_anomaly_score"], 4.0)
        self.assertTrue(len(direct_res["ela_heatmap_base64"]) > 0)
        self.assertEqual(direct_res["original_image_base64"], "")
        self.assertIn("risk_score", direct_res)
        self.assertIn("metadata_mismatch", direct_res)

    def test_image_qr_endpoint_returns_400_for_oversized_pixel_dimensions(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        bomb_img = Image.new("L", (6000, 5000), color=255)  # 30 MP > 24 MP
        buf = io.BytesIO()
        bomb_img.save(buf, format="PNG", compress_level=9)
        bomb_bytes = buf.getvalue()
        self.assertLess(len(bomb_bytes), app_main.MAX_IMAGE_UPLOAD_BYTES)

        client = TestClient(app_main.app)
        with patch.object(Image.Image, "convert") as mock_convert:
            resp = client.post(
                "/api/scan/image-qr",
                files={"file": ("bomb_ela.png", bomb_bytes, "image/png")},
            )
            self.assertEqual(resp.status_code, 400)
            self.assertIn("pixel", resp.json()["detail"].lower())
            mock_convert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
