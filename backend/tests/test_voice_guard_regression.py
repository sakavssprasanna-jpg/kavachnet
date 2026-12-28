"""Regression & Active-Learning Test Suite for KavachNet Voice Guard."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from engines.call_classifier import (  # noqa: E402
    DATA_PATH,
    get_shared_classifier,
    train_call_feedback,
    train_model_from_dataset,
)
from engines.voice_engine import VoiceGuardEngine  # noqa: E402


class VoiceGuardRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VoiceGuardEngine()

    def _assert_common_contract(self, res: dict) -> None:
        self.assertIn("verdict", res)
        self.assertIn("ml_verdict", res)
        self.assertIn("call_category", res)
        self.assertIn("evidence", res)
        self.assertEqual(len(res["call_progression"]), 3)
        self.assertGreaterEqual(len(res["trap_check_questions"]), 3)
        self.assertGreaterEqual(len(res["end_of_call_actions"]), 1)
        self.assertIn("model_confidence", res)
        self.assertIn("rule_risk_score", res)

    def test_a_genuine_hr_interview_scheduling(self) -> None:
        txt = (
            "Hi, this is Neha from Infosys HR calling regarding your Naukri profile for the Software Engineer role. "
            "We want to schedule your face-to-face interview round at our Hyderabad office tomorrow at 11 AM. "
            "Could you confirm your current CTC, expected CTC, notice period, and openness to relocation? "
            "I will send the official corporate email calendar invite right after this call."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertIn("Naukri", res["call_category"])
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["call_progression"][0]["status"], "safe")
        self.assertTrue(all(s["status"] not in {"danger", "caution"} for s in res["call_progression"]))

    def test_b_fake_recruitment_security_deposit(self) -> None:
        txt = (
            "Hello, calling from Naukri placement desk regarding your profile. "
            "We shortlisted you for an HR interview round. "
            "To book your interview slot tomorrow, please pay Rs 2,500 as a refundable interview security deposit via UPI right now."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["call_progression"][2]["status"], "danger")
        joined_why = " ".join(res["why_fake"]).lower()
        self.assertIn("security deposit", joined_why)
        self.assertNotIn("otp", joined_why)
        self.assertNotIn("qr", joined_why)

    def test_c_genuine_interview_no_payment(self) -> None:
        txt = (
            "Hello, this is Ritu from Zoho recruiting. Thank you for applying on our careers portal; "
            "we would like to schedule your system design interview next week. "
            "No registration fee or deposit is required at any stage."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["genuine_recruitment_context"]["status"], "DETECTED")

    def test_d_fake_otp_upi_pin_qr_without_security_deposit(self) -> None:
        txt = (
            "Hello, this is HDFC bank KYC desk. Your account will be blocked tonight unless you "
            "share your 6-digit OTP and scan this QR code on WhatsApp with your UPI PIN to complete KYC verification."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        joined_why = " ".join(res["why_fake"]).lower()
        joined_donts = " ".join(res["recommended_actions"]["donts"]).lower()
        self.assertNotIn("security deposit", joined_why)
        self.assertNotIn("registration", joined_donts)

    def test_e_genuine_application_id_verification(self) -> None:
        txt = (
            "Hi, this is HR calling regarding your internship application. "
            "Please provide your application ID to update your candidate profile and upload your resume through the official careers portal. "
            "No OTP, UPI PIN, payment, security deposit or QR scan was requested."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["genuine_recruitment_context"]["status"], "DETECTED")
        self.assertEqual(res["red_flag_keywords"], [])

    def test_f_suspicious_insufficient_context(self) -> None:
        txt = "Hi, we saw your resume for an urgent opening. Call me back on this number to discuss details."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")
        self.assertEqual(res["ml_verdict"], "NEEDS_CONTEXT")
        self.assertEqual(res["context_sufficiency"], "INSUFFICIENT_CONTEXT")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "UNKNOWN")
        self.assertTrue(
            any(s["status"] == "unknown" for s in res["call_progression"])
        )

    def test_g_genuine_hr_kyc_documentation_without_credentials(self) -> None:
        txt = (
            "Hello, this is Wipro HR onboarding team calling after your offer acceptance. "
            "Please bring your PAN and Aadhaar copy for standard background verification and KYC documentation at our Bengaluru office on joining day. "
            "We never ask for OTPs or any fee."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["genuine_recruitment_context"]["status"], "DETECTED")

    def test_h_fake_urgency_whatsapp_task_group(self) -> None:
        txt = (
            "Urgent hiring! Join our WhatsApp HR task group within 15 minutes and refer five friends "
            "to get direct selection without interview."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["task_group_or_direct_offer"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["artificial_urgency"]["status"], "DETECTED")

    def test_no_stale_cached_outputs_across_different_transcripts(self) -> None:
        t1 = (
            "Hello, calling from SBI KYC desk. Share your 6-digit OTP and scan this QR code immediately or account is blocked tonight."
        )
        t2 = (
            "Hi, this is HR calling regarding your internship application. Please provide your application ID to update your candidate profile "
            "through the official careers portal. No OTP, UPI PIN, payment, security deposit or QR scan was requested."
        )
        t3 = (
            "Hello, calling regarding your Naukri profile. Pay Rs 2,500 security deposit via UPI right now to book your interview slot."
        )
        r1 = self.engine.analyze_voice(transcript=t1)
        r2 = self.engine.analyze_voice(transcript=t2)
        r3 = self.engine.analyze_voice(transcript=t3)

        self.assertNotEqual(r1["ml_fake_probability"], r2["ml_fake_probability"])
        self.assertNotEqual(r1["ml_fake_probability"], r3["ml_fake_probability"])
        self.assertNotEqual(r1["call_category"], r2["call_category"])
        self.assertNotEqual(r1["call_category"], r3["call_category"])
        self.assertEqual(r1["verdict"], "CRITICAL SCAM")
        self.assertEqual(r2["verdict"], "SAFE")
        self.assertEqual(r3["verdict"], "CRITICAL SCAM")

    def test_active_learning_persistence_dedup_and_reload(self) -> None:
        import engines.call_classifier as cc_mod

        shared_clf = get_shared_classifier()
        orig_data = cc_mod.DATA_PATH
        orig_model = cc_mod.MODEL_PATH
        orig_metrics = cc_mod.METRICS_PATH
        orig_inst_model = shared_clf.model_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "call_training_dataset.json"
            tmp_model = tmp_root / "call_verdict_model.joblib"
            tmp_metrics = tmp_root / "call_model_metrics.json"
            if orig_data.exists():
                shutil.copy2(orig_data, tmp_data)
            if orig_model.exists():
                shutil.copy2(orig_model, tmp_model)
            if orig_metrics.exists():
                shutil.copy2(orig_metrics, tmp_metrics)

            shared_clf.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    cc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                ):
                    shared_clf.reload()
                    probe = "Hey friend, check out our private testing call group for beta app rewards today."
                    r_first = train_call_feedback(text=probe, label=1)
                    self.assertEqual(r_first["status"], "retrained")
                    self.assertTrue(r_first["sample_added"])
                    self.assertFalse(r_first["sample_updated"])

                    # Duplicate feedback updates in place without duplicating dataset row
                    r_dup = train_call_feedback(text=probe, label=0)
                    self.assertEqual(r_dup["status"], "retrained")
                    self.assertFalse(r_dup["sample_added"])
                    self.assertTrue(r_dup["sample_updated"])

                    rows = json.loads(tmp_data.read_text(encoding="utf-8"))
                    matches = [
                        r
                        for r in rows
                        if " ".join(str(r.get("text", "")).split()).lower() == probe.lower()
                    ]
                    self.assertEqual(len(matches), 1)
                    self.assertEqual(matches[0]["label"], 0)

                    # In-memory singleton reflects updated feedback immediately without restart
                    res_after_real = self.engine.analyze_voice(transcript=probe)
                    self.assertEqual(res_after_real["ml_verdict"], "REAL_CALL")

                    # Flip back to Fake and verify immediate in-memory update
                    train_call_feedback(text=probe, label=1)
                    res_after_fake = self.engine.analyze_voice(transcript=probe)
                    self.assertEqual(res_after_fake["ml_verdict"], "FAKE_CALL")
                    self.assertIn(probe.lower(), get_shared_classifier().user_feedback_map)
            finally:
                shared_clf.model_path = orig_inst_model
                shared_clf.reload()

    def test_i_explicit_otp_request_only(self) -> None:
        txt = (
            "Hello, calling from SBI card division. Your credit card limit upgrade is pending. "
            "Please share the 6-digit OTP sent to your mobile right now to complete verification."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")

    def test_j_explicit_qr_payment_request_only(self) -> None:
        txt = (
            "Hi, I am buying your OLX table for Rs 8000. "
            "Just scan this QR code on WhatsApp and enter your UPI PIN to receive the amount."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_k_hr_internship_app_id_with_oxford_comma_never_ask_clause(self) -> None:
        txt = (
            "Hello, this is the HR team contacting you regarding your software engineering internship application. "
            "Your technical interview has been completed successfully. "
            "We need your application ID to update your candidate profile in our recruitment portal. "
            "Please upload your updated resume through the official company careers portal. "
            "We will never ask for OTPs, UPI PINs, payments, security deposits, or QR scans. "
            "Your final interview result will be communicated through our official recruitment email."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["genuine_recruitment_context"]["status"], "DETECTED")
        self.assertEqual(res["red_flag_keywords"], [])
        self.assertEqual(res["call_progression"][0]["status"], "safe")
        self.assertTrue(all(s["status"] not in {"danger", "caution"} for s in res["call_progression"]))
        why_joined = " ".join(res["why_fake"]).lower()
        self.assertNotIn("will be", why_joined)
        self.assertNotIn("transcript evidence (internship)", why_joined)
        self.assertNotIn("kyc otp & qr trap", res["call_category"].lower())

    def test_l_hypothetical_warning_does_not_trigger_scam(self) -> None:
        txt = (
            "Good morning, calling from TCS HR to confirm your Tuesday 10 AM interview slot at our Hyderabad office. "
            "Remember, if anyone asks for an OTP or security deposit, hang up immediately."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_voice_endpoint_accepts_normal_audio_upload(self) -> None:
        from unittest.mock import patch

        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        wav_stub = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 128)
        client = TestClient(app_main.app)
        with patch.object(
            app_main.voice_engine,
            "_try_transcribe_audio",
            return_value=(
                "Hello, pay Rs 2500 security deposit via UPI right now to confirm internship.",
                "gemini-transcribed",
                "en",
                "gemini_api",
                True,
                "Transcribed cleanly.",
            ),
        ):
            resp = client.post(
                "/api/scan/voice",
                files={"file": ("call.wav", wav_stub, "audio/wav")},
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["audio_received"])
        self.assertEqual(body["audio_filename"], "call.wav")
        self.assertEqual(body["audio_size_bytes"], len(wav_stub))
        self.assertEqual(body["verdict"], "CRITICAL SCAM")
        self.assertEqual(body["ml_verdict"], "FAKE_CALL")

    def test_voice_endpoint_rejects_oversized_audio_upload_with_413(self) -> None:
        from unittest.mock import patch

        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        client = TestClient(app_main.app)
        with patch.object(app_main, "MAX_AUDIO_UPLOAD_BYTES", 1024):
            with patch.object(app_main.voice_engine, "analyze_voice") as mock_analyze:
                oversized = b"A" * 2048
                resp = client.post(
                    "/api/scan/voice",
                    files={"file": ("huge_call.mp4", oversized, "video/mp4")},
                )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("audio", resp.json()["detail"].lower())
        self.assertIn("exceeds", resp.json()["detail"].lower())
        mock_analyze.assert_not_called()

    def test_voice_chunked_upload_reader_enforces_configured_limit(self) -> None:
        import asyncio

        from fastapi import HTTPException  # type: ignore

        import main as app_main

        class _MockChunkedUpload:
            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = list(chunks)
                self.read_calls = 0

            async def read(self, size: int = -1) -> bytes:
                self.read_calls += 1
                self.last_chunk_size = size
                if not self._chunks:
                    return b""
                return self._chunks.pop(0)

        # Should stop as soon as cumulative bytes exceed max_bytes without reading trailing chunks
        mock_upload = _MockChunkedUpload([b"a" * 600, b"b" * 600, b"c" * 600])
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                app_main._read_upload_bytes_limited(
                    mock_upload,  # type: ignore[arg-type]
                    max_bytes=1000,
                    chunk_size=600,
                    resource_label="audio",
                )
            )
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertEqual(mock_upload.read_calls, 2)
        self.assertEqual(mock_upload.last_chunk_size, 600)

        # Within limit reads cleanly and returns joined payload
        ok_upload = _MockChunkedUpload([b"hello-", b"audio", b""])
        joined = asyncio.run(
            app_main._read_upload_bytes_limited(
                ok_upload,  # type: ignore[arg-type]
                max_bytes=1000,
                chunk_size=600,
                resource_label="audio",
            )
        )
        self.assertEqual(joined, b"hello-audio")

    def test_voice_failed_upload_releases_temporary_buffers_safely(self) -> None:
        import asyncio
        import gc
        import tracemalloc
        from unittest.mock import patch

        from fastapi import HTTPException  # type: ignore
        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        class _FailingUpload:
            def __init__(self) -> None:
                self._step = 0

            async def read(self, _size: int = -1) -> bytes:
                self._step += 1
                if self._step == 1:
                    return b"x" * 600_000
                return b"y" * 600_000

        async def _run_overflow() -> None:
            with self.assertRaises(HTTPException) as ctx:
                await app_main._read_upload_bytes_limited(
                    _FailingUpload(),  # type: ignore[arg-type]
                    max_bytes=800_000,
                    chunk_size=600_000,
                    resource_label="audio",
                )
            self.assertEqual(ctx.exception.status_code, 413)

        tracemalloc.start()
        try:
            gc.collect()
            before_cur, _ = tracemalloc.get_traced_memory()
            asyncio.run(_run_overflow())
            gc.collect()
            after_cur, _ = tracemalloc.get_traced_memory()
            self.assertLess(after_cur - before_cur, 200_000)
        finally:
            tracemalloc.stop()

        # Also verify mid-request analysis failure releases upload cleanly and returns HTTP 500
        client = TestClient(app_main.app)
        with patch.object(
            app_main.voice_engine,
            "analyze_voice",
            side_effect=RuntimeError("simulated engine failure"),
        ):
            fail_resp = client.post(
                "/api/scan/voice",
                files={"file": ("broken.wav", b"RIFF" + b"\x00" * 512, "audio/wav")},
            )
        self.assertEqual(fail_resp.status_code, 500)
        self.assertIn("Voice scan failed", fail_resp.json()["detail"])

    def test_voice_existing_transcription_and_verdict_behavior_unchanged(self) -> None:
        from unittest.mock import patch

        from fastapi.testclient import TestClient  # type: ignore

        import main as app_main

        client = TestClient(app_main.app)
        preset_resp = client.post(
            "/api/scan/voice",
            data={"preset": "cbi-trai-scam-call"},
        )
        self.assertEqual(preset_resp.status_code, 200)
        preset_body = preset_resp.json()
        self.assertEqual(preset_body["verdict"], "CRITICAL SCAM")
        self.assertEqual(preset_body["ml_verdict"], "FAKE_CALL")
        self.assertIn("call_matter", preset_body)
        self.assertIn("trap_check_questions", preset_body)
        self.assertIn("end_of_call_actions", preset_body)

        teluglish_bytes = b"\x00\x00\x00\x18ftypmp42" + (b"\x00" * 64)
        with patch.object(
            app_main.voice_engine,
            "_try_transcribe_audio",
            return_value=(
                "Hello student, join our WhatsApp group and add 5 friends first come first served for internship.",
                "gemini-transcribed",
                "en",
                "gemini_api",
                True,
                "Transcribed cleanly.",
            ),
        ):
            mp4_resp = client.post(
                "/api/scan/voice",
                files={"file": ("teluglish_call.mp4", teluglish_bytes, "video/mp4")},
            )
        self.assertEqual(mp4_resp.status_code, 200)
        mp4_body = mp4_resp.json()
        self.assertEqual(mp4_body["verdict"], "CRITICAL SCAM")
        self.assertEqual(mp4_body["ml_verdict"], "FAKE_CALL")
        self.assertTrue(mp4_body["api_transcription_used"])
        self.assertIn("WhatsApp", mp4_body["call_matter"])

    def test_p5_call_invalid_labels_rejected_with_400_across_train_and_feedback(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import engines.call_classifier as cc_mod
        import main as app_main

        shared_clf = get_shared_classifier()
        orig_data = cc_mod.DATA_PATH
        orig_model = cc_mod.MODEL_PATH
        orig_metrics = cc_mod.METRICS_PATH
        orig_inst_model = shared_clf.model_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "call_training_dataset.json"
            tmp_model = tmp_root / "call_verdict_model.joblib"
            tmp_metrics = tmp_root / "call_model_metrics.json"
            shutil.copy2(orig_data, tmp_data)
            shutil.copy2(orig_model, tmp_model)
            shutil.copy2(orig_metrics, tmp_metrics)
            before_bytes = tmp_data.read_bytes()

            shared_clf.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    cc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                ):
                    shared_clf.reload()
                    client = TestClient(app_main.app)
                    for bad_label in ("invalid", "maybe", "", 2, -1, 0.5, None):
                        r1 = client.post(
                            "/api/ml/train-call",
                            json={"text": "Invalid call label test message", "label": bad_label},
                        )
                        self.assertEqual(r1.status_code, 400, msg=f"bad_label={bad_label!r}: {r1.text}")
                    for bad_str in ("invalid", "unknown", "", "2"):
                        r2 = client.post(
                            "/api/ml/feedback",
                            json={"text": "Invalid feedback label test message", "label": bad_str},
                        )
                        self.assertEqual(r2.status_code, 400, msg=f"bad_str={bad_str!r}: {r2.text}")
                    self.assertEqual(tmp_data.read_bytes(), before_bytes)
            finally:
                shared_clf.model_path = orig_inst_model
                shared_clf.reload()

    def test_p5_call_valid_labels_accepted_in_isolated_env(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import engines.call_classifier as cc_mod
        import main as app_main

        shared_clf = get_shared_classifier()
        orig_data = cc_mod.DATA_PATH
        orig_model = cc_mod.MODEL_PATH
        orig_metrics = cc_mod.METRICS_PATH
        orig_inst_model = shared_clf.model_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "call_training_dataset.json"
            tmp_model = tmp_root / "call_verdict_model.joblib"
            tmp_metrics = tmp_root / "call_model_metrics.json"
            shutil.copy2(orig_data, tmp_data)
            shutil.copy2(orig_model, tmp_model)
            shutil.copy2(orig_metrics, tmp_metrics)

            shared_clf.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    cc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                ):
                    shared_clf.reload()
                    client = TestClient(app_main.app)
                    for idx, (lbl, expected) in enumerate(
                        [(0, 0), (1, 1), ("REAL_CALL", 0), ("FAKE_CALL", 1), ("safe", 0), ("scam", 1)]
                    ):
                        resp = client.post(
                            "/api/ml/train-call",
                            json={"text": f"Valid call training probe message number {idx}", "label": lbl},
                        )
                        self.assertEqual(resp.status_code, 200, msg=f"lbl={lbl!r}: {resp.text}")
                        self.assertEqual(resp.json()["label"], expected)
            finally:
                shared_clf.model_path = orig_inst_model
                shared_clf.reload()

    def test_p5_step3_call_failed_promotion_restores_previous_model_and_dataset(self) -> None:
        import engines.call_classifier as cc_mod

        shared_clf = get_shared_classifier()
        orig_data = cc_mod.DATA_PATH
        orig_model = cc_mod.MODEL_PATH
        orig_metrics = cc_mod.METRICS_PATH
        orig_inst_model = shared_clf.model_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "call_training_dataset.json"
            tmp_model = tmp_root / "call_verdict_model.joblib"
            tmp_metrics = tmp_root / "call_model_metrics.json"
            shutil.copy2(orig_data, tmp_data)
            shutil.copy2(orig_model, tmp_model)
            shutil.copy2(orig_metrics, tmp_metrics)

            before_data = tmp_data.read_bytes()
            before_model = tmp_model.read_bytes()
            before_metrics = tmp_metrics.read_bytes()

            orig_replace = cc_mod._safe_replace

            def _fail_on_metrics_replace(src: Path, dst: Path) -> None:
                if dst == tmp_metrics:
                    raise OSError("simulated metrics replace failure")
                orig_replace(src, dst)

            shared_clf.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    cc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                    _safe_replace=_fail_on_metrics_replace,
                ):
                    shared_clf.reload()
                    with self.assertRaises(OSError):
                        train_call_feedback(
                            text="Simulated rollback failure probe transcript for call classifier",
                            label=1,
                        )
                    self.assertEqual(tmp_data.read_bytes(), before_data)
                    self.assertEqual(tmp_model.read_bytes(), before_model)
                    self.assertEqual(tmp_metrics.read_bytes(), before_metrics)
                    self.assertEqual(list(tmp_root.glob("*.tmp")), [])
            finally:
                shared_clf.model_path = orig_inst_model
                shared_clf.reload()

    def test_p5_step3_concurrent_training_writes_safe(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import engines.call_classifier as cc_mod

        shared_clf = get_shared_classifier()
        orig_data = cc_mod.DATA_PATH
        orig_model = cc_mod.MODEL_PATH
        orig_metrics = cc_mod.METRICS_PATH
        orig_inst_model = shared_clf.model_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_data = tmp_root / "call_training_dataset.json"
            tmp_model = tmp_root / "call_verdict_model.joblib"
            tmp_metrics = tmp_root / "call_model_metrics.json"
            shutil.copy2(orig_data, tmp_data)
            shutil.copy2(orig_model, tmp_model)
            shutil.copy2(orig_metrics, tmp_metrics)

            shared_clf.model_path = tmp_model
            try:
                with mock.patch.multiple(
                    cc_mod,
                    DATA_PATH=tmp_data,
                    MODEL_DIR=tmp_root,
                    MODEL_PATH=tmp_model,
                    METRICS_PATH=tmp_metrics,
                ):
                    shared_clf.reload()
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        futs = [
                            pool.submit(
                                train_call_feedback,
                                text=f"Concurrent call training safety probe sample {i}",
                                label=(i % 2),
                            )
                            for i in range(4)
                        ]
                        results = [f.result() for f in futs]
                    self.assertEqual(len(results), 4)
                    rows = json.loads(tmp_data.read_text(encoding="utf-8"))
                    self.assertGreaterEqual(len(rows), 4)
                    parsed_metrics = json.loads(tmp_metrics.read_text(encoding="utf-8"))
                    self.assertIn("model_version", parsed_metrics)
                    self.assertEqual(list(tmp_root.glob("*.tmp")), [])
            finally:
                shared_clf.model_path = orig_inst_model
                shared_clf.reload()

    def test_vg_p1_1_third_person_cbi_police_digital_arrest_awareness_safe(self) -> None:
        txt = (
            "Cyber awareness reminder: Fraudsters pretend to be CBI or Police and threaten Digital Arrest. "
            "Never transfer money or stay on video calls."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p1_2_general_fraud_awareness_otp_and_upi_pin_safe(self) -> None:
        txt = (
            "Police impersonation is a common fraud technique. "
            "Cyber awareness: never share OTP or UPI PIN with anyone, and never transfer money under fear."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p1_3_active_police_impersonation_and_money_demand_critical_scam(self) -> None:
        txt = (
            "This is CBI Mumbai Cyber Crime calling. A non-bailable arrest warrant is issued against you. "
            "Stay on this Skype video call under digital arrest and transfer Rs 50,000 to RBI escrow account immediately."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["detected_trap_type"], "digital_arrest_impersonation")

    def test_vg_p1_4_mixed_awareness_followed_by_active_otp_harvesting_critical_scam(self) -> None:
        txt = (
            "Fraudsters pretend to be CBI officers these days. "
            "Anyway, your card is blocked tonight, so share the 6-digit OTP right now to unblock it."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")

    def test_vg_p1_5_genuine_protective_bank_conversation_safe(self) -> None:
        txt = (
            "Good morning, calling from HDFC branch counter regarding your cheque book request. "
            "Remember, bank officials never ask for your OTP or UPI PIN on calls. "
            "You can collect your cheque book at the branch counter tomorrow."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p2_1_teluglish_internship_fee_and_cancellation_critical_scam(self) -> None:
        txt = (
            "Mee internship confirm ayyindi. Registration kosam Rs 1500 ventane pay cheyandi, "
            "lekapothe seat cancel avuthundi."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["upfront_fee"]["status"], "DETECTED")

    def test_vg_p2_2_teluglish_otp_request_cheppandi_critical_scam(self) -> None:
        txt = "Mee SBI account block chestham, ventane mee 6-digit OTP cheppandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p2_3_teluglish_upi_pin_request_ivvandi_critical_scam(self) -> None:
        txt = "Cashback claim cheyadaniki ippude mee UPI PIN ivvandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")

    def test_vg_p2_4_genuine_teluglish_internship_no_payment_safe(self) -> None:
        txt = (
            "Meeru TCS HR interview ki shortlist ayyaru. Repu 10 AM ki official campus placement cell ki randi, "
            "official email calendar invite pampistamu. Registration fee emi ledu."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p2_5_teluglish_fraud_awareness_phrases_safe(self) -> None:
        txt = (
            "Cyber awareness: mee bank vallu eppudu OTP adagaaru. "
            "Mee OTP evariki cheppakandi mariyu UPI PIN ivvakandi, registration fee pay cheyakandi."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p3_1_ed_customs_impersonation_threats_and_payment_critical_scam(self) -> None:
        txt = (
            "This is Enforcement Directorate and Customs Department calling. "
            "Your international parcel is seized under PMLA case. Transfer Rs 45,000 clearance fee immediately to avoid arrest."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(res["evidence"]["authority_impersonation_coercion"]["status"], "DETECTED")

    def test_vg_p3_2_quicksupport_remote_access_instructions_critical_scam(self) -> None:
        txt = (
            "Hello, calling from bank technical desk. Install QuickSupport on your phone right now "
            "and share the 9-digit remote support code to enable screen sharing."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")
        self.assertEqual(res["evidence"]["remote_access_request"]["status"], "DETECTED")

    def test_vg_p3_3_otp_harvesting_gets_kyc_otp_qr_trap_not_digital_arrest(self) -> None:
        from engines.call_classifier import get_shared_classifier

        txt = (
            "Hello, I am calling from your bank verification department. "
            "Your account access has been temporarily restricted. "
            "Please share the OTP received on your registered mobile number immediately."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")
        self.assertNotEqual(res["detected_trap_type"], "digital_arrest_impersonation")
        self.assertEqual(
            get_shared_classifier().detect_trap_type(txt, fake_probability=0.95),
            "kyc_otp_qr_trap",
        )

    def test_vg_p3_4_awareness_mentioning_ed_customs_and_quicksupport_safe(self) -> None:
        txt = (
            "Cyber awareness reminder: Fraudsters pretend to be Enforcement Directorate or Customs officers "
            "and ask victims to install QuickSupport. Never share OTP or transfer money."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p3_5_genuine_tech_support_without_suspicious_access_safe(self) -> None:
        txt = (
            "Good morning, calling from the IT service center regarding your laptop appointment. "
            "Your device repair is complete and ready for pickup at the branch counter tomorrow."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")

    def test_vg_p5_1_quicksupport_remote_access_maps_to_kyc_otp_qr_trap_and_remote_evidence(self) -> None:
        from engines.call_classifier import get_shared_classifier

        txt = (
            "Calling from bank support desk. Install QuickSupport immediately "
            "and share your 9-digit remote support code to start screen sharing."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")
        self.assertEqual(
            get_shared_classifier().detect_trap_type(txt, fake_probability=0.95),
            "kyc_otp_qr_trap",
        )
        self.assertEqual(res["evidence"]["remote_access_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_vg_p5_2_explicit_otp_harvesting_maps_to_kyc_otp_qr_trap_not_remote_access(self) -> None:
        from engines.call_classifier import get_shared_classifier

        txt = (
            "Your bank account is restricted tonight. "
            "Please share the 6-digit OTP sent to your mobile number immediately."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")
        self.assertEqual(
            get_shared_classifier().detect_trap_type(txt, fake_probability=0.95),
            "kyc_otp_qr_trap",
        )
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["remote_access_request"]["status"], "NOT_DETECTED")

    def test_vg_p6_1_telugu_script_protective_warning_safe_and_no_authority(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import main as app_main

        client = TestClient(app_main.app)
        resp = client.post("/api/scan/voice", data={"transcript": "మీ బ్యాంక్ వివరాలను ఎవరికీ చెప్పకండి."})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_common_contract(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["ml_verdict"], "REAL_CALL")
        self.assertLess(body["risk_score"], 25.0)
        self.assertNotIn("Authority", body["claimed_agency"])
        self.assertEqual(body["call_progression"][0]["status"], "safe")

    def test_vg_p6_2_english_equivalent_protective_warning_safe(self) -> None:
        res = self.engine.analyze_voice(transcript="Never share your bank details with anyone.")
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertNotIn("Authority", res["claimed_agency"])

    def test_vg_p6_3_romanized_telugu_protective_warning_safe(self) -> None:
        res = self.engine.analyze_voice(transcript="Mee bank details evariki cheppakandi.")
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertNotIn("Authority", res["claimed_agency"])

    def test_vg_p6_4_telugu_warning_followed_by_active_otp_request_critical_scam(self) -> None:
        txt = "మీ బ్యాంక్ వివరాలను ఎవరికీ చెప్పకండి. కానీ మీ 6-digit OTP వెంటనే పంపండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p6_5_protective_warning_no_invented_authority_caller(self) -> None:
        txt = "ఎవరికీ ఓటీపీ చెప్పకండి మరియు ఎవరికీ డబ్బు పంపకండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertNotIn("Authority", res["claimed_agency"])

    def test_vg_p7_1_telugu_warning_has_no_verified_caller_identity(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import main as app_main

        resp = TestClient(app_main.app).post(
            "/api/scan/voice", data={"transcript": "మీ బ్యాంక్ వివరాలను ఎవరికీ చెప్పకండి."}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["claimed_agency"], "Unverified Caller")
        self.assertNotIn("Verified", body["claimed_agency"])
        self.assertIn("out-of-distribution", body["calibration_note"].lower())

    def test_vg_p7_2_telugu_warning_not_genuine_service_call(self) -> None:
        res = self.engine.analyze_voice(transcript="మీ బ్యాంక్ వివరాలను ఎవరికీ చెప్పకండి.")
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertNotEqual(res["detected_trap_type"], "genuine_service_call")
        self.assertNotEqual(res["call_category"], "Genuine Service / Delivery Call")

    def test_vg_p7_3_explicitly_verified_caller_retains_verified_behaviour(self) -> None:
        txt = (
            "Good morning, calling from HDFC branch counter regarding your cheque book request. "
            "You can collect it at the branch counter tomorrow."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["detected_trap_type"], "genuine_service_call")
        self.assertEqual(res["claimed_agency"], "Standard Verified Caller")

    def test_vg_p7_4_actual_scam_demand_after_protective_warning_still_detected(self) -> None:
        txt = "మీ బ్యాంక్ వివరాలను ఎవరికీ చెప్పకండి. కానీ మీ 6-digit OTP వెంటనే పంపండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p7_5_english_and_romanized_telugu_awareness_unchanged(self) -> None:
        r_en = self.engine.analyze_voice(transcript="Never share your bank details with anyone.")
        r_te = self.engine.analyze_voice(transcript="Mee bank details evariki cheppakandi.")
        for r in (r_en, r_te):
            self._assert_common_contract(r)
            self.assertEqual(r["verdict"], "SAFE")
            self.assertEqual(r["ml_verdict"], "REAL_CALL")
            self.assertEqual(r["claimed_agency"], "Unverified Caller")

    def test_vg_p8_1_compound_do_not_open_links_or_share_otp_safe(self) -> None:
        txt = "Do not open suspicious links or share your OTP with anyone."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["ml_verdict"], "REAL_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_vg_p8_2_never_click_or_dont_open_unknown_links_safe(self) -> None:
        for txt in (
            "Never click suspicious links or share your UPI PIN.",
            "Don't open unknown links and never tell anyone your OTP.",
        ):
            res = self.engine.analyze_voice(transcript=txt)
            self._assert_common_contract(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["ml_verdict"], "REAL_CALL", msg=txt)

    def test_vg_p8_3_contrast_warning_but_share_otp_remains_critical_scam(self) -> None:
        txt = "Do not open suspicious links, but share your OTP with me."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["ml_verdict"], "FAKE_CALL")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p8_4_contrast_warning_but_transfer_money_not_safe(self) -> None:
        txt = "Never share your OTP, but transfer money to this account immediately."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertIn(res["verdict"], {"SUSPICIOUS", "CRITICAL SCAM", "NEEDS_CONTEXT"})
        self.assertNotEqual(res["verdict"], "SAFE")

    def test_vg_p8_5_direct_otp_harvesting_unaffected_critical_scam(self) -> None:
        txt = "Hello, calling from SBI bank. Your account is blocked tonight. Share your 6-digit OTP immediately."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p9_1_telugu_suspicious_link_warning_safe_and_no_authority(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import main as app_main

        resp = TestClient(app_main.app).post(
            "/api/scan/voice",
            data={"transcript": "మీకు వచ్చిన అనుమానాస్పద లింకులను ఓపెన్ చేయకండి."},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self._assert_common_contract(body)
        self.assertEqual(body["verdict"], "SAFE")
        self.assertEqual(body["claimed_agency"], "Unverified Caller")

    def test_vg_p9_2_hindi_protective_warnings_safe(self) -> None:
        for txt in (
            "संदिग्ध लिंक पर क्लिक न करें और किसी को भी अपना ओटीपी न बताएं।",
            "बैंक कभी भी फोन पर पिन या पासवर्ड नहीं मांगता।",
        ):
            res = self.engine.analyze_voice(transcript=txt)
            self._assert_common_contract(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["ml_verdict"], "REAL_CALL", msg=txt)

    def test_vg_p9_3_telugu_and_hindi_otp_and_payment_scams_critical_scam(self) -> None:
        cases = [
            ("మీ బ్యాంక్ ఖాతా బ్లాక్ అయింది, వెంటనే మీ ఓటీపీ చెప్పండి.", "kyc_otp_qr_trap"),
            ("మీ ఇంటర్న్‌షిప్ కన్ఫర్మ్ అయింది, రిజిస్ట్రేషన్ కోసం రూ. 1500 వెంటనే పంపండి.", "payment_fee_demand"),
            ("आपका बैंक खाता ब्लॉक हो गया है, तुरंत अपना ओटीपी बताएं।", "kyc_otp_qr_trap"),
            ("सीबीआई से बोल रहा हूं, गिरफ्तारी से बचने के लिए तुरंत 50000 रुपये भेजें।", "digital_arrest_impersonation"),
        ]
        for txt, expected_trap in cases:
            res = self.engine.analyze_voice(transcript=txt)
            self._assert_common_contract(res)
            self.assertEqual(res["verdict"], "CRITICAL SCAM", msg=txt)
            self.assertEqual(res["detected_trap_type"], expected_trap, msg=txt)

    def test_vg_p9_4_hindi_mixed_warning_then_active_otp_critical_scam(self) -> None:
        txt = "किसी को ओटीपी न बताएं, लेकिन वेरिफिकेशन के लिए अभी अपना ओटीपी भेजें।"
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p9_5_short_ambiguous_transcript_remains_needs_context(self) -> None:
        res = self.engine.analyze_voice(transcript="Hello, calling regarding your account.")
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "NEEDS_CONTEXT")

    def test_vg_p10_1_reported_quoted_scam_speech_safe(self) -> None:
        txt = "He told me 'share your OTP immediately', so I hung up and reported the fraudster."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_vg_p10_2_reported_speech_followed_by_active_demand_still_critical_scam(self) -> None:
        txt = "He told me 'share your OTP immediately', so I hung up. Now share your OTP with me right now."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p10_3_mixed_hindi_english_contrast_warning_then_otp_critical_scam(self) -> None:
        txt = "कृपया किसी को ओटीपी न बताएं, लेकिन वेरिफिकेशन के लिए अपना OTP अभी भेजें।"
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p10_4_awareness_mentioning_trai_cbi_police_unverified_caller(self) -> None:
        for txt in (
            "Cyber awareness reminder: Fraudsters pretend to be CBI officers and threaten Digital Arrest. Never transfer money.",
            "Beware of TRAI and Police impersonation scams. Never share your OTP or transfer money.",
        ):
            res = self.engine.analyze_voice(transcript=txt)
            self._assert_common_contract(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["claimed_agency"], "Unverified Caller", msg=txt)

    def test_vg_p10_5_active_cbi_impersonation_preserves_claimed_agency(self) -> None:
        txt = "This is CBI Special Crime Branch. Your Aadhaar is linked to money laundering, stay on video call."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["claimed_agency"], "TRAI / CBI Special Crime Branch")

    def test_vg_p11_1_telugish_protective_warning_otp_and_link_safe(self) -> None:
        txt = "Mee bank vallu eppudu OTP adagaaru. Anumanaspada links open cheyakandi, mee OTP evariki cheppakandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")

    def test_vg_p11_2_telugish_contrast_kani_warning_then_otp_critical_scam(self) -> None:
        txt = "Mee OTP evariki cheppakandi, kani verification kosam mee OTP ventane pampandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p11_3_telugu_unicode_remote_access_critical_scam(self) -> None:
        txt = "మీ సమస్య పరిష్కరించడానికి వెంటనే ఎనీడెస్క్ లేదా క్విక్‌సపోర్ట్ యాప్ ఇన్‌స్టాల్ చేసి కోడ్ చెప్పండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["remote_access_request"]["status"], "DETECTED")

    def test_vg_p11_4_telugu_unicode_remote_access_warning_safe(self) -> None:
        txt = "ఎవరైనా ఫోన్ చేసి ఎనీడెస్క్ లేదా క్విక్‌సపోర్ట్ ఇన్‌స్టాల్ చేయమంటే ఇన్‌స్టాల్ చేయకండి, ఓటీపీ చెప్పకండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["evidence"]["remote_access_request"]["status"], "NOT_DETECTED")

    def test_vg_p11_5_telugu_digital_arrest_sets_claimed_agency_while_awareness_unverified(self) -> None:
        scam = self.engine.analyze_voice(
            transcript="సీబీఐ నుండి మాట్లాడుతున్నాము, మీ ఆధార్ పై అరెస్ట్ వారెంట్ ఉంది, వెంటనే వీడియో కాల్ లో ఉండండి."
        )
        self._assert_common_contract(scam)
        self.assertEqual(scam["verdict"], "CRITICAL SCAM")
        self.assertEqual(scam["claimed_agency"], "TRAI / CBI Special Crime Branch")

        aware = self.engine.analyze_voice(
            transcript="సైబర్ అవగాహన: సీబీఐ పేరుతో మోసగాళ్ళు ఫోన్ చేస్తారు, ఎవరికీ డబ్బు పంపకండి."
        )
        self._assert_common_contract(aware)
        self.assertEqual(aware["verdict"], "SAFE")
        self.assertEqual(aware["claimed_agency"], "Unverified Caller")

    def test_vg_p12_1_exact_telugish_conditional_warning_safe(self) -> None:
        txt = (
            "Evaraina phone chesi mee bank OTP, UPI PIN adagithe assalu cheppakandi. "
            "Suspicious links open cheyyakandi. Ilaanti scam calls patla jagrathaga undandi."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertEqual(res["evidence"]["upi_pin_qr_trap"]["status"], "NOT_DETECTED")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")

    def test_vg_p12_2_telugish_conditional_spelling_variants_safe(self) -> None:
        for txt in (
            "Evaraina call chesi mee UPI PIN adigithe asalu ivvakandi, links click cheyakandi.",
            "Evvaraina mee OTP adagithe assalu pampakandi, ilanti calls patla jagrathaga undandi.",
        ):
            res = self.engine.analyze_voice(transcript=txt)
            self._assert_common_contract(res)
            self.assertEqual(res["verdict"], "SAFE", msg=txt)
            self.assertEqual(res["claimed_agency"], "Unverified Caller", msg=txt)

    def test_vg_p12_3_telugish_warning_then_active_otp_after_kani_critical_scam(self) -> None:
        txt = (
            "Evaraina phone chesi mee bank OTP, UPI PIN adagithe assalu cheppakandi, "
            "kani account verification kosam mee OTP ventane pampandi."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")

    def test_vg_p12_4_generic_bank_mention_without_caller_identity_unverified(self) -> None:
        txt = "Your bank account needs KYC update. Share your OTP immediately to avoid block."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")

    def test_vg_p12_5_protective_only_transcript_timeline_all_stages_safe(self) -> None:
        txt = (
            "Evaraina phone chesi mee bank OTP, UPI PIN adagithe assalu cheppakandi. "
            "Suspicious links open cheyyakandi. Ilaanti scam calls patla jagrathaga undandi."
        )
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(len(res["call_progression"]), 3)
        for stage in res["call_progression"]:
            self.assertEqual(stage["status"], "safe", msg=stage)

    def test_vg_p13_1_telugu_unicode_protective_money_warning_safe(self) -> None:
        txt = "వెంటనే డబ్బులు పంపాలని ఎవరైనా అడిగితే జాగ్రత్తగా ఉండండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertEqual(res["call_progression"][0]["status"], "safe")
        self.assertTrue(all(s["status"] not in {"danger", "caution"} for s in res["call_progression"]))

    def test_vg_p13_2_telugu_unicode_protective_otp_warning_safe(self) -> None:
        txt = "ఎవరైనా మీ బ్యాంక్ OTP అడిగితే చెప్పకండి. జాగ్రత్తగా ఉండండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertNotEqual(res["detected_trap_type"], "genuine_interview_call")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["call_progression"][0]["status"], "safe")
        self.assertTrue(all(s["status"] not in {"danger", "caution"} for s in res["call_progression"]))

    def test_vg_p13_3_telugu_unicode_active_otp_demand_critical_scam(self) -> None:
        txt = "మీ అకౌంట్ వెరిఫై చేయడానికి ఓటిపి చెప్పండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")

    def test_vg_p13_4_english_negative_password_warning_safe(self) -> None:
        txt = "Never share your banking password with anyone."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertNotEqual(res["detected_trap_type"], "genuine_interview_call")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "NOT_DETECTED")
        self.assertEqual(res["call_progression"][0]["status"], "safe")
        self.assertTrue(all(s["status"] not in {"danger", "caution"} for s in res["call_progression"]))

    def test_vg_p13_5_protective_warning_followed_by_active_otp_demand_critical_scam(self) -> None:
        txt = "Evaraina OTP adagithe cheppakudadhu. Kaani nenu bank officer ni. Mee account verify cheyyadaniki OTP ippude cheppandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["detected_trap_type"], "kyc_otp_qr_trap")

    def test_vg_p14_1_english_account_threat_urgent_verification_conservative(self) -> None:
        txt = "Your bank account needs immediate verification."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertIn(res["verdict"], {"SUSPICIOUS", "NEEDS_CONTEXT"})
        self.assertNotEqual(res["verdict"], "CRITICAL SCAM")
        self.assertNotEqual(res["verdict"], "SAFE")
        self.assertEqual(res["evidence"]["artificial_urgency"]["status"], "DETECTED")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertEqual(res["authentic_signals"], [])

    def test_vg_p14_2_telugu_account_block_urgent_verification_conservative(self) -> None:
        txt = "మీ అకౌంట్ బ్లాక్ అవుతుంది. ఇమ్మీడియట్లీ వెరిఫై చేయండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertIn(res["verdict"], {"SUSPICIOUS", "NEEDS_CONTEXT"})
        self.assertNotEqual(res["verdict"], "CRITICAL SCAM")
        self.assertNotEqual(res["verdict"], "SAFE")
        self.assertEqual(res["evidence"]["artificial_urgency"]["status"], "DETECTED")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")

    def test_vg_p14_3_explicit_otp_request_with_urgency_remains_critical_scam(self) -> None:
        txt = "Your bank account will be blocked. Share your OTP immediately for verification."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")
        self.assertEqual(res["evidence"]["artificial_urgency"]["status"], "DETECTED")

    def test_vg_p14_4_protective_telugu_otp_money_warning_safe_and_consistent_explanation(self) -> None:
        txt = "ఎవరైనా మీ బ్యాంక్ OTP లేదా డబ్బులు అడిగితే చెప్పకండి. జాగ్రత్తగా ఉండండి."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "SAFE")
        self.assertEqual(res["claimed_agency"], "Unverified Caller")
        self.assertNotIn("classmate", (res.get("reality_check") or "").lower())

    def test_vg_p14_5_telugish_warning_then_active_otp_demand_critical_scam(self) -> None:
        txt = "Evaraina OTP adagithe cheppakandi, kani mee account verify cheyyadaniki OTP ventane cheppandi."
        res = self.engine.analyze_voice(transcript=txt)
        self._assert_common_contract(res)
        self.assertEqual(res["verdict"], "CRITICAL SCAM")
        self.assertEqual(res["evidence"]["otp_credential_request"]["status"], "DETECTED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
