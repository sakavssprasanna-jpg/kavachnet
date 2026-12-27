"""Data-Driven Full Matter + Embedded URL Scam ML Classifier, Structured Evidence Engine & Continuous Training."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engines.url_engine import UrlEntropyEngine
from engines.url_reputation_engine import (
    build_destination_preview,
    build_url_matter_recommendations,
    invalidate_live_url_metadata,
    url_reputation_client,
)

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BACKEND_DIR / "data" / "url_matter_dataset.json"
HELDOUT_EVAL_PATH = BACKEND_DIR / "data" / "url_matter_heldout_eval.json"
MODEL_DIR = BACKEND_DIR / "models"
MODEL_PATH = MODEL_DIR / "url_matter_model.joblib"
METRICS_PATH = MODEL_DIR / "url_matter_metrics.json"

URL_EXTRACT_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\]\)]+", re.IGNORECASE
)

SCAM_TRAP_TYPES = (
    "paid_course_certificate_trap",
    "fake_job_internship_trap",
    "lookalike_redirect_phishing",
    "otp_credential_scam",
    "qr_otp_payment_trap",
)

SHORTENER_DOMAINS = frozenset(
    {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "is.gd", "rebrand.ly", "goo.gl", "rb.gy", "shorturl.at"}
)

_SENSITIVE_ITEM_PATTERN = (
    r"(?:(?:banking|bank|online|net\s*banking|login|account|profile|uan|security|atm|upi|6-digit|4-digit|sms|aadhaar|verification|sensitive|these)\s+)?"
    r"(?:credentials?|login\s+details|account\s+details|sensitive\s+details|details|"
    r"passwords?|passcodes?|m-?pins?|upi\s*pins?|atm\s*pins?|pins?|cvv|one[- ]time\s*passwords?|otps?|card\s+numbers?|customer\s+ids?)"
)

_SENSITIVE_CORE_NO_GENERIC_DETAILS = (
    r"(?:(?:banking|bank|online|net\s*banking|login|account|profile|uan|security|atm|upi|6-digit|4-digit|sms|aadhaar|verification)\s+)?"
    r"(?:credentials?|login\s+details|account\s+details|sensitive\s+details|"
    r"passwords?|passcodes?|m-?pins?|upi\s*pins?|atm\s*pins?|cvv|one[- ]time\s*passwords?|otps?|card\s+numbers?|customer\s+ids?)"
)

_ITEM_LIST_SEP = r"(?:\s*,\s*(?:or|and)\s+|\s*,\s*|\s+(?:or|and)\s+)"

_SAFETY_WARNING_RE = re.compile(
    rf"(?:"
    rf"(?:[a-z]+\s+){{0,3}}?(?:will\s+)?never\s+(?:ask|asks|call|calls|text|texts|request|requests|tell|tells|email|emails|sms|message)(?:\s+asking)?(?:\s+you)?(?:\s+to\s+(?:disclose|share|provide|give|send|enter|reveal|submit))?(?:\s+for)?\s+(?:your\s+)?{_SENSITIVE_ITEM_PATTERN}(?:{_ITEM_LIST_SEP}(?:your\s+)?{_SENSITIVE_ITEM_PATTERN})*|"
    rf"(?:never(?:\s+ever)?|do\s+not|don't|must\s+not|should\s+not)\s+(?:share|disclose|reveal|give|provide|send|tell|forward|read\s+out|enter|submit|type)\s+(?:it|this|(?:your\s+)?{_SENSITIVE_ITEM_PATTERN}(?:{_ITEM_LIST_SEP}(?:your\s+)?{_SENSITIVE_ITEM_PATTERN})*)(?:\s+with\s+anyone)?|"
    rf"keep\s+(?:your\s+)?{_SENSITIVE_ITEM_PATTERN}(?:{_ITEM_LIST_SEP}(?:your\s+)?{_SENSITIVE_ITEM_PATTERN})*\s+(?:confidential|secret|private|safe)|"
    rf"(?:do\s+not|don't|never)\s+(?:enter|use)\s+(?:your\s+)?(?:upi\s*pin|pin)\s+to\s+(?:receive|claim)|"
    rf"(?:if\s+anyone\s+asks(?:\s+you)?(?:\s+to\s+(?:share|disclose|provide|give|send|tell))?(?:\s+for)?|beware\s+of\s+(?:anyone|calls?|messages?)\s+asking\s+for)\s+(?:your\s+)?{_SENSITIVE_ITEM_PATTERN}(?:{_ITEM_LIST_SEP}(?:your\s+)?{_SENSITIVE_ITEM_PATTERN})*"
    rf")",
    re.IGNORECASE,
)

_REQUEST_MODIFIERS = (
    r"(?:(?:all|any|the|your|my|our|current|latest|new|registered|exact|active|valid|secret|personal)\s+)*"
)

_REQUEST_VERB_PATTERN = (
    r"(?:"
    r"asked(?:\s+(?:me|us|you))?\s+(?:to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose|confirm)|for)|"
    r"asking(?:\s+(?:me|us|you))?\s+(?:to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose)|for)|"
    r"(?:told|instructed|forced|pressured|wanted)\s+(?:me|us|you)\s+to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose)|"
    r"demanded(?:\s+(?:my|your|our|the))?|"
    r"requires?(?:\s+your)?|"
    r"reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text|alert|notice)|back|here))?\s+with|"
    r"respond(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text)|back|here))?\s+with|"
    r"provide|share|give|send(?:\s+(?:us|me|back))?|forward|tell(?:\s+me|\s+us)?|read\s+out|enter|submit|confirm|verify|update|type|disclose|re-?enter"
    r")"
)

_ACTIVE_CRED_REQUEST_RE = re.compile(
    rf"\b{_REQUEST_VERB_PATTERN}\s+{_REQUEST_MODIFIERS}{_SENSITIVE_CORE_NO_GENERIC_DETAILS}(?:{_ITEM_LIST_SEP}{_REQUEST_MODIFIERS}{_SENSITIVE_CORE_NO_GENERIC_DETAILS})*",
    re.IGNORECASE,
)

_AMBIGUOUS_SENSITIVE_TERM_RE = re.compile(
    rf"\b{_SENSITIVE_CORE_NO_GENERIC_DETAILS}\b",
    re.IGNORECASE,
)

# Informational banking phrases (kept strictly separate from safety_warning)
_TRANSACTIONAL_BANK_RE = re.compile(
    r"(?:"
    r"credited\s+to\s+your|"
    r"(?:available|avl|clear)\s*bal(?:ance)?\s*[:\-]?\s*(?:inr|rs\.?|₹)|"
    r"thank\s+you\s+for\s+banking(?:\s+with\s+us)?|"
    r"passbook\s+e-statement\s+downloaded|"
    r"monthly\s+(?:bank\s+account\s+|credit\s+card\s+)?statement|"
    r"navigate\s+to\s+the\s+statements?\s+section|"
    r"official\s+mobile\s+app(?:lication)?"
    r")",
    re.IGNORECASE,
)

_SUSPENSION_PATTERNS = (
    r"\b(?:account|card|sim|service)\s+(?:will\s+be\s+|has\s+been\s+|is\s+)?(?:suspended|blocked|frozen|deactivated|closed|terminated)\b",
    r"\bpermanent\s+(?:account\s+)?closure\b",
    r"\baccount\s+closure\b",
    r"\bincomplete\s+kyc(?:\s+verification)?\b",
    r"\bavoid\s+(?:permanent\s+)?(?:account\s+)?(?:block|deactivation|closure|suspension)\b",
    r"\bsuspended\b",
    r"\bblocked\b",
    r"\bfrozen\b",
)

_URGENCY_PATTERNS = (
    r"\bverify\s+your\s+account(?:\s+immediately)?\b",
    r"\busing\s+the\s+link\s+below\b",
    r"\burgent(?:ly)?\b",
    r"\bimmediately\b",
    r"\bright\s+now\b",
    r"\bright\s+away\b",
    r"\btoday\b",
    r"\btonight\b",
    r"\bwithin\s+\d+\s*(?:minutes?|mins?|hours?|hrs?)\b",
    r"\blast\s+(?:warning|chance)\b",
    r"\bfinal\s+warning\b",
)

_PAYMENT_DEMAND_PATTERNS = (
    r"\b(?:verification|processing|kyc|registration|certificate|training|onboarding|exam|portal|kit|security|activation|penalty|nominal|token)\s+(?:fee|deposit|charge|amount)s?\b",
    r"\b(?:pay|transfer|send|deposit|remit)(?:\s+(?:an?\s+)?(?:amount|fee|sum|total)(?:\s+of)?)?\s+(?:rs\.?|inr|₹)\s*\d+(?:[.,]\d+)?",
    r"\b(?:rs\.?|inr|₹)\s*\d+(?:[.,]\d+)?\s+(?:verification|processing|kyc|registration|penalty|deposit|fee|charge)\b",
)

_OTHER_COERCION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:qr\s*code|scan\s+(?:this\s+)?qr|collect\s+request|approve\s+(?:the\s+)?collect)\b", "qr_collect"),
    (r"\b(?:anydesk|teamviewer|quicksupport|rustdesk)\b", "remote_access"),
    (r"\b(?:whatsapp\s+group|telegram\s+group|add\s+\d+(?:\s*-\s*\d+)?\s+friends|without\s+interview)\b", "group_or_no_interview"),
    (r"\.apk\b", "apk_file"),
    (r"\b(?:cashback|lottery|reward\s+won|prize)\b", "reward_bait"),
    (r"\bdigital\s+arrest\b|\bnon-bailable\s+warrant\b", "extortion"),
]

_BRAND_MENTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\bsbi\b|\bstate\s+bank\b|\byono\b", "SBI / YONO"),
    (r"\bhdfc\b", "HDFC Bank"),
    (r"\bicici\b", "ICICI Bank"),
    (r"\baxis\s+bank\b", "Axis Bank"),
    (r"\bpnb\b", "PNB"),
    (r"\bkotak\b", "Kotak Bank"),
    (r"\brbi\b", "RBI"),
    (r"\btrai\b", "TRAI"),
    (r"\bcbi\b", "CBI"),
    (r"\bepfo\b", "EPFO"),
    (r"\bindia\s*post\b", "IndiaPost"),
    (r"\buidai\b|\baadhaar\b", "UIDAI / Aadhaar"),
    (r"\bincome\s+tax\b", "Income Tax"),
]

_SHARED_URL_ENGINE = UrlEntropyEngine(whois_timeout_sec=0.8, enable_whois=True)


def extract_embedded_urls(text: str) -> List[str]:
    """Extracts normalized embedded URLs (http://, https://, www.) preserving order."""
    if not text:
        return []
    seen = set()
    urls: List[str] = []
    for raw in URL_EXTRACT_REGEX.findall(text):
        cleaned = raw.rstrip(".,;:!?)\"'")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def normalize_matter_payload(text: str, extra_url: str = "") -> str:
    """Combines pasted matter and optional standalone URL cleanly without duplicates."""
    clean_text = " ".join((text or "").split())
    clean_url = " ".join((extra_url or "").split())
    if clean_url and clean_url not in clean_text:
        combined = f"{clean_text} {clean_url}".strip()
    else:
        combined = clean_text or clean_url
    return combined


def _normalize_label(raw: Any) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, (int, float)):
        return 1 if int(raw) == 1 else 0
    s = str(raw or "").strip().lower()
    if s in {"1", "scam", "scam_trap", "trap", "fake", "phishing", "malicious"}:
        return 1
    return 0


def _verdict_from_probability(prob: float) -> str:
    if prob >= 0.65:
        return "SCAM_TRAP"
    if prob >= 0.38:
        return "SUSPICIOUS"
    return "SAFE"


def _load_dataset_rows(path: Path = DATA_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    return [r for r in rows if str(r.get("text", "")).strip()]


def build_url_matter_pipeline() -> Any:
    """Builds scikit-learn word+char TF-IDF + calibrated LogisticRegression pipeline."""
    from sklearn.calibration import CalibratedClassifierCV  # type: ignore
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.pipeline import FeatureUnion, Pipeline  # type: ignore

    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                    token_pattern=r"(?u)\b[\w\-./:]+\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
        ]
    )
    base_lr = LogisticRegression(
        C=3.0,
        max_iter=1500,
        class_weight="balanced",
        random_state=42,
    )
    clf = CalibratedClassifierCV(base_lr, method="sigmoid", cv=5)
    return Pipeline([("features", features), ("classifier", clf)])


def _extract_global_learned_features(
    pipeline: Any, top_k: int = 8
) -> Dict[str, List[Dict[str, Any]]]:
    """Extracts top learned word n-grams for scam (positive) and safe (negative) classes."""
    try:
        import numpy as np  # type: ignore

        features = pipeline.named_steps["features"]
        clf = pipeline.named_steps["classifier"]
        word_vec = features.transformer_list[0][1]
        word_names = word_vec.get_feature_names_out()

        if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
            coefs_list = [
                cc.estimator.coef_[0][: len(word_names)]
                for cc in clf.calibrated_classifiers_
                if hasattr(cc.estimator, "coef_")
            ]
            if not coefs_list:
                return {"scam_tokens": [], "safe_tokens": []}
            word_coefs = np.mean(coefs_list, axis=0)
        elif hasattr(clf, "coef_"):
            word_coefs = clf.coef_[0][: len(word_names)]
        else:
            return {"scam_tokens": [], "safe_tokens": []}

        top_pos_idx = np.argsort(word_coefs)[::-1]
        top_neg_idx = np.argsort(word_coefs)

        scam_tokens: List[Dict[str, Any]] = []
        for idx in top_pos_idx:
            tok = str(word_names[idx]).strip()
            w = float(word_coefs[idx])
            if len(tok) >= 2 and w > 0:
                scam_tokens.append({"token": tok, "weight": round(w, 3)})
            if len(scam_tokens) >= top_k:
                break

        safe_tokens: List[Dict[str, Any]] = []
        for idx in top_neg_idx:
            tok = str(word_names[idx]).strip()
            w = float(word_coefs[idx])
            if len(tok) >= 2 and w < 0:
                safe_tokens.append({"token": tok, "weight": round(abs(w), 3)})
            if len(safe_tokens) >= top_k:
                break

        return {"scam_tokens": scam_tokens, "safe_tokens": safe_tokens}
    except Exception:
        return {"scam_tokens": [], "safe_tokens": []}


def _collect_recent_samples(
    rows: List[Dict[str, Any]], limit: int = 6
) -> List[Dict[str, Any]]:
    """Returns recent user-contributed and dataset entries for Training Proof display."""
    user_rows = [r for r in reversed(rows) if str(r.get("source", "seed")) == "user_feedback"]
    seed_rows = [r for r in reversed(rows) if str(r.get("source", "seed")) != "user_feedback"]
    picked = (user_rows + seed_rows)[:limit]
    return [
        {
            "text": str(r.get("text", "")).strip(),
            "label": _normalize_label(r.get("label")),
            "trap_type": str(r.get("trap_type") or "unknown"),
            "source": str(r.get("source") or "seed"),
        }
        for r in picked
    ]


def _compute_classification_stats(
    y_true: List[int], y_prob: List[float], threshold: float = 0.5
) -> Dict[str, Any]:
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y_pred = [1 if float(p) >= threshold else 0 for p in y_prob]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = round(fp / float(fp + tn), 4) if (fp + tn) > 0 else 0.0
    brier = round(float(brier_score_loss(y_true, y_prob)), 4) if y_true else 0.0

    bins: List[Dict[str, Any]] = []
    for name, lo, hi in (("low (<0.35)", 0.0, 0.35), ("mid (0.35-0.65)", 0.35, 0.65), ("high (>=0.65)", 0.65, 1.01)):
        idxs = [i for i, p in enumerate(y_prob) if lo <= float(p) < hi]
        if idxs:
            avg_p = round(sum(float(y_prob[i]) for i in idxs) / len(idxs), 4)
            emp_rate = round(sum(y_true[i] for i in idxs) / len(idxs), 4)
            bins.append({"bin": name, "count": len(idxs), "mean_pred_prob": avg_p, "empirical_scam_rate": emp_rate})

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": fpr,
        "brier_score": brier,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "calibration_bins": bins,
    }


def evaluate_url_matter_on_heldout(
    pipeline: Any,
    train_texts: List[str],
    heldout_path: Path = HELDOUT_EVAL_PATH,
) -> Optional[Dict[str, Any]]:
    """Evaluates unmodified trained ML pipeline against separate held-out benchmark & checks leakage."""
    rows = _load_dataset_rows(heldout_path)
    if not rows:
        return None

    train_set = {normalize_matter_payload(t).lower() for t in train_texts}
    eval_texts = [normalize_matter_payload(str(r["text"])) for r in rows]
    eval_labels = [_normalize_label(r["label"]) for r in rows]
    overlap = sum(1 for t in eval_texts if t.lower() in train_set)

    probs = [float(p) for p in pipeline.predict_proba(eval_texts)[:, 1]]
    stats = _compute_classification_stats(eval_labels, probs, threshold=0.5)
    return {
        **stats,
        "total_samples": len(rows),
        "scam_samples": sum(eval_labels),
        "safe_samples": len(eval_labels) - sum(eval_labels),
        "leakage_overlap_count": overlap,
    }


def train_and_save_url_matter_model() -> Dict[str, Any]:
    """Trains strictly on url_matter_dataset.json and persists model + CV + held-out metrics."""
    import joblib  # type: ignore
    from sklearn.model_selection import StratifiedKFold, cross_val_predict  # type: ignore

    rows = _load_dataset_rows(DATA_PATH)
    if len(rows) < 10:
        raise ValueError(
            "Need at least 10 labeled samples in url_matter_dataset.json."
        )

    texts = [normalize_matter_payload(str(r["text"])) for r in rows]
    labels = [_normalize_label(r["label"]) for r in rows]
    trap_types = [
        str(r.get("trap_type") or ("safe_official_resource" if lbl == 0 else "lookalike_redirect_phishing"))
        for r, lbl in zip(rows, labels)
    ]
    user_trained_samples = sum(
        1 for r in rows if str(r.get("source", "seed")) == "user_feedback"
    )
    scam_samples = sum(labels)
    safe_samples = len(labels) - scam_samples
    unique_count = len({t.lower() for t in texts})

    pipeline = build_url_matter_pipeline()
    n_splits = min(5, scam_samples, safe_samples)
    if n_splits >= 3:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_probs = [
            float(p)
            for p in cross_val_predict(
                pipeline, texts, labels, cv=cv, method="predict_proba"
            )[:, 1]
        ]
        cv_stats = _compute_classification_stats(labels, oof_probs, threshold=0.5)
    else:
        pipeline.fit(texts, labels)
        fit_probs = [float(p) for p in pipeline.predict_proba(texts)[:, 1]]
        cv_stats = _compute_classification_stats(labels, fit_probs, threshold=0.5)

    pipeline.fit(texts, labels)
    heldout_metrics = evaluate_url_matter_on_heldout(pipeline, texts)

    features_step = pipeline.named_steps["features"]
    scam_indices = [i for i, lbl in enumerate(labels) if lbl == 1]
    scam_texts = [texts[i] for i in scam_indices]
    scam_trap_labels = [trap_types[i] for i in scam_indices]
    scam_archetype_matrix = (
        features_step.transform(scam_texts) if scam_texts else None
    )

    top_learned_features = _extract_global_learned_features(pipeline, top_k=8)
    recent_trained_samples = _collect_recent_samples(rows, limit=6)

    prev_revision = 0
    if METRICS_PATH.exists():
        try:
            with METRICS_PATH.open("r", encoding="utf-8") as prev_f:
                prev_meta = json.load(prev_f)
                prev_revision = int(prev_meta.get("model_revision") or 0)
        except Exception:
            prev_revision = 0
    model_revision = prev_revision + 1
    dataset_digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:8]
    model_version = f"url-matter-ml-v3.r{model_revision}-{dataset_digest}"

    metrics: Dict[str, Any] = {
        "model_version": model_version,
        "model_revision": model_revision,
        "ml_model_mode": "featureunion-tfidf-calibrated-logreg+context-url",
        "accuracy": cv_stats["accuracy"],
        "precision": cv_stats["precision"],
        "recall": cv_stats["recall"],
        "f1": cv_stats["f1"],
        "false_positive_rate": cv_stats["false_positive_rate"],
        "brier_score": cv_stats["brier_score"],
        "confusion_matrix": cv_stats["confusion_matrix"],
        "calibration_bins": cv_stats["calibration_bins"],
        "total_samples": len(rows),
        "unique_samples": unique_count,
        "duplicate_count": len(rows) - unique_count,
        "scam_samples": scam_samples,
        "safe_samples": safe_samples,
        "class_balance_ratio": round(scam_samples / float(max(1, len(rows))), 4),
        "user_trained_samples": user_trained_samples,
        "heldout_evaluation": heldout_metrics,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "top_learned_features": top_learned_features,
        "recent_trained_samples": recent_trained_samples,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "scam_trap_labels": scam_trap_labels,
        "scam_archetype_matrix": scam_archetype_matrix,
        "metrics": metrics,
    }
    tmp_model = MODEL_PATH.with_name(f"{MODEL_PATH.name}.{os.getpid()}.tmp")
    tmp_metrics = METRICS_PATH.with_name(f"{METRICS_PATH.name}.{os.getpid()}.tmp")
    joblib.dump(artifact, tmp_model)

    def _safe_replace(src: Path, dst: Path) -> None:
        last_exc: Optional[Exception] = None
        for attempt in range(5):
            try:
                os.replace(src, dst)
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.05 * (attempt + 1))
        try:
            shutil.copy2(src, dst)
            src.unlink(missing_ok=True)
        except Exception:
            if last_exc:
                raise last_exc
            raise

    _safe_replace(tmp_model, MODEL_PATH)
    with tmp_metrics.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    _safe_replace(tmp_metrics, METRICS_PATH)

    return metrics


def _find_exact_matches(text: str, patterns: Tuple[str, ...]) -> List[str]:
    found: List[str] = []
    seen = set()
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            s = " ".join(m.group(0).split()).strip()
            s_low = s.lower()
            # Skip shorter redundant substrings if a richer phrase already contains them
            if s and s_low not in seen and not any(s_low in prev.lower() for prev in found):
                seen.add(s_low)
                found.append(s)
    return found


def _analyze_credential_intent(text_without_urls: str) -> Dict[str, Any]:
    """Context-aware clause analyzer separating requests, safety warnings, and ambiguous mentions."""
    clauses = [
        c.strip()
        for c in re.split(r"(?<=[.!?])\s+|\n+|;", text_without_urls)
        if c.strip()
    ]
    safety_warning_phrases: List[str] = []
    cred_hits: List[str] = []
    otp_hits: List[str] = []
    upi_pin_hits: List[str] = []
    ambiguous_cred_mentions: List[str] = []
    ambiguous_otp_mentions: List[str] = []
    ambiguous_upi_pin_mentions: List[str] = []

    def _add_unique(target: List[str], val: str) -> None:
        clean = " ".join(val.split()).strip(" .,:;")
        low = clean.lower()
        if clean and low not in {x.lower() for x in target}:
            target.append(clean)

    for clause in clauses:
        # Step 1: Identify and remove genuine safety-warning / prohibition spans in this clause
        warn_matches = [m.group(0) for m in _SAFETY_WARNING_RE.finditer(clause)]
        for wm in warn_matches:
            _add_unique(safety_warning_phrases, wm)
        residual = _SAFETY_WARNING_RE.sub(" ", clause).strip()
        if not residual or not _AMBIGUOUS_SENSITIVE_TERM_RE.search(residual):
            continue

        # Step 2: Detect active solicitation / direct or reported request verbs on residual text
        req_matches = [m.group(0) for m in _ACTIVE_CRED_REQUEST_RE.finditer(residual)]
        for rm in req_matches:
            rm_low = rm.lower()
            has_otp = bool(re.search(r"\b(?:otp|one[- ]time\s*password)\b", rm_low))
            has_upi = bool(re.search(r"\bupi\s*pin\b", rm_low))
            has_other_cred = bool(
                re.search(
                    r"\b(?:credentials?|login\s+details|account\s+details|sensitive\s+details|passwords?|passcodes?|m-?pins?|atm\s*pins?|cvv|card\s+numbers?|customer\s+ids?)\b",
                    rm_low,
                )
            )
            if has_otp:
                _add_unique(otp_hits, rm)
                _add_unique(cred_hits, rm)
            if has_upi:
                _add_unique(upi_pin_hits, rm)
                _add_unique(cred_hits, rm)
            if has_other_cred or (not has_otp and not has_upi):
                _add_unique(cred_hits, rm)

        # Step 3: Anything sensitive remaining without request or warning intent -> AMBIGUOUS (UNKNOWN)
        after_req = _ACTIVE_CRED_REQUEST_RE.sub(" ", residual)
        for m in _AMBIGUOUS_SENSITIVE_TERM_RE.finditer(after_req):
            term = m.group(0).strip()
            t_low = term.lower()
            if re.search(r"\b(?:otp|one[- ]time\s*password)\b", t_low):
                _add_unique(ambiguous_otp_mentions, term)
                _add_unique(ambiguous_cred_mentions, term)
            elif re.search(r"\bupi\s*pin\b", t_low):
                _add_unique(ambiguous_upi_pin_mentions, term)
                _add_unique(ambiguous_cred_mentions, term)
            else:
                _add_unique(ambiguous_cred_mentions, term)

    return {
        "has_safety_warning": bool(safety_warning_phrases),
        "safety_warning_phrases": safety_warning_phrases,
        "cred_hits": cred_hits,
        "otp_hits": otp_hits,
        "upi_pin_hits": upi_pin_hits,
        "ambiguous_cred_mentions": ambiguous_cred_mentions,
        "ambiguous_otp_mentions": ambiguous_otp_mentions,
        "ambiguous_upi_pin_mentions": ambiguous_upi_pin_mentions,
    }


def _extract_input_evidence(
    text: str, url_meta: Dict[str, Any]
) -> Dict[str, Any]:
    """Extracts ONLY verbatim phrases, URL structures & reputation facts actually present."""
    clean_text = text or ""
    non_url_text = URL_EXTRACT_REGEX.sub(" ", clean_text)
    non_url_words = [w for w in re.split(r"\s+", non_url_text.strip()) if w]
    is_url_only = bool(url_meta.get("urls_analyzed")) and len(non_url_words) <= 4

    transactional_phrases = _find_exact_matches(
        clean_text, (_TRANSACTIONAL_BANK_RE.pattern,)
    )
    text_without_urls = URL_EXTRACT_REGEX.sub(" ", clean_text)

    if is_url_only:
        intent = {
            "has_safety_warning": False,
            "safety_warning_phrases": [],
            "cred_hits": [],
            "otp_hits": [],
            "upi_pin_hits": [],
            "ambiguous_cred_mentions": [],
            "ambiguous_otp_mentions": [],
            "ambiguous_upi_pin_mentions": [],
        }
        suspension_hits: List[str] = []
        urgency_hits: List[str] = []
        payment_hits: List[str] = []
    else:
        intent = _analyze_credential_intent(text_without_urls)
        suspension_hits = _find_exact_matches(text_without_urls, _SUSPENSION_PATTERNS)
        urgency_hits = _find_exact_matches(text_without_urls, _URGENCY_PATTERNS)
        payment_hits = _find_exact_matches(text_without_urls, _PAYMENT_DEMAND_PATTERNS)

    special_hits: Dict[str, List[str]] = {}
    for pat, kind in _OTHER_COERCION_PATTERNS:
        matches = _find_exact_matches(text_without_urls, (pat,))
        if matches:
            special_hits[kind] = matches

    # Standalone "today" / "tonight" is informational unless paired with explicit threat/cred/OTP/PIN/payment signals
    if urgency_hits and not (
        intent["cred_hits"]
        or intent["otp_hits"]
        or intent["upi_pin_hits"]
        or suspension_hits
        or payment_hits
        or special_hits
    ):
        urgency_hits = [
            u for u in urgency_hits if u.strip().lower() not in {"today", "tonight"}
        ]

    brand_hits: List[str] = []
    for pat, brand_label in _BRAND_MENTION_PATTERNS:
        if re.search(pat, text_without_urls, flags=re.IGNORECASE):
            brand_hits.append(brand_label)

    url_analyses: List[Dict[str, Any]] = list(url_meta.get("urls_analyzed", []))
    shortener_urls = []
    for item in url_analyses:
        host = str(item.get("hostname", "")).lower()
        if any(host == s or host.endswith(f".{s}") for s in SHORTENER_DOMAINS):
            shortener_urls.append(str(item.get("url", "")))

    return {
        "is_url_only": is_url_only,
        "non_url_word_count": len(non_url_words),
        "has_safety_warning": intent["has_safety_warning"],
        "safety_warning_phrases": intent["safety_warning_phrases"],
        "transactional_phrases": transactional_phrases,
        "cred_hits": intent["cred_hits"],
        "otp_hits": intent["otp_hits"],
        "upi_pin_hits": intent["upi_pin_hits"],
        "ambiguous_cred_mentions": intent["ambiguous_cred_mentions"],
        "ambiguous_otp_mentions": intent["ambiguous_otp_mentions"],
        "ambiguous_upi_pin_mentions": intent["ambiguous_upi_pin_mentions"],
        "suspension_hits": suspension_hits,
        "urgency_hits": urgency_hits,
        "payment_hits": payment_hits,
        "special_hits": special_hits,
        "brand_hits": brand_hits,
        "shortener_urls": shortener_urls,
        "url_analyses": url_analyses,
    }


def _dedup_text_lines(lines: List[str]) -> List[str]:
    """Removes duplicate evidence/note lines preserving order (case/whitespace normalized)."""
    seen = set()
    out: List[str] = []
    for raw in lines:
        clean = " ".join(str(raw or "").split()).strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(str(raw).strip())
    return out


_ROLE_SUFFIX_RE = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9/&+ -]{1,42}\b(?:Intern(?:ship)?|Engineer|Developer|Analyst|Scientist|Trainee|Associate|Specialist|Manager|Consultant|Architect|Designer))\b",
    re.IGNORECASE,
)
_EXPLICIT_HIRING_ROLE_RE = re.compile(
    r"(?:is\s+hiring(?:\s+for)?|hiring\s+for|opening\s+for|role\s*[:\-]|position\s*[:\-])\s+([A-Za-z0-9][A-Za-z0-9/&+ -]{2,55}?)(?=\s*(?:\(|\[|\||,|!|\.|batches?\b|eligible\b|apply\b|http|https|$))",
    re.IGNORECASE,
)
_COMPANY_HIRING_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9&.-]{1,28}(?:\s+[A-Z][A-Za-z0-9&.-]{1,18})?)\s+(?:is\s+hiring|hiring\s+for|careers?\s+opening|internship\s+opening)\b"
)
_COMPANY_FIELD_RE = re.compile(
    r"(?:company|organization|employer)\s*[:\-]\s*([A-Za-z0-9 &.-]{2,36})",
    re.IGNORECASE,
)
_BATCH_LINE_RE = re.compile(
    r"(?:batch(?:es)?|graduating\s+batch|eligible\s+batch(?:es)?|class\s+of)\s*[:\-]?\s*([0-9]{4}(?:\s*[/,&-]\s*[0-9]{4})*)",
    re.IGNORECASE,
)
_BATCH_BEFORE_WORD_RE = re.compile(
    r"\b((?:20[2-3][0-9])(?:\s*[/,&-]\s*20[2-3][0-9])*)\s+batch(?:es)?\b",
    re.IGNORECASE,
)
_ATS_HOST_GENERIC_SUBDOMAINS = frozenset(
    {"www", "jobs", "careers", "apply", "wd1", "wd2", "wd3", "wd5", "myworkdayjobs"}
)
_KNOWN_BRAND_CASE = {
    "paypal": "PayPal",
    "ibm": "IBM",
    "tcs": "TCS",
    "sbi": "SBI",
    "aws": "AWS",
    "philips": "Philips",
    "jpmorgan": "JPMorgan",
    "goldman": "Goldman Sachs",
}


def _extract_ats_company_name(text: str, url_results: List[Dict[str, Any]]) -> str:
    non_url = URL_EXTRACT_REGEX.sub(" ", text or "")
    m_field = _COMPANY_FIELD_RE.search(non_url)
    if m_field:
        return " ".join(m_field.group(1).split()).strip(" .,:;")
    m_hire = _COMPANY_HIRING_RE.search(non_url)
    if m_hire:
        cand = " ".join(m_hire.group(1).split()).strip(" .,:;")
        if cand.lower() not in {"we", "company", "team", "hiring", "role"}:
            return cand
    for item in url_results:
        preview = item.get("destination_preview") or {}
        if preview.get("category") == "OFFICIAL_JOB_PORTAL" or item.get("reputation") == "ATS_HOSTED_PORTAL":
            host = str(item.get("hostname") or "").lower()
            parts = [p for p in host.split(".") if p and p not in _ATS_HOST_GENERIC_SUBDOMAINS]
            if parts and len(parts) >= 3:
                sub = parts[0].replace("-", " ").strip()
                return _KNOWN_BRAND_CASE.get(sub.lower(), sub.title())
    return "the hiring organization"


def _clean_role_candidate(role: str) -> str:
    cleaned = " ".join((role or "").split()).strip(" .,:;-|")
    for prefix in ("hiring for ", "opening for ", "apply for ", "role "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    cleaned = re.sub(
        r"(?:\s*[-:|,/]?\s*(?:20[2-3][0-9]|batch(?:es)?|eligible))+\s*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,:;-|")
    return cleaned


def _extract_ats_role_name(text: str, url_results: List[Dict[str, Any]]) -> str:
    non_url = " ".join(URL_EXTRACT_REGEX.sub(" ", text or "").split())
    m_exp = _EXPLICIT_HIRING_ROLE_RE.search(non_url)
    if m_exp:
        cand = _clean_role_candidate(m_exp.group(1))
        if 3 <= len(cand) <= 60:
            return cand
    m_role = _ROLE_SUFFIX_RE.search(non_url)
    if m_role:
        cand = _clean_role_candidate(m_role.group(1))
        if 3 <= len(cand) <= 60:
            return cand
    for item in url_results:
        url_str = str(item.get("url") or "")
        if "job" in url_str.lower() or "career" in url_str.lower():
            seg = url_str.rstrip("/").split("/")[-1].split("?")[0]
            seg = re.sub(r"[_-]?\d{3,}$", "", seg).replace("-", " ").replace("_", " ").strip()
            seg = _clean_role_candidate(seg)
            if seg and not seg.isdigit() and len(seg) >= 4:
                return seg.title() if seg.islower() else seg
    return "job/internship role"


def _extract_ats_batches(text: str) -> str:
    non_url = URL_EXTRACT_REGEX.sub(" ", text or "")
    for pat in (_BATCH_LINE_RE, _BATCH_BEFORE_WORD_RE):
        m = pat.search(non_url)
        if m:
            years = re.findall(r"20[2-3][0-9]", m.group(1))
            if years:
                deduped = list(dict.fromkeys(years))
                return " / ".join(deduped)
    return ""


def _build_ats_job_summary(text: str, url_results: List[Dict[str, Any]]) -> str:
    company = _extract_ats_company_name(text, url_results)
    role = _extract_ats_role_name(text, url_results)
    if company != "the hiring organization" and role.lower().startswith(f"{company.lower()} "):
        trimmed_role = role[len(company) :].strip(" -:|")
        if len(trimmed_role) >= 3:
            role = trimmed_role
    batches = _extract_ats_batches(text)
    batch_part = f" (batches: {batches})" if batches else ""
    return (
        f"Internship/job share for {role} at {company}{batch_part} with an official ATS portal link; "
        "verify job ID on the careers page."
    )


def _build_structured_evidence(
    url_classification: str,
    trap_type: str,
    ev: Dict[str, Any],
    score_alignment_note: str = "",
) -> Dict[str, Any]:
    """Builds typed evidence items (`DETECTED` / `NOT_DETECTED` / `UNKNOWN`) & positive-only explanation."""
    evidence_map: Dict[str, Dict[str, Any]] = {}
    evidence_items: List[Dict[str, Any]] = []
    highlighted_phrases: List[str] = []

    def _add_highlight(phrase: str) -> None:
        p = phrase.strip()
        if p and p.lower() not in {x.lower() for x in highlighted_phrases}:
            highlighted_phrases.append(p)

    def _register(key: str, indicator: str, status: str, evidence: str, explanation: str) -> None:
        item = {
            "indicator": indicator,
            "status": status,
            "evidence": evidence,
            "explanation": explanation,
        }
        evidence_map[key] = item
        evidence_items.append(item)

    # 1. Credential request (DETECTED / NOT_DETECTED / UNKNOWN)
    if ev["cred_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["cred_hits"][:4])
        _register(
            "credential_request",
            "Credential request",
            "DETECTED",
            quoted,
            "Message explicitly asks the user to provide or disclose credentials/authentication secrets.",
        )
        for h in ev["cred_hits"][:4]:
            _add_highlight(h)
    elif ev.get("ambiguous_cred_mentions"):
        quoted = ", ".join(f'"{h}"' for h in ev["ambiguous_cred_mentions"][:3])
        _register(
            "credential_request",
            "Credential request",
            "UNKNOWN",
            f"Ambiguous mention without request or safety-warning intent: {quoted}",
            "Credential term appeared in neutral or unclear context; intent could not be confirmed as a request.",
        )
    else:
        _register(
            "credential_request",
            "Credential request",
            "NOT_DETECTED",
            "No explicit banking credential or password request found.",
            "No password, MPIN, CVV, or credential submission ask was detected.",
        )

    # 2. OTP request (DETECTED / NOT_DETECTED / UNKNOWN)
    if ev["otp_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["otp_hits"][:3])
        _register(
            "otp_request",
            "OTP request",
            "DETECTED",
            quoted,
            "Message requests sharing or submitting a one-time password (OTP).",
        )
        for h in ev["otp_hits"][:3]:
            _add_highlight(h)
    elif ev.get("ambiguous_otp_mentions"):
        quoted = ", ".join(f'"{h}"' for h in ev["ambiguous_otp_mentions"][:3])
        _register(
            "otp_request",
            "OTP request",
            "UNKNOWN",
            f"Ambiguous OTP mention without request or safety-warning intent: {quoted}",
            "OTP term was mentioned without an explicit solicitation or warning.",
        )
    else:
        _register(
            "otp_request",
            "OTP request",
            "NOT_DETECTED",
            "No explicit OTP request found.",
            "No OTP submission or disclosure ask was detected in the input.",
        )

    # 3. UPI PIN request (DETECTED / NOT_DETECTED / UNKNOWN)
    if ev["upi_pin_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["upi_pin_hits"][:2])
        _register(
            "upi_pin_request",
            "UPI PIN request",
            "DETECTED",
            quoted,
            "Message instructs entering or sharing a UPI PIN.",
        )
        for h in ev["upi_pin_hits"][:2]:
            _add_highlight(h)
    elif ev.get("ambiguous_upi_pin_mentions"):
        quoted = ", ".join(f'"{h}"' for h in ev["ambiguous_upi_pin_mentions"][:2])
        _register(
            "upi_pin_request",
            "UPI PIN request",
            "UNKNOWN",
            f"Ambiguous UPI PIN mention without request or warning intent: {quoted}",
            "UPI PIN was mentioned without an explicit prompt to share or enter it.",
        )
    else:
        _register(
            "upi_pin_request",
            "UPI PIN request",
            "NOT_DETECTED",
            "No explicit UPI PIN request found.",
            "No UPI PIN entry or disclosure prompt was detected.",
        )

    # 4. Account suspension / closure threat
    if ev["suspension_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["suspension_hits"][:4])
        _register(
            "account_suspension",
            "Account suspension / threat",
            "DETECTED",
            quoted,
            "Message threatens account suspension, freeze, or permanent closure.",
        )
        for h in ev["suspension_hits"][:4]:
            _add_highlight(h)
    else:
        _register(
            "account_suspension",
            "Account suspension / threat",
            "NOT_DETECTED",
            "No account suspension or closure threat found.",
            "No suspension, freeze, or deactivation threat appeared in the text.",
        )

    # 5. Urgency / immediate verification pressure
    if ev["urgency_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["urgency_hits"][:4])
        _register(
            "urgency",
            "Urgency",
            "DETECTED",
            quoted,
            "Message applies immediate deadline or urgent verification pressure.",
        )
        for h in ev["urgency_hits"][:4]:
            _add_highlight(h)
    else:
        _register(
            "urgency",
            "Urgency",
            "NOT_DETECTED",
            "No urgency or deadline pressure phrase found.",
            "No time-pressure or emergency verification directive was detected.",
        )

    # 6. Payment demand
    if ev["payment_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["payment_hits"][:3])
        _register(
            "payment_demand",
            "Payment demand",
            "DETECTED",
            quoted,
            "Message demands an upfront payment, deposit, or fee transfer.",
        )
        for h in ev["payment_hits"][:3]:
            _add_highlight(h)
    else:
        _register(
            "payment_demand",
            "Payment demand",
            "NOT_DETECTED",
            "No payment demand found.",
            "No fee, deposit, or money transfer request was detected.",
        )

    # 7. URL structure & domain reputation (evaluated & deduplicated across all URLs)
    urls = ev["url_analyses"]
    seen_url_audit_keys = set()
    unique_urls: List[Dict[str, Any]] = []
    for u_item in urls:
        u_host = str(u_item.get("hostname") or u_item.get("url") or "").lower()
        u_flags = tuple(sorted(str(f) for f in u_item.get("lexical_flags", [])))
        u_status = str(u_item.get("url_classification", "UNKNOWN"))
        audit_key = ("url_reputation", u_host, u_flags, u_status)
        if audit_key not in seen_url_audit_keys:
            seen_url_audit_keys.add(audit_key)
            unique_urls.append(u_item)

    if not unique_urls:
        _register(
            "url_reputation",
            "URL & domain reputation",
            "NOT_DETECTED",
            "No URL present in input.",
            "Input contained no embedded web link for domain inspection.",
        )
    else:
        prioritized = sorted(
            unique_urls,
            key=lambda x: (
                0
                if x.get("url_classification") == "MALICIOUS"
                else 1
                if x.get("url_classification") == "SUSPICIOUS"
                else 2
                if x.get("reputation") in {"ATS_HOSTED_PORTAL", "OFFICIAL_PLATFORM_LINK"}
                else 3
                if x.get("url_classification") == "UNKNOWN"
                else 4
            ),
        )
        u0 = prioritized[0]
        host = u0.get("hostname") or u0.get("url")
        scheme = u0.get("scheme", "https")
        rep = u0.get("reputation", "UNVERIFIED_EXTERNAL_DOMAIN")
        flags = list(u0.get("lexical_flags", []))
        auth_tokens = list(u0.get("auth_path_tokens", []))
        entropy = u0.get("hostname_entropy", 0.0)
        age = u0.get("domain_age_days")
        u_class = u0.get("url_classification", "UNKNOWN")
        ctx_note = str(u0.get("context_note") or "")

        all_benign = all(item.get("url_classification") == "BENIGN" for item in unique_urls)
        if all_benign:
            hosts_str = ", ".join(f"https://{it.get('hostname') or it.get('url')}" for it in unique_urls)
            _register(
                "url_reputation",
                "URL & domain reputation",
                "NOT_DETECTED",
                f"{hosts_str} (official allowlisted HTTPS domain)",
                "Verified official domain over HTTPS with no phishing indicators.",
            )
        elif u_class in {"MALICIOUS", "SUSPICIOUS"}:
            risk_flags = [
                f for f in flags if not f.startswith("RESERVED_DOCUMENTATION_DOMAIN")
            ]
            comp_str = f"scheme={scheme}://, host={host}, path={u0.get('path', '/')}"
            if risk_flags:
                comp_str += f", flags={', '.join(risk_flags)}"
            _register(
                "url_reputation",
                "URL & domain reputation",
                "DETECTED",
                comp_str,
                (
                    "Deceptive lookalike or high-risk domain indicators found."
                    if u_class == "MALICIOUS"
                    else f"Structural transport caution ({'unencrypted http://' if scheme == 'http' else 'structural risk'}) without confirmed phishing intent."
                ),
            )
            if scheme == "http":
                _add_highlight("http://")
            for fl in flags:
                if fl.startswith(("BRAND_IMPERSONATION", "SUBDOMAIN_DOMAIN_SPOOF", "SUSPICIOUS_TLD", "AT_SYMBOL_REDIRECT", "RAW_IP_URL")):
                    _add_highlight(fl.split(" ")[0])
        elif rep == "ATS_HOSTED_PORTAL":
            _register(
                "url_reputation",
                "URL & domain reputation",
                "UNKNOWN",
                f"scheme={scheme}://, host={host}, registered={u0.get('registered_domain', host)}, flags={', '.join(flags)}",
                ctx_note or f"ATS-hosted recruiting portal ({host}); verify employer authorization via the company's official domain.",
            )
        elif rep == "KNOWN_EVENT_PLATFORM":
            _register(
                "url_reputation",
                "URL & domain reputation",
                "UNKNOWN",
                f"scheme={scheme}://, host={host}, registered={u0.get('registered_domain', host)}, flags={', '.join(flags)}",
                ctx_note or f"Known event/ticketing platform ({host}); verify organizer listing before paying fees.",
            )
        elif rep == "OFFICIAL_PLATFORM_LINK":
            _register(
                "url_reputation",
                "URL & domain reputation",
                "UNKNOWN",
                f"scheme={scheme}://, host={host}, path={u0.get('path', '/')}, flags={', '.join(flags)}",
                ctx_note or f"Official platform link ({host}); verify sender identity before trusting invites or messages.",
            )
        else:
            age_note = f"{age}d" if age is not None else "WHOIS unavailable"
            _register(
                "url_reputation",
                "URL & domain reputation",
                "UNKNOWN",
                f"scheme={scheme}://, host={host}, path={u0.get('path', '/')}, entropy={entropy}, whois={age_note}",
                f"Insufficient domain reputation or threat-intelligence data to verify {host} as safe or malicious."
                + (f" Path contains ({', '.join(auth_tokens)}), which alone does not indicate phishing." if auth_tokens else ""),
            )

    # 8. Anti-OTP / PIN safety warning (ONLY DETECTED when genuinely present)
    if ev["has_safety_warning"] and ev["safety_warning_phrases"]:
        quoted = ", ".join(f'"{h}"' for h in ev["safety_warning_phrases"][:2])
        _register(
            "safety_warning",
            "Anti-OTP / PIN safety warning",
            "DETECTED",
            quoted,
            "Message explicitly advises the recipient not to share OTPs, PINs, or credentials.",
        )
    else:
        _register(
            "safety_warning",
            "Anti-OTP / PIN safety warning",
            "NOT_DETECTED",
            "No anti-OTP/PIN disclaimer found.",
            "Message does not contain an explicit anti-OTP or anti-PIN safety disclaimer.",
        )

    # 9. Bank / authority impersonation reference (DETECTED only alongside risk/malicious cues)
    has_any_risk_cue = bool(
        url_classification == "MALICIOUS"
        or any(
            evidence_map[k]["status"] == "DETECTED"
            for k in (
                "credential_request",
                "otp_request",
                "upi_pin_request",
                "account_suspension",
                "urgency",
                "payment_demand",
            )
        )
        or ev.get("special_hits")
    )
    if ev["brand_hits"] and has_any_risk_cue:
        brand_str = ", ".join(ev["brand_hits"][:3])
        _register(
            "bank_impersonation",
            "Bank / brand impersonation",
            "DETECTED",
            brand_str,
            f"Message references {brand_str} alongside high-risk threat, payment, or credential cues.",
        )
        _add_highlight(ev["brand_hits"][0])
    else:
        _register(
            "bank_impersonation",
            "Bank / brand impersonation",
            "NOT_DETECTED",
            "No bank or authority impersonation detected.",
            "No unverified bank or authority impersonation signals were detected.",
        )

    # Build positive-only detected_evidence list (never include NOT_DETECTED as positive risk claims)
    detected_evidence: List[str] = []
    cred_it = evidence_map["credential_request"]
    otp_it = evidence_map["otp_request"]
    pin_it = evidence_map["upi_pin_request"]
    skip_risk_keys = set()

    if (
        cred_it["status"] == "DETECTED"
        and otp_it["status"] == "DETECTED"
        and cred_it["evidence"].strip().lower() == otp_it["evidence"].strip().lower()
    ):
        detected_evidence.append(f"OTP & credential request: {otp_it['evidence']}")
        skip_risk_keys.update({"credential_request", "otp_request"})
    elif (
        cred_it["status"] == "DETECTED"
        and pin_it["status"] == "DETECTED"
        and cred_it["evidence"].strip().lower() == pin_it["evidence"].strip().lower()
    ):
        detected_evidence.append(f"UPI PIN & credential request: {pin_it['evidence']}")
        skip_risk_keys.update({"credential_request", "upi_pin_request"})

    risk_keys = (
        "credential_request",
        "otp_request",
        "upi_pin_request",
        "account_suspension",
        "urgency",
        "payment_demand",
    )
    seen_ev_vals = set()
    for k in risk_keys:
        if k in skip_risk_keys:
            continue
        it = evidence_map[k]
        ev_norm = it["evidence"].strip().lower()
        if it["status"] == "DETECTED":
            if ev_norm in seen_ev_vals:
                continue
            seen_ev_vals.add(ev_norm)
            detected_evidence.append(f"{it['indicator']}: {it['evidence']}")
        elif it["status"] == "UNKNOWN":
            detected_evidence.append(f"{it['indicator']} (UNKNOWN): {it['evidence']}")

    # Include non-core coercion cues only if literally observed
    for kind, label in (
        ("qr_collect", "QR / UPI collect prompt"),
        ("remote_access", "Remote screen-sharing app"),
        ("group_or_no_interview", "Group funnel / zero-interview offer"),
        ("apk_file", "Android .apk download reference"),
        ("reward_bait", "Cashback / reward / lottery bait"),
        ("extortion", "Digital arrest / warrant extortion"),
    ):
        if kind in ev["special_hits"]:
            quoted = ", ".join(f'"{h}"' for h in ev["special_hits"][kind][:2])
            detected_evidence.append(f"{label}: {quoted}")
            for h in ev["special_hits"][kind][:2]:
                _add_highlight(h)

    if ev["brand_hits"]:
        detected_evidence.append(
            f"Brand / agency referenced in text: {', '.join(ev['brand_hits'])}"
        )
    if ev["shortener_urls"]:
        risky_shorteners = [
            s_url
            for s_url in ev["shortener_urls"]
            if not any(
                u.get("url") == s_url
                and "OFFICIAL_SHORTENER_REDIRECT" in (u.get("lexical_flags") or [])
                for u in unique_urls
            )
        ]
        if risky_shorteners:
            detected_evidence.append(
                f"URL shortener redirect: {', '.join(risky_shorteners)}"
            )

    url_item = evidence_map["url_reputation"]
    if unique_urls:
        seen_url_ev_keys = set()
        for u_it in unique_urls:
            u_host = str(u_it.get("hostname") or u_it.get("url") or "")
            u_rep = str(u_it.get("reputation") or "")
            u_cls = str(u_it.get("url_classification") or "UNKNOWN")
            u_flags = ", ".join(u_it.get("lexical_flags", []))
            u_note = str(u_it.get("context_note") or "")
            ev_key = ("url_context", u_host.lower(), u_flags, u_cls)
            if ev_key in seen_url_ev_keys:
                continue
            seen_url_ev_keys.add(ev_key)
            u_reg = str(u_it.get("registered_domain") or "").strip()
            if u_rep == "ATS_HOSTED_PORTAL":
                if u_note.lower().startswith("ats-hosted recruiting portal"):
                    if u_reg and u_reg.lower() != u_host.lower() and f"({u_reg})" in u_note:
                        detected_evidence.append(
                            u_note.replace(f"({u_reg})", f"({u_host} -> {u_reg})", 1)
                        )
                    else:
                        detected_evidence.append(u_note)
                else:
                    detected_evidence.append(
                        f"ATS-hosted recruiting portal ({u_host}): {u_note or u_flags}"
                    )
            elif u_rep == "KNOWN_EVENT_PLATFORM":
                if u_note.lower().startswith("known event"):
                    detected_evidence.append(u_note)
                else:
                    detected_evidence.append(
                        f"Known event/ticketing platform ({u_host}): {u_note or u_flags}"
                    )
            elif u_rep == "OFFICIAL_PLATFORM_LINK":
                detected_evidence.append(
                    f"Official platform channel/link ({u_host}): {u_note or u_flags}"
                )
            elif u_cls in {"MALICIOUS", "SUSPICIOUS"}:
                detected_evidence.append(
                    f"URL & domain reputation (DETECTED • {u_host}): {u_flags or u_it.get('scheme', 'http')}"
                )
            elif u_cls == "BENIGN":
                detected_evidence.append(f"Official HTTPS allowlist match: https://{u_host}")
            else:
                detected_evidence.append(
                    f"URL & domain reputation ({u_cls} • {u_host}): {u_flags or u_rep}"
                )

    if evidence_map["safety_warning"]["status"] == "DETECTED":
        detected_evidence.append(
            f"Anti-OTP / PIN safety warning: {evidence_map['safety_warning']['evidence']}"
        )

    if not detected_evidence or (
        url_classification == "BENIGN"
        and not any(evidence_map[k]["status"] == "DETECTED" for k in risk_keys)
        and url_item["status"] == "NOT_DETECTED"
    ):
        if not any("Official HTTPS allowlist" in x or "Anti-OTP / PIN safety warning" in x for x in detected_evidence):
            detected_evidence.insert(0, "No specific risk indicators detected.")
        if ev["transactional_phrases"]:
            quoted_tx = ", ".join(f'"{h}"' for h in ev["transactional_phrases"][:3])
            detected_evidence.append(f"Informational / transactional wording observed: {quoted_tx}")

    # Separated general risk indicators / advice
    general_risk_indicators: List[str] = []
    if score_alignment_note:
        general_risk_indicators.append(score_alignment_note)
    if url_classification == "MALICIOUS":
        if ev["cred_hits"] or ev["otp_hits"] or ev["upi_pin_hits"]:
            general_risk_indicators.append(
                "General risk indicator: Phishing attacks pair account-block threats or refunds with requests for credentials, OTPs, or UPI PINs."
            )
        if ev["url_analyses"]:
            general_risk_indicators.append(
                "General risk indicator: Lookalike hostnames embed trusted brand names in subdomains or non-official domains to deceive visitors."
            )
        if trap_type == "fake_job_internship_trap":
            general_risk_indicators.append(
                "General risk indicator: Legitimate employers do not charge registration fees, deposits, or require adding friends."
            )
        if trap_type == "paid_course_certificate_trap":
            general_risk_indicators.append(
                "General risk indicator: Offers advertised as free that demand paid certificate release fees indicate fee-funnel traps."
            )
        if not general_risk_indicators:
            general_risk_indicators.append(
                "General risk indicator: Verify sensitive account notices independently inside an official app or bookmarked portal."
            )
    elif url_classification in {"NO_URL", "SUSPICIOUS", "UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST"} and not ev["url_analyses"]:
        general_risk_indicators.append(
            "General advice: No web link was detected in this message; verify the sender directly inside the official mobile app or helpline before responding."
        )
    elif url_classification == "SUSPICIOUS":
        general_risk_indicators.append(
            "General advice: Avoid entering credentials over unencrypted HTTP links or unverified domains; verify HTTPS ownership first."
        )
    elif url_classification in {"UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST"}:
        general_risk_indicators.append(
            "General advice: Absence of known threat-intel hits does not verify safety—confirm domain ownership and HTTPS legitimacy before transacting."
        )
    else:
        if trap_type == "verified_domain_review_text":
            general_risk_indicators.append(
                "General advice: Link domain is verified via the official HTTPS allowlist; confirm sensitive wording inside the official app before responding."
            )
        else:
            general_risk_indicators.append(
                "General advice: Continue opening your bank's official mobile application directly rather than relying on unverified links."
            )

    # Final concise explanation grounded ONLY in DETECTED/UNKNOWN evidence
    if url_classification == "MALICIOUS":
        detected_parts = [
            f"{it['indicator']} ({it['evidence']})"
            for it in evidence_items
            if it["status"] == "DETECTED" and it["indicator"] != "Anti-OTP / PIN safety warning"
        ]
        if ev["brand_hits"]:
            detected_parts.append(f"Brand mention ({', '.join(ev['brand_hits'])})")
        reality_check = (
            "Detected risk evidence: " + "; ".join(detected_parts) + "."
            if detected_parts
            else "Detected high-probability scam patterns in submitted matter."
        )
    elif url_classification == "SUSPICIOUS":
        detected_parts = [
            f"{it['indicator']} ({it['evidence']})"
            for it in evidence_items
            if it["status"] == "DETECTED" and it["indicator"] != "Anti-OTP / PIN safety warning"
        ]
        reality_check = (
            "Caution (not confirmed malicious): " + "; ".join(detected_parts) + "."
            if detected_parts
            else "Moderate structural caution without confirmed malicious indicators."
        )
    elif url_classification in {"NO_URL", "UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST"}:
        if ev.get("ambiguous_cred_mentions"):
            reality_check = (
                "Unknown / Ambiguous Intent: Credential term was mentioned without clear solicitation or safety-warning context; verify independently."
            )
        elif url_classification == "NO_URL":
            reality_check = (
                score_alignment_note
                or "Message-only review: no web URL and no explicit credential, OTP, PIN, payment, urgency, or threat indicators were detected."
            )
        else:
            note_suffix = f" {score_alignment_note}" if score_alignment_note else ""
            reality_check = (
                f"Needs Verification / Context: {url_item['explanation']}{note_suffix}"
            )
    else:
        if ev["url_analyses"] and all(u.get("is_official") for u in ev["url_analyses"]):
            hosts = ", ".join(dict.fromkeys(u.get("hostname", "") for u in ev["url_analyses"]))
            reality_check = f"Benign Official URL: {hosts} matched the verified HTTPS allowlist; no specific risk indicators detected."
        elif ev["has_safety_warning"]:
            reality_check = (
                "Benign Communication: No specific risk indicators detected. "
                f"Anti-OTP/PIN safety warning observed ({', '.join(ev['safety_warning_phrases'][:1])})."
            )
        else:
            reality_check = "Benign Communication: No specific risk indicators detected in this message."

    if score_alignment_note and score_alignment_note not in reality_check and url_classification == "SUSPICIOUS":
        reality_check = f"{reality_check} {score_alignment_note}"

    # Deduplicate evidence, indicator notes & highlighted phrases cleanly
    detected_evidence = _dedup_text_lines(detected_evidence)
    general_risk_indicators = _dedup_text_lines(general_risk_indicators)
    highlighted_phrases = _dedup_text_lines(highlighted_phrases)[:8]

    # Tailored Do's and Don'ts (referencing only applicable actions; never link-click warnings when no URL exists)
    has_any_urls = bool(ev.get("url_analyses"))
    if url_classification == "MALICIOUS":
        dos = [
            "Do not submit credentials, OTPs, MPIN, or UPI PIN in response to this message.",
            "Verify your account status only by opening your bank's official app or dialing its verified helpline.",
            "Report suspected phishing via Chakshu (sancharsaathi.gov.in) or cybercrime.gov.in (1930).",
        ]
        donts = [
            (
                "Never provide passwords, OTPs, CVV, or UPI PIN to unverified links, SMS senders, or callers."
                if has_any_urls
                else "Never reply or provide passwords, OTPs, CVV, or UPI PIN to unverified SMS senders or callers."
            ),
        ]
    elif url_classification == "NO_URL":
        dos = [
            "Verify sender identity directly inside the organization's official mobile app or verified helpline before acting.",
        ]
        donts = [
            "Never share OTPs, UPI PINs, or banking passwords even when urgent wording appears without a web link.",
        ]
    elif url_classification == "SUSPICIOUS":
        dos = [
            "Confirm whether the destination upgrades to an official verified HTTPS domain before logging in.",
        ]
        donts = [
            "Do not enter passwords or sensitive details over unencrypted http:// URLs or unverified hosts.",
        ]
    elif url_classification == "UNKNOWN":
        dos = [
            "Independently verify domain ownership and HTTPS details before trusting this site.",
        ]
        donts = [
            "Do not assume an unknown domain is safe solely because no threat match was found.",
        ]
    else:
        dos = [
            "Continue accessing banking and account portals directly through verified apps or bookmarks.",
        ]
        donts = [
            "Never share OTPs, passwords, or UPI PINs if requested unexpectedly.",
        ]

    return {
        "evidence": evidence_map,
        "evidence_items": evidence_items,
        "detected_evidence": detected_evidence,
        "general_risk_indicators": general_risk_indicators,
        "highlighted_phrases": highlighted_phrases[:8],
        "reality_check": reality_check,
        "recommended_actions": {"dos": dos, "donts": donts},
    }


class UrlMatterClassifier:
    """Data-driven ML + context-aware URL/Matter classifier with continuous hot-reload."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline: Any = None
        self.scam_trap_labels: List[str] = []
        self.scam_archetype_matrix: Any = None
        self.metrics: Dict[str, Any] = {}
        self.url_engine = _SHARED_URL_ENGINE
        self._load_or_train()

    def _load_or_train(self) -> None:
        import joblib  # type: ignore

        if not self.model_path.exists():
            logger.info(
                "URL-matter model artifact not found at %s; training initial model.",
                self.model_path,
            )
            train_and_save_url_matter_model()

        artifact = joblib.load(self.model_path)
        self.pipeline = artifact["pipeline"]
        self.scam_trap_labels = list(artifact.get("scam_trap_labels", []))
        self.scam_archetype_matrix = artifact.get("scam_archetype_matrix")
        self.metrics = dict(artifact.get("metrics", {}))

        if not self.metrics and METRICS_PATH.exists():
            with METRICS_PATH.open("r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    def reload(self) -> None:
        self.pipeline = None
        self.scam_trap_labels = []
        self.scam_archetype_matrix = None
        self.metrics = {}
        self._load_or_train()

    def get_stats(self) -> Dict[str, Any]:
        if not self.metrics and METRICS_PATH.exists():
            with METRICS_PATH.open("r", encoding="utf-8") as f:
                self.metrics = json.load(f)
        out = dict(self.metrics)
        if "top_learned_features" not in out and self.pipeline is not None:
            out["top_learned_features"] = _extract_global_learned_features(
                self.pipeline, top_k=8
            )
        if "recent_trained_samples" not in out:
            out["recent_trained_samples"] = _collect_recent_samples(
                _load_dataset_rows(), limit=6
            )
        return out

    def detect_trap_type(
        self,
        text: str,
        scam_probability: Optional[float] = None,
        url_classification: Optional[str] = None,
        ev: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Determines trap_type via dataset archetypes & evidence guard."""
        if url_classification == "UNKNOWN":
            return "unverified_unknown_domain"
        if url_classification == "SUSPICIOUS" and ev and ev.get("is_url_only"):
            return "unencrypted_auth_or_structural_caution"
        if scam_probability is not None and scam_probability < 0.38:
            return "safe_official_resource"

        no_urls_present = url_classification == "NO_URL" or (ev is not None and not ev.get("url_analyses"))
        if ev:
            if (ev.get("otp_hits") or ev.get("upi_pin_hits") or "qr_collect" in ev.get("special_hits", {}) or "remote_access" in ev.get("special_hits", {})) and not ev.get("suspension_hits") and not ev.get("cred_hits"):
                return "qr_otp_payment_trap"
            if ev.get("cred_hits") and (ev.get("brand_hits") or ev.get("suspension_hits") or ev.get("urgency_hits") or ev.get("otp_hits")):
                return "otp_credential_scam" if no_urls_present else "lookalike_redirect_phishing"

        if (
            self.scam_archetype_matrix is None
            or not self.scam_trap_labels
            or self.pipeline is None
        ):
            return "otp_credential_scam" if no_urls_present else "lookalike_redirect_phishing"

        from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

        features_step = self.pipeline.named_steps["features"]
        vec = features_step.transform([text])
        sims = cosine_similarity(vec, self.scam_archetype_matrix)[0]

        grouped: Dict[str, List[float]] = {}
        for sim_val, t_label in zip(sims, self.scam_trap_labels):
            grouped.setdefault(t_label, []).append(float(sim_val))

        best_trap = "otp_credential_scam" if no_urls_present else "lookalike_redirect_phishing"
        best_score = -1.0
        for t_label, vals in grouped.items():
            if no_urls_present and t_label == "lookalike_redirect_phishing":
                continue
            vals.sort(reverse=True)
            top_avg = sum(vals[:3]) / float(min(3, len(vals)))
            if top_avg > best_score:
                best_score = top_avg
                best_trap = t_label
        if no_urls_present and best_trap == "lookalike_redirect_phishing":
            return "otp_credential_scam"
        return best_trap

    def _extract_learned_signals(
        self, text: str, scam_prob: float, limit: int = 8
    ) -> List[str]:
        """Extracts meaningful contributing word n-grams directly from learned model coefficients."""
        try:
            import numpy as np  # type: ignore

            features = self.pipeline.named_steps["features"]
            clf = self.pipeline.named_steps["classifier"]
            word_vec = features.transformer_list[0][1]
            word_names = word_vec.get_feature_names_out()

            if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
                coefs_list = [
                    cc.estimator.coef_[0]
                    for cc in clf.calibrated_classifiers_
                    if hasattr(cc.estimator, "coef_")
                ]
                if not coefs_list:
                    return []
                full_coefs = np.mean(coefs_list, axis=0)
            elif hasattr(clf, "coef_"):
                full_coefs = clf.coef_[0]
            else:
                return []

            n_word = len(word_names)
            word_coefs = full_coefs[:n_word]
            w_x = word_vec.transform([text])

            scored: List[Tuple[float, str]] = []
            for idx in w_x.nonzero()[1]:
                weight = float(w_x[0, idx] * word_coefs[idx])
                tok = str(word_names[idx]).strip()
                if len(tok) < 3 or tok in {"http", "https", "www", "com", "to", "for", "your", "the"}:
                    continue
                if scam_prob >= 0.38 and weight > 0:
                    scored.append((weight, tok))
                elif scam_prob < 0.38 and weight < 0:
                    scored.append((-weight, tok))

            scored.sort(key=lambda item: item[0], reverse=True)
            seen = set()
            signals: List[str] = []
            for _, tok in scored:
                if tok not in seen:
                    seen.add(tok)
                    signals.append(tok)
                if len(signals) >= limit:
                    break
            return signals
        except Exception:
            return []

    def find_user_feedback_match(self, text: str) -> Optional[Dict[str, Any]]:
        """Finds an exact or high-similarity (>=0.88) user-trained sample."""
        normalized_input = normalize_matter_payload(text)
        if not normalized_input or self.pipeline is None:
            return None

        feedback_rows = [
            r for r in _load_dataset_rows() if str(r.get("source", "")) == "user_feedback"
        ]
        if not feedback_rows:
            return None

        norm_key = normalized_input.lower()
        norm_url_key = norm_key.rstrip("/")
        row_texts: List[str] = []
        for row in feedback_rows:
            row_norm = normalize_matter_payload(str(row.get("text", "")))
            row_texts.append(row_norm)
            row_low = row_norm.lower()
            if row_low == norm_key or (
                norm_url_key.startswith(("http://", "https://", "www."))
                and row_low.rstrip("/") == norm_url_key
            ):
                return {
                    "matched": True,
                    "label": _normalize_label(row.get("label")),
                    "trap_type": str(row.get("trap_type") or "safe_official_resource"),
                    "similarity": 1.0,
                }

        try:
            from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

            vec = self.pipeline.named_steps["features"].transform([normalized_input])
            mat = self.pipeline.named_steps["features"].transform(row_texts)
            sims = cosine_similarity(vec, mat)[0]
            best_idx = int(sims.argmax())
            best_sim = float(sims[best_idx])
            if best_sim >= 0.88:
                best_row = feedback_rows[best_idx]
                return {
                    "matched": True,
                    "label": _normalize_label(best_row.get("label")),
                    "trap_type": str(
                        best_row.get("trap_type") or "safe_official_resource"
                    ),
                    "similarity": round(best_sim, 4),
                }
        except Exception:
            return None
        return None

    def predict(self, text: str = "", url: str = "") -> Dict[str, Any]:
        """Data-driven ML + context-aware URL & structured evidence classification."""
        normalized_input = normalize_matter_payload(text, url)
        url_meta = self.url_engine.analyze(text=text, url=url)
        extracted = [u["url"] for u in url_meta.get("urls_analyzed", [])] or extract_embedded_urls(normalized_input)

        if not normalized_input:
            empty_ev = _extract_input_evidence("", {"urls_analyzed": []})
            empty_grounded = _build_structured_evidence("UNKNOWN", "unverified_unknown_domain", empty_ev)
            return {
                "verdict": "UNKNOWN",
                "url_classification": "UNKNOWN",
                "scam_probability": 0.0,
                "matter_probability": 0.0,
                "detected_trap_type": "unverified_unknown_domain",
                "top_learned_signals": [],
                **empty_grounded,
                "extracted_urls": [],
                "trainable_payload": "",
                "is_fallback": False,
                "ml_model_mode": self.metrics.get(
                    "ml_model_mode", "featureunion-tfidf-calibrated-logreg+context-url"
                ),
                "metrics": self.get_stats(),
                "url_meta": url_meta,
            }

        ev = _extract_input_evidence(normalized_input, url_meta)
        user_match = self.find_user_feedback_match(normalized_input)

        matter_prob = float(self.pipeline.predict_proba([normalized_input])[0][1])

        url_results: List[Dict[str, Any]] = []
        if extracted:
            raw_url_probs = self.pipeline.predict_proba(extracted)[:, 1]
            url_detail_map = {item["url"]: item for item in url_meta.get("urls_analyzed", [])}
            for u, raw_p in zip(extracted, raw_url_probs):
                detail = url_detail_map.get(u, {})
                u_class = detail.get("url_classification", "UNKNOWN")
                u_score_struct = float(detail.get("risk_score", 0.0)) / 100.0
                if u_class == "BENIGN":
                    adj_p = min(float(raw_p), 0.08)
                    u_verdict = "SAFE"
                elif u_class == "MALICIOUS":
                    adj_p = max(float(raw_p), u_score_struct, 0.78)
                    u_verdict = "SCAM_TRAP"
                elif u_class == "SUSPICIOUS":
                    adj_p = max(0.38, min(0.56, 0.30 + u_score_struct * 0.45))
                    u_verdict = "SUSPICIOUS"
                else:
                    rep_val = detail.get("reputation")
                    if rep_val == "ATS_HOSTED_PORTAL":
                        adj_p = max(0.12, min(0.20, u_score_struct if u_score_struct > 0 else 0.16))
                        u_verdict = "ATS_PORTAL"
                        u_class = "ATS_PORTAL"
                    elif rep_val == "LIKELY_CAREERS_PORTAL":
                        adj_p = max(0.14, min(0.22, u_score_struct if u_score_struct > 0 else 0.18))
                        u_verdict = "VERIFY_FIRST"
                        u_class = "VERIFY_FIRST"
                    elif rep_val == "NON_STANDARD_BRAND_DOMAIN":
                        adj_p = max(0.12, min(0.20, u_score_struct if u_score_struct > 0 else 0.18))
                        u_verdict = "VERIFY_FIRST"
                        u_class = "VERIFY_FIRST"
                    elif rep_val in {"KNOWN_EVENT_PLATFORM", "OFFICIAL_PLATFORM_LINK"}:
                        adj_p = max(0.12, min(0.20, u_score_struct if u_score_struct > 0 else 0.16))
                        u_verdict = "UNKNOWN"
                    else:
                        adj_p = min(0.35, max(0.22, float(raw_p) if float(raw_p) < 0.35 else 0.30))
                        u_verdict = "UNKNOWN"

                url_results.append(
                    {
                        "url": u,
                        "normalized_url": detail.get("normalized_url", u),
                        "query_audit": detail.get("query_audit"),
                        "scam_probability": round(adj_p, 4),
                        "verdict": u_verdict,
                        "url_classification": u_class,
                        "reputation": detail.get("reputation", "UNVERIFIED_EXTERNAL_DOMAIN"),
                        "hostname": detail.get("hostname", ""),
                        "scheme": detail.get("scheme", "https"),
                        "domain_age_days": detail.get("domain_age_days"),
                        "lexical_flags": detail.get("lexical_flags", []),
                        "reputation_sources": detail.get("reputation_sources", []),
                        "live_metadata": detail.get("live_metadata"),
                        "destination_preview": detail.get("destination_preview")
                        or build_destination_preview(detail),
                    }
                )

        score_alignment_applied = False
        score_alignment_note = ""
        review_status = "CONFIRMED"
        summary_text = ""
        any_threat_intel_hit = any(bool(u.get("threat_intel_hit")) for u in url_meta.get("urls_analyzed", []))

        has_official_ats_portal = any(
            u.get("reputation") == "ATS_HOSTED_PORTAL"
            or (
                (u.get("destination_preview") or {}).get("category") == "OFFICIAL_JOB_PORTAL"
                and u.get("reputation") != "LIKELY_CAREERS_PORTAL"
            )
            for u in url_results
        )
        has_non_standard_brand = any(
            u.get("reputation") == "NON_STANDARD_BRAND_DOMAIN" for u in url_results
        )
        has_likely_careers = any(
            u.get("reputation") == "LIKELY_CAREERS_PORTAL" for u in url_results
        )
        has_phishing_or_lookalike_flag = any(
            u.get("url_classification") in {"MALICIOUS", "SUSPICIOUS"}
            or any(
                kw in str(flag).upper()
                for flag in (u.get("lexical_flags") or [])
                for kw in ("BRAND_IMPERSONATION", "LOOKALIKE", "SUSPICIOUS_TLD", "DECEPTIVE", "HOMOGRAPH", "THREAT_INTEL_HIT", "CROSS_DOMAIN_REDIRECT")
            )
            for u in url_results
        )
        url_classes_all = [str(u.get("url_classification") or "UNKNOWN") for u in url_results]
        all_urls_official = bool(url_results) and all(
            bool(u.get("is_official")) and str(u.get("scheme") or "https").lower() == "https"
            for u in url_meta.get("urls_analyzed", [])
        )
        has_active_risk_signals = bool(
            ev["cred_hits"]
            or ev["otp_hits"]
            or ev["upi_pin_hits"]
            or ev["suspension_hits"]
            or ev["urgency_hits"]
            or ev["payment_hits"]
            or ev["special_hits"]
            or "MALICIOUS" in url_classes_all
        )
        hard_security_override = bool(
            any_threat_intel_hit
            or has_active_risk_signals
            or has_phishing_or_lookalike_flag
        )
        user_match_safe_blocked = bool(
            user_match
            and user_match.get("matched")
            and user_match.get("label") == 0
            and hard_security_override
        )

        if any_threat_intel_hit:
            max_u_prob = max((float(item["scam_probability"]) for item in url_results), default=0.92)
            scam_probability = round(max(0.92, max_u_prob), 4)
            url_classification = "MALICIOUS"
            verdict = "SCAM_TRAP"
            detected_trap_type = "lookalike_redirect_phishing"
        elif user_match and user_match.get("matched") and not user_match_safe_blocked:
            if user_match["label"] == 1:
                scam_probability = round(max(0.86, matter_prob), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
            else:
                scam_probability = round(min(0.14, matter_prob), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
            detected_trap_type = str(user_match.get("trap_type") or "safe_official_resource")
        elif ev["is_url_only"] and url_results:
            classes = [item["url_classification"] for item in url_results]
            max_u_prob = max(float(item["scam_probability"]) for item in url_results)
            if "MALICIOUS" in classes:
                scam_probability = round(max(max_u_prob, 0.78), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif "SUSPICIOUS" in classes:
                scam_probability = round(max(0.38, min(0.56, max_u_prob)), 4)
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif all(c == "BENIGN" for c in classes):
                scam_probability = round(min(max_u_prob, 0.08), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif (has_official_ats_portal or has_non_standard_brand or has_likely_careers) and not has_phishing_or_lookalike_flag:
                scam_probability = round(min(0.20, max(0.12, max_u_prob if max_u_prob > 0 else 0.18)), 4)
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                if has_official_ats_portal:
                    url_classification = "ATS_PORTAL"
                    detected_trap_type = "verified_ats_job_link"
                    score_alignment_note = (
                        "Official ATS portal detected with zero credential, OTP, PIN, threat, urgency, or payment intent; risk calibrated to LOW_RISK / VERIFY_FIRST (sender verification needed)."
                    )
                    summary_text = _build_ats_job_summary(normalized_input, url_results)
                elif has_likely_careers:
                    url_classification = "VERIFY_FIRST"
                    detected_trap_type = "likely_careers_portal"
                    score_alignment_note = (
                        "Corporate careers portal path/subdomain detected with zero scam intent; verify opening directly on the employer's main website."
                    )
                    summary_text = score_alignment_note
                else:
                    url_classification = "VERIFY_FIRST"
                    detected_trap_type = "non_standard_brand_domain"
                    score_alignment_note = (
                        "Non-standard brand/internal TLD detected with zero scam intent signals; verify this link directly on the company's official careers portal before entering details."
                    )
                    summary_text = (
                        "Non-standard brand/internal domain link with zero scam intent triggers; "
                        "verify this link directly on the company's official careers portal before entering details."
                    )
                score_alignment_applied = True
            else:
                known_plat = any(
                    item.get("reputation") in {"KNOWN_EVENT_PLATFORM", "ATS_HOSTED_PORTAL", "OFFICIAL_PLATFORM_LINK"}
                    for item in url_results
                )
                if known_plat:
                    scam_probability = round(min(0.20, max(0.12, max_u_prob)), 4)
                    score_alignment_note = (
                        "Known platform host evaluated (no malicious threat-intel hits); verify organizer listing directly before paying fees or sharing data."
                    )
                else:
                    scam_probability = round(min(0.35, max(0.22, max_u_prob)), 4)
                url_classification = "UNKNOWN"
                verdict = "UNKNOWN"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
        else:
            max_url_prob = max((float(u["scam_probability"]) for u in url_results), default=0.0)
            url_classes = [str(u["url_classification"]) for u in url_results]

            has_active_cred_or_pin = bool(ev["cred_hits"] or ev["otp_hits"] or ev["upi_pin_hits"])
            has_ambiguous_cred = bool(ev.get("ambiguous_cred_mentions"))
            has_threat_combo = bool(ev["suspension_hits"] or ev["urgency_hits"])
            has_payment_or_coercion = bool(ev["payment_hits"] or ev["special_hits"])
            no_risk_hits = (
                not has_active_cred_or_pin
                and not has_ambiguous_cred
                and not has_threat_combo
                and not has_payment_or_coercion
                and "MALICIOUS" not in url_classes
                and "SUSPICIOUS" not in url_classes
            )
            no_confirmed_threat_and_no_malicious_url = (
                not has_active_cred_or_pin
                and not has_threat_combo
                and not has_payment_or_coercion
                and "MALICIOUS" not in url_classes
            )
            ats_verified_no_scam_intent = (
                (has_official_ats_portal or has_non_standard_brand or has_likely_careers)
                and not has_phishing_or_lookalike_flag
                and no_risk_hits
            )
            standalone_urgency_only = (
                bool(ev["urgency_hits"])
                and not has_active_cred_or_pin
                and not has_ambiguous_cred
                and not ev["suspension_hits"]
                and not has_payment_or_coercion
                and "MALICIOUS" not in url_classes
                and "SUSPICIOUS" not in url_classes
                and (not url_results or all_urls_official)
            )

            if (ev["has_safety_warning"] or ev["transactional_phrases"]) and no_risk_hits and (
                not url_results or all(c == "BENIGN" for c in url_classes)
            ):
                scam_probability = round(min(matter_prob, 0.14), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif "MALICIOUS" in url_classes or has_active_cred_or_pin:
                combined = max(matter_prob, max_url_prob, 0.84)
                scam_probability = round(min(0.9999, combined), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif standalone_urgency_only:
                scam_probability = round(max(0.32, min(0.46, matter_prob * 0.48)), 4)
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                score_alignment_applied = matter_prob >= 0.50
                detected_trap_type = "urgency_only_review"
                terms = ", ".join(f"'{u}'" for u in ev["urgency_hits"][:3])
                if not url_results:
                    url_classification = "NO_URL"
                    score_alignment_note = (
                        f"ML flagged urgency wording ({terms}), but no link, OTP, UPI PIN, credential, payment, or threat indicators were found."
                    )
                else:
                    url_classification = "BENIGN"
                    hosts = ", ".join(
                        dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results)
                    )
                    score_alignment_note = (
                        f"ML flagged urgency wording ({terms}) alongside verified official domain ({hosts}), "
                        "but no OTP, UPI PIN, credential, payment, or threat indicators were found."
                    )
                summary_text = score_alignment_note
            elif ats_verified_no_scam_intent:
                scam_probability = round(
                    min(0.20, max(0.12, max_url_prob if max_url_prob > 0 else 0.16)),
                    4,
                )
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                if has_official_ats_portal:
                    url_classification = "ATS_PORTAL"
                    detected_trap_type = "verified_ats_job_link"
                    score_alignment_note = (
                        "Official ATS portal link detected with zero credential, OTP, PIN, threat, urgency, or payment signals; calibrated to LOW_RISK / VERIFY_FIRST (sender verification needed)."
                    )
                    summary_text = _build_ats_job_summary(normalized_input, url_results)
                elif has_likely_careers:
                    url_classification = "VERIFY_FIRST"
                    detected_trap_type = "likely_careers_portal"
                    score_alignment_note = (
                        "Likely corporate careers portal detected with zero credential, OTP, PIN, threat, urgency, or payment signals; verify opening directly on the employer's main website."
                    )
                    summary_text = score_alignment_note
                else:
                    url_classification = "VERIFY_FIRST"
                    detected_trap_type = "non_standard_brand_domain"
                    score_alignment_note = (
                        "Non-standard brand/internal TLD detected with zero scam intent signals; verify this link directly on the company's official careers portal before entering details."
                    )
                    summary_text = (
                        "Non-standard brand/internal domain link with zero scam intent triggers; "
                        "verify this link directly on the company's official careers portal before entering details."
                    )
                score_alignment_applied = matter_prob >= 0.38
            elif has_ambiguous_cred and not has_threat_combo and not has_payment_or_coercion and "MALICIOUS" not in url_classes and "SUSPICIOUS" not in url_classes:
                if all_urls_official:
                    hosts = ", ".join(dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results))
                    terms = ", ".join(
                        f"'{t}'" for t in (ev.get("ambiguous_cred_mentions") or ["account details"])[:2]
                    )
                    scam_probability = round(min(0.22, max(0.08, max_url_prob)), 4)
                    url_classification = "BENIGN"
                    verdict = "VERIFY_FIRST"
                    review_status = "NEEDS_VERIFICATION"
                    detected_trap_type = "verified_domain_review_text"
                    score_alignment_applied = matter_prob >= 0.38
                    score_alignment_note = (
                        f"Link is on verified official domain ({hosts}), but the message mentions {terms} — verify inside the official app before responding."
                    )
                    summary_text = score_alignment_note
                else:
                    scam_probability = round(min(0.35, max(0.18, matter_prob if matter_prob < 0.38 else 0.30)), 4)
                    url_classification = "UNKNOWN"
                    verdict = "UNKNOWN"
                    review_status = "NEEDS_VERIFICATION"
                    detected_trap_type = self.detect_trap_type(
                        normalized_input, scam_probability, url_classification, ev
                    )
            elif has_payment_or_coercion and (has_threat_combo or matter_prob >= 0.50):
                combined = max(matter_prob, max_url_prob, 0.78)
                scam_probability = round(min(0.9999, combined), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif no_confirmed_threat_and_no_malicious_url and (
                matter_prob >= 0.38 or "UNKNOWN" in url_classes or "SUSPICIOUS" in url_classes
            ):
                if all_urls_official:
                    hosts = ", ".join(dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results))
                    if no_risk_hits and matter_prob < 0.65:
                        scam_probability = round(min(0.18, max(0.04, max_url_prob + 0.04)), 4)
                        url_classification = "BENIGN"
                        verdict = "SAFE"
                        detected_trap_type = "safe_official_resource"
                        score_alignment_note = ""
                        summary_text = ""
                    else:
                        scam_probability = round(min(0.20, max(0.06, max_url_prob)), 4)
                        url_classification = "BENIGN"
                        verdict = "VERIFY_FIRST"
                        review_status = "NEEDS_VERIFICATION"
                        detected_trap_type = "verified_domain_review_text"
                        score_alignment_applied = matter_prob >= 0.38
                        score_alignment_note = (
                            f"Link is on verified official domain ({hosts}); review the surrounding message wording inside the official app before responding."
                        )
                        summary_text = score_alignment_note
                elif matter_prob >= 0.65:
                    # Score-to-Audit Alignment: do NOT emit CRITICAL SCAM / dramatic trap label when all explicit indicators are NOT_DETECTED and no malicious URL exists
                    score_alignment_applied = True
                    review_status = "NEEDS_VERIFICATION"
                    detected_trap_type = "unconfirmed_ml_review"
                    ml_hint = self.detect_trap_type(
                        normalized_input,
                        scam_probability=0.80,
                        url_classification="MALICIOUS",
                        ev=ev,
                    )
                    hint_phrase = (
                        "payment/OTP scams"
                        if ml_hint == "qr_otp_payment_trap"
                        else "job/internship scams"
                        if ml_hint == "fake_job_internship_trap"
                        else "paid course/certificate scams"
                        if ml_hint == "paid_course_certificate_trap"
                        else "scam wording"
                    )
                    if not url_results:
                        scam_probability = round(max(0.35, min(0.49, matter_prob * 0.55)), 4)
                        url_classification = "NO_URL"
                        verdict = "VERIFY_FIRST"
                        score_alignment_note = (
                            f"ML flagged wording patterns similar to {hint_phrase}, "
                            "but no explicit OTP, UPI PIN, QR, payment, urgency, or threat indicators were found."
                        )
                        summary_text = score_alignment_note
                    else:
                        scam_probability = round(max(0.38, min(0.52, max(max_url_prob, 0.42))), 4)
                        url_classification = "SUSPICIOUS"
                        verdict = "SUSPICIOUS"
                        score_alignment_note = (
                            f"ML flagged wording patterns similar to {hint_phrase}, "
                            "but no explicit OTP, UPI PIN, QR, payment, urgency, or threat indicators were found; review manually alongside URL audit."
                        )
                        summary_text = score_alignment_note
                else:
                    if not url_results:
                        scam_probability = round(max(0.24, min(0.36, matter_prob)), 4)
                        url_classification = "NO_URL"
                        verdict = "VERIFY_FIRST"
                        review_status = "NEEDS_VERIFICATION"
                        detected_trap_type = "unconfirmed_ml_review"
                        score_alignment_note = (
                            "ML flagged wording patterns similar to scam wording, "
                            "but no explicit OTP, UPI PIN, QR, payment, urgency, or threat indicators were found."
                        )
                        summary_text = score_alignment_note
                    else:
                        scam_probability = round(max(0.24, min(0.36, max(matter_prob, max_url_prob))), 4)
                        url_classification = "UNKNOWN"
                        verdict = "UNKNOWN"
                        score_alignment_note = (
                            "No core credential/payment/threat indicators were detected; external ATS or platform link requires sender verification (NEEDS_VERIFICATION)."
                        )
                        review_status = "NEEDS_VERIFICATION"
                        detected_trap_type = self.detect_trap_type(
                            normalized_input, scam_probability, url_classification, ev
                        )
            else:
                if url_results:
                    combined = max(matter_prob, 0.45 * matter_prob + 0.55 * max_url_prob)
                else:
                    combined = matter_prob
                scam_probability = round(min(0.9999, max(0.0, combined)), 4)
                verdict = _verdict_from_probability(scam_probability)
                if verdict == "SAFE" and url_results and not all(c == "BENIGN" for c in url_classes):
                    url_classification = "UNKNOWN"
                    verdict = "UNKNOWN"
                    review_status = "NEEDS_VERIFICATION"
                else:
                    url_classification = (
                        "MALICIOUS"
                        if verdict == "SCAM_TRAP"
                        else "SUSPICIOUS"
                        if verdict == "SUSPICIOUS"
                        else "BENIGN"
                    )

                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )

        if user_match_safe_blocked:
            security_note = "Security rule overrode ML prediction: active threat or high-risk indicator remains present."
            score_alignment_note = (
                f"{security_note} {score_alignment_note}".strip()
                if score_alignment_note
                else security_note
            )

        # Single Source of Truth Reconciliation: never leave SAFE + SCAM_TRAP/DO_NOT_OPEN split across top verdict and URL items
        if verdict == "SAFE":
            url_classification = "BENIGN"
            for lst in (url_results, url_meta.get("urls_analyzed", [])):
                for u_item in lst:
                    u_item["verdict"] = "SAFE"
                    u_item["url_classification"] = "BENIGN"
                    u_item["lexical_flags"] = [
                        "USER_TRAINED_SAFE" if f == "INSUFFICIENT_REPUTATION_DATA" else f
                        for f in (u_item.get("lexical_flags") or [])
                    ]
                    if u_item.get("reputation") in {"INSUFFICIENT_REPUTATION_DATA", "UNVERIFIED_EXTERNAL_DOMAIN"}:
                        u_item["reputation"] = "USER_TRAINED_SAFE"
                    if isinstance(u_item.get("destination_preview"), dict):
                        u_item["destination_preview"]["open_safety"] = "SAFE_TO_OPEN"
            if url_meta.get("lexical_flags"):
                url_meta["lexical_flags"] = [
                    "USER_TRAINED_SAFE" if f == "INSUFFICIENT_REPUTATION_DATA" else f
                    for f in url_meta["lexical_flags"]
                ]
        elif verdict in {"VERIFY_FIRST", "UNKNOWN"}:
            for u_item in url_results:
                if u_item.get("url_classification") == "MALICIOUS":
                    u_item["url_classification"] = "UNKNOWN"
                    u_item["verdict"] = "UNKNOWN"
                if isinstance(u_item.get("destination_preview"), dict) and u_item["destination_preview"].get("open_safety") == "DO_NOT_OPEN":
                    u_item["destination_preview"]["open_safety"] = "VERIFY_FIRST"
        elif verdict == "SCAM_TRAP":
            url_classification = "MALICIOUS"
            if user_match and user_match.get("matched") and user_match.get("label") == 1:
                for u_item in url_results:
                    u_item["verdict"] = "SCAM_TRAP"
                    u_item["url_classification"] = "MALICIOUS"
                    if isinstance(u_item.get("destination_preview"), dict):
                        u_item["destination_preview"]["open_safety"] = "DO_NOT_OPEN"

        grounded = _build_structured_evidence(
            url_classification=url_classification,
            trap_type=detected_trap_type,
            ev=ev,
            score_alignment_note=score_alignment_note,
        )
        if summary_text:
            grounded["reality_check"] = f"{summary_text} {score_alignment_note}".strip()
        recommendations = build_url_matter_recommendations(
            verdict=verdict,
            url_analyses=url_results,
            has_active_cred_or_pin=bool(ev["cred_hits"] or ev["otp_hits"] or ev["upi_pin_hits"]),
            has_payment_or_coercion=bool(ev["payment_hits"] or ev["special_hits"]),
            has_threat_combo=bool(ev["suspension_hits"] or ev["urgency_hits"]),
        )
        learned_tokens = self._extract_learned_signals(normalized_input, scam_probability)
        top_signals = grounded["highlighted_phrases"] or learned_tokens

        resolved_url_status = "NO_URL" if not url_results else url_classification
        if resolved_url_status == "NO_URL" and detected_trap_type == "lookalike_redirect_phishing":
            detected_trap_type = "otp_credential_scam"
        return {
            "verdict": verdict,
            "risk_level": "LOW_RISK" if verdict in {"SAFE", "VERIFY_FIRST"} else ("HIGH_RISK" if verdict == "SCAM_TRAP" else verdict),
            "review_status": review_status,
            "score_alignment_applied": score_alignment_applied,
            "url_classification": url_classification,
            "url_status": resolved_url_status,
            "scam_probability": scam_probability,
            "matter_probability": round(matter_prob, 4),
            "detected_trap_type": detected_trap_type,
            "summary": summary_text or grounded["reality_check"],
            "top_learned_signals": top_signals,
            **grounded,
            "recommendations": recommendations,
            "extracted_urls": url_results,
            "reputation_sources": url_meta.get("reputation_sources", []),
            "trainable_payload": normalized_input,
            "is_fallback": False,
            "model_version": self.metrics.get("model_version", "url-matter-ml-v3"),
            "updated_model_used": True,
            "ml_model_mode": self.metrics.get(
                "ml_model_mode", "featureunion-tfidf-calibrated-logreg+context-url"
            ),
            "metrics": self.get_stats(),
            "url_meta": url_meta,
        }


url_matter_classifier = UrlMatterClassifier()


def predict_url_matter(text: str = "", url: str = "") -> Dict[str, Any]:
    return url_matter_classifier.predict(text=text, url=url)


def find_user_trained_match(text: str) -> Optional[Dict[str, Any]]:
    return url_matter_classifier.find_user_feedback_match(text=text)


def get_url_matter_stats() -> Dict[str, Any]:
    return url_matter_classifier.get_stats()


def train_on_url_matter_feedback(
    text: str = "",
    label: Any = 0,
    trap_type: Optional[str] = None,
    modality: Optional[str] = None,
    source: Optional[str] = None,
    ocr_text: Optional[str] = None,
    qr_payload: Optional[str] = None,
    url: Optional[str] = None,
    sha256: Optional[str] = None,
    file_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Adds/updates sample in url_matter_dataset.json, retrains, saves, and hot-reloads."""
    normalized_text = normalize_matter_payload(text or "")
    clean_qr = normalize_matter_payload(qr_payload or "")
    clean_url = normalize_matter_payload(url or "")
    clean_ocr = normalize_matter_payload(ocr_text or "")
    clean_sha = " ".join((sha256 or "").strip().lower().split())
    clean_file = " ".join((file_name or "").strip().split())

    if not normalized_text:
        parts: List[str] = []
        for candidate in (clean_qr, clean_url, clean_ocr):
            if candidate and not any(candidate.lower() in existing.lower() for existing in parts):
                parts.append(candidate)
        normalized_text = normalize_matter_payload("\n".join(parts))

    if len(normalized_text) < 4:
        if clean_qr:
            normalized_text = f"qr:{clean_qr}"
        elif clean_url:
            normalized_text = f"url:{clean_url}"
        elif clean_sha:
            normalized_text = f"visual_sha256:{clean_sha[:32]}"
        elif clean_file:
            normalized_text = f"visual_image:{clean_file}"

    if len(normalized_text) < 4:
        raise ValueError(
            "Training input requires text, OCR text, QR payload/URL, or image SHA-256 hash (at least 4 characters)."
        )

    numeric_label = _normalize_label(label)
    if numeric_label == 0:
        resolved_trap = "safe_official_resource"
    elif trap_type and trap_type.strip() in SCAM_TRAP_TYPES:
        resolved_trap = trap_type.strip()
    else:
        resolved_trap = url_matter_classifier.detect_trap_type(
            normalized_text, scam_probability=0.95
        )

    rows = _load_dataset_rows()
    norm_key = normalized_text.lower()
    sample_added = False
    sample_updated = False
    resolved_modality = (modality or "").strip() or None

    for row in rows:
        existing_key = normalize_matter_payload(str(row.get("text", ""))).lower()
        if existing_key == norm_key:
            row["text"] = normalized_text
            row["label"] = numeric_label
            row["trap_type"] = resolved_trap
            row["source"] = "user_feedback"
            if resolved_modality:
                row["modality"] = resolved_modality
            if clean_sha:
                row["sha256"] = clean_sha
            sample_updated = True
            break

    if not sample_updated:
        new_row: Dict[str, Any] = {
            "text": normalized_text,
            "label": numeric_label,
            "trap_type": resolved_trap,
            "source": "user_feedback",
        }
        if resolved_modality:
            new_row["modality"] = resolved_modality
        if clean_sha:
            new_row["sha256"] = clean_sha
        rows.append(new_row)
        sample_added = True

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    prev_total = int(url_matter_classifier.get_stats().get("total_samples") or len(rows))
    prev_model_version = str(
        url_matter_classifier.get_stats().get("model_version") or "url-matter-ml-v3"
    )
    metrics = train_and_save_url_matter_model()
    url_matter_classifier.reload()

    # Immediately invalidate URL caches for all URLs present in the trained sample
    cache_targets = list(extract_embedded_urls(normalized_text))
    if normalized_text.lower().startswith(("http://", "https://", "www.")):
        cache_targets.append(normalized_text)
    for target_u in dict.fromkeys(cache_targets):
        invalidate_live_url_metadata(target_u)
        url_reputation_client.invalidate_url(target_u)

    loaded_model_version = str(
        url_matter_classifier.get_stats().get("model_version")
        or metrics.get("model_version")
        or "url-matter-ml-v3"
    )
    new_total = int(metrics["total_samples"])
    if sample_updated or prev_total == new_total:
        training_message = f"Updated existing sample ({new_total} total). Input re-scored."
    else:
        training_message = (
            f"Trained as {'SCAM' if numeric_label == 1 else 'SAFE'} ({prev_total} -> {new_total} samples). Input re-scored."
        )

    return {
        "status": "retrained",
        "sample_added": sample_added,
        "sample_updated": sample_updated,
        "training_message": training_message,
        "label": numeric_label,
        "trap_type": resolved_trap,
        "trainable_payload": normalized_text,
        "training_status": {
            "feedback_received": True,
            "feedback_saved": True,
            "model_retrained": True,
            "model_version_updated": loaded_model_version != prev_model_version,
            "previous_model_version": prev_model_version,
            "model_version": loaded_model_version,
            "updated_model_loaded": url_matter_classifier.pipeline is not None,
            "total_samples": metrics["total_samples"],
            "unique_samples": metrics["unique_samples"],
            "duplicate_count": metrics["duplicate_count"],
            "user_trained_samples": metrics["user_trained_samples"],
        },
        "metrics": metrics,
    }
