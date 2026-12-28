"""Data-Driven Full Matter + Embedded URL Scam ML Classifier, Structured Evidence Engine & Continuous Training."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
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
_TRAINING_LOCK = threading.RLock()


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


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        _safe_replace(tmp_path, target_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _validate_url_matter_candidate(
    model_path: Path,
    metrics_path: Path,
    heldout_metrics: Optional[Dict[str, Any]],
) -> None:
    import joblib  # type: ignore

    if heldout_metrics is not None and int(heldout_metrics.get("leakage_overlap_count") or 0) > 0:
        raise ValueError(
            f"Candidate rejected: held-out leakage detected ({heldout_metrics.get('leakage_overlap_count')} overlapping samples)."
        )
    loaded = joblib.load(model_path)
    if not isinstance(loaded, dict):
        raise ValueError("Candidate rejected: model artifact is not a dictionary.")
    for key in ("pipeline", "scam_trap_labels", "metrics"):
        if key not in loaded or loaded[key] is None:
            raise ValueError(f"Candidate rejected: missing required artifact key '{key}'.")
    pipeline = loaded["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Candidate rejected: pipeline lacks predict_proba().")
    classes = set(getattr(pipeline, "classes_", []))
    if not {0, 1}.issubset(classes):
        raise ValueError(f"Candidate rejected: expected classes {{0, 1}}, got {sorted(classes)}.")
    with metrics_path.open("r", encoding="utf-8") as mf:
        parsed_metrics = json.load(mf)
    if not isinstance(parsed_metrics, dict) or "model_version" not in parsed_metrics:
        raise ValueError("Candidate rejected: invalid metrics JSON.")

URL_EXTRACT_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\]\)]+", re.IGNORECASE
)

SCAM_TRAP_TYPES = (
    "paid_course_certificate_trap",
    "fake_job_internship_trap",
    "lookalike_redirect_phishing",
    "otp_credential_scam",
    "qr_otp_payment_trap",
    "digital_arrest_impersonation",
)

SHORTENER_DOMAINS = frozenset(
    {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "is.gd", "rebrand.ly", "goo.gl", "rb.gy", "shorturl.at"}
)

_SENSITIVE_ITEM_PATTERN = (
    r"(?:(?:banking|bank|online|net\s*banking|login|account|profile|uan|security|atm|upi|6-digit|4-digit|sms|aadhaar|verification|sensitive|these)\s+)?"
    r"(?:credentials?|login\s+details|account\s+details|bank(?:ing)?\s+details|card\s+details|net\s*banking\s+details|sensitive\s+details|details|"
    r"passwords?|passcodes?|m-?pins?|upi\s*pins?|atm\s*pins?|pins?|cvv|one[- ]time\s*passwords?|otps?|card\s+numbers?|"
    r"customer\s+ids?|employee\s+ids?|emp\s+ids?|staff\s+ids?|corporate\s+ids?|user\s*names?|user\s*ids?)"
)

_SENSITIVE_CORE_NO_GENERIC_DETAILS = (
    r"(?:(?:banking|bank|online|net\s*banking|login|account|profile|uan|security|atm|upi|6-digit|4-digit|sms|aadhaar|verification)\s+)?"
    r"(?:credentials?|login\s+details|account\s+details|bank(?:ing)?\s+details|card\s+details|net\s*banking\s+details|sensitive\s+details|"
    r"passwords?|passcodes?|m-?pins?|upi\s*pins?|atm\s*pins?|pins?(?!\s*code)|cvv|one[- ]time\s*passwords?|otps?|card\s+numbers?|"
    r"customer\s+ids?|employee\s+ids?|emp\s+ids?|staff\s+ids?|corporate\s+ids?|user\s*names?|user\s*ids?)"
)

_ITEM_LIST_SEP = r"(?:\s*,\s*(?:or|and|mariyu|leda|leka)\s+|\s*,\s*|\s+(?:or|and|mariyu|leda|leka)\s+)"

_SENSITIVE_ITEM_LIST = (
    rf"(?:(?:your|mee|mi|the|an?)\s+)?{_SENSITIVE_ITEM_PATTERN}"
    rf"(?:{_ITEM_LIST_SEP}(?:(?:your|mee|mi|the|an?)\s+)?{_SENSITIVE_ITEM_PATTERN})*"
)

_SENSITIVE_CORE_LIST = (
    rf"(?:(?:your|mee|mi|the|an?)\s+)?{_SENSITIVE_CORE_NO_GENERIC_DETAILS}"
    rf"(?:{_ITEM_LIST_SEP}(?:(?:your|mee|mi|the|an?)\s+)?{_SENSITIVE_CORE_NO_GENERIC_DETAILS})*"
)

_TELUGU_PROHIBITION_VERBS = (
    r"(?:(?:share|send|enter|type|submit|forward|provide|disclose|pass)\s+)?"
    r"(?:cheppakandi|chepakandi|ivvakandi|ivakandi|cheyakandi|cheyyakandi|"
    r"chesukokandi|cheppoddu|ivvoddu|cheyoddu|cheyyoddu|pampakandi|"
    r"pampinchakandi|pampoddu|pettakandi|cheyaddu|ivvaddu|pampaddu|pettavaddu|"
    r"cheyavaddu|cheyakudadu|cheyyakudadu|ivvakudadu|ivva\s+kudadu|"
    r"cheppakudadu|cheppa\s+kudadu|pampakudadu|pampa\s+kudadu|pettukokandi)"
)

_WARNING_INTERVENING_BRIDGE = (
    r"(?:(?:(?!\b(?:never|not|don't|avoid|no)\b)[a-z0-9-]+\s+){1,5}?"
    r"(?:along\s+with|as\s+well\s+as|together\s+with|plus|and|with)\s+)?"
)

_SAFETY_WARNING_RE = re.compile(
    rf"(?:"
    # Institution disclaimers ("Our bank will never ask...", "Banks do not ask for your OTP...")
    rf"(?:[a-z]+\s+){{0,5}}?(?:will\s+never|do\s+not|does\s+not|won't|don't|cannot|never)(?:\s+ever)?\s+"
    rf"(?:ask|asks|call|calls|text|texts|request|requests|tell|tells|email|emails|sms|message|require)"
    rf"(?:\s+asking)?(?:\s+you)?(?:\s+to\s+(?:disclose|share|provide|give|send|enter|reveal|submit|log\s*in(?:\s+(?:with|using))?|sign\s+in(?:\s+(?:with|using))?|authenticate(?:\s+(?:with|using))?))?(?:\s+for)?\s+"
    rf"{_WARNING_INTERVENING_BRIDGE}{_SENSITIVE_ITEM_LIST}|"
    # Direct imperatives ("Never share your OTP", "Do not disclose them", "Never click X or share your PIN")
    rf"(?:never(?:\s+ever)?|do\s+not|don't|must\s+not|should\s+not)\s+"
    rf"(?:(?:click|open|tap|follow|download|install|respond\s+to|reply\s+to|trust|visit)"
    rf"(?:(?!\b(?:but|however|instead|otherwise)\b)[^.;!?\n]){{0,55}}?\b(?:or|and|nor)\s+)?"
    rf"(?:share|disclose|reveal|give|provide|send|tell|forward|read\s+out|enter|submit|type|log\s*in(?:\s+(?:with|using))?|sign\s+in(?:\s+(?:with|using))?|authenticate(?:\s+(?:with|using))?)\s+"
    rf"(?:it|this|them|such\s+details|those|that|{_WARNING_INTERVENING_BRIDGE}{_SENSITIVE_ITEM_LIST})"
    rf"(?:\s+(?:with|to)\s+(?:anyone|strangers|callers?|unknown\s+\w+))?(?:\s+(?:via|on|through)\s+(?:external|unknown|unverified)\s+(?:links?|sites?|urls?|forms?))?|"
    rf"(?:avoid|stop|refrain\s+from|without)\s+"
    rf"(?:sharing|disclosing|revealing|giving|providing|sending|telling|entering|submitting|typing|logging\s+in(?:\s+(?:with|using))?|signing\s+in(?:\s+(?:with|using))?|authenticating(?:\s+(?:with|using))?)\s+"
    rf"(?:it|this|them|these|{_WARNING_INTERVENING_BRIDGE}{_SENSITIVE_ITEM_LIST})(?:\s+(?:with|to)\s+anyone)?|"
    rf"(?:never(?:\s+ever)?|do\s+not|don't|avoid|stop|without)\s+[^.;!?\n]{{0,55}}?\b"
    rf"(?:by|upon|after|through|via|into)\s+(?:entering|re-?entering|sharing|providing|giving|sending|submitting|typing|confirming|disclosing|replying(?:\s+with)?)\s+"
    rf"{_WARNING_INTERVENING_BRIDGE}{_SENSITIVE_ITEM_LIST}|"
    rf"(?:keep|protect|safeguard|guard|secure)\s+{_SENSITIVE_ITEM_LIST}"
    rf"(?:\s+(?:confidential|secret|private|safe))?|"
    rf"(?:do\s+not|don't|never)\s+(?:enter|use)\s+(?:your\s+)?(?:upi\s*pin|pin)\s+to\s+(?:receive|claim)|"
    # Passive prohibition & educational security definitions ("OTPs should never be shared", "OTP is strictly confidential")
    rf"{_SENSITIVE_ITEM_LIST}\s+(?:should|must)\s+(?:never|not)\s+be\s+"
    rf"(?:shared|disclosed|revealed|given|provided|sent|entered|told|forwarded|submitted)|"
    rf"{_SENSITIVE_ITEM_LIST}\s+(?:is|are|helps?|serves?\s+as)\s+[^.;!?\n]{{0,80}}?"
    rf"\b(?:confidential|private|secret|temporary|one[- ]time|two[- ]factor|2fa|multi[- ]factor|mfa|authentication|"
    rf"security\s+(?:code|pin|feature|layer|measure)|never\s+(?:shared|required|needed|asked|used\s+to\s+receive)|"
    rf"for\s+(?:your\s+)?(?:own|personal|security|verification|authentication)\s+(?:use|login|only)?|"
    rf"authoriz(?:e|ing)\s+outgoing|protect(?:s|ing)?\s+(?:your\s+)?(?:account|users?|transactions?)|prevent(?:ing)?\s+(?:fraud|unauthorized))\b|"
    rf"\b(?:two[- ]factor|2fa|multi[- ]factor|mfa)\s+authentication\b[^.;!?\n]{{0,45}}?(?:uses?|sends?|generates?|relies\s+on)\s+{_SENSITIVE_ITEM_LIST}|"
    # Anti-scam warnings & third-person fraud-awareness descriptions ("Scammers often ask for OTP...", "Beware of anyone asking...")
    rf"(?:if\s+anyone\s+asks(?:\s+you)?(?:\s+to\s+(?:share|disclose|provide|give|send|tell))?(?:\s+for)?|"
    rf"beware\s+of\s+(?:anyone|calls?|messages?|scammers?|fraudsters?)\s+(?:asking|trying\s+to\s+\w+)\s+for)\s+"
    rf"{_SENSITIVE_ITEM_LIST}|"
    rf"\b(?:scammers?|fraudsters?|phishers?|cyber\s*criminals?|attackers?|con\s*artists?|mosagallu)\b[^.;!?\n]{{0,95}}?"
    rf"(?:ask(?:ing)?(?:\s+you)?(?:\s+for)?|steal(?:ing)?|harvest(?:ing)?|collect(?:ing)?|trick\s+(?:you|users?|people|victims?)\s+into\s+(?:sharing|giving|sending|entering)|"
    rf"adugutaru|adugutunnaru|adagavachu|dongilistaru|cheppamani\s+adugutaru)\s*"
    rf"{_SENSITIVE_ITEM_LIST}"
    rf"(?:\s+(?:by|through|using|with|under)\s+(?:creating|using|fake)?\s*[^.;!?\n]{{0,35}}?\b(?:panic|urgency|urgent\s+\w+|pressure|fear|deadlines?)\b)?|"
    # Telugu-English ("Teluglish") protective warnings & negated institution disclaimers
    rf"(?:\b(?:evariki|evaritho|evarikaina|asalu|assalu|eppudu|epudu|jagratta)\b[^.;!?\n]{{0,28}}?)?"
    rf"{_SENSITIVE_ITEM_LIST}(?:[^.;!?\n]{{0,65}}?)\b{_TELUGU_PROHIBITION_VERBS}\b|"
    rf"\b(?:bank|banks?|police|sbi|hdfc|icici|axis|kotak|pnb|trai|cbi|ed|customs|rbi|college|support|staff|adhikarulu|officers?|officials?|vallu|vaallu)\b[^.;!?\n]{{0,65}}?"
    rf"(?:epudu|eppudu|eppatiki|asalu|assalu|kuda|kooda)?\s*{_SENSITIVE_ITEM_LIST}(?:[^.;!?\n]{{0,40}}?)\b(?:adagaru|adagaaru|adugaru|adugaaru|adagadu|adagaledu|koraru)\b"
    rf")",
    re.IGNORECASE,
)

_REQUEST_MODIFIERS = (
    r"(?:(?:all|any|the|your|my|our|current|latest|new|registered|exact|active|valid|secret|personal|mee|mi)\s+)*"
)

_INTERVENING_OBJ_BRIDGE = (
    r"(?:(?:(?!\b(?:never|not|don't|avoid|no)\b)[a-z0-9-]+\s+){1,9}?"
    r"(?:along\s+with|as\s+well\s+as|together\s+with|with|plus|and|,|&)\s+)"
)

_REQUEST_VERB_PATTERN = (
    r"(?:"
    r"asked(?:\s+(?:me|us|you))?\s+(?:to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose|confirm|log\s*in\s+(?:with|using)|sign\s+in\s+(?:with|using)|authenticate\s+(?:with|using))|for)|"
    r"asking(?:\s+(?:me|us|you))?\s+(?:to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose|log\s*in\s+(?:with|using)|sign\s+in\s+(?:with|using)|authenticate\s+(?:with|using))|for)|"
    r"(?:told|instructed|forced|pressured|wanted)\s+(?:me|us|you)\s+to\s+(?:reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text))?)?\s+with|share|provide|give|send|forward|tell|read\s+out|enter|submit|disclose|log\s*in\s+(?:with|using)|sign\s+in\s+(?:with|using)|authenticate\s+(?:with|using))|"
    r"demanded(?:\s+(?:my|your|our|the))?|"
    r"(?:requires?|need)(?:\s+your)?|"
    r"reply(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text|alert|notice)|back|here))?\s+with|"
    r"respond(?:\s+(?:to\s+(?:this\s+)?(?:message|sms|email|text)|back|here))?\s+with|"
    r"(?:by|upon|after|through|via)\s+(?:entering|re-?entering|sharing|providing|giving|sending|submitting|typing|confirming|disclosing|replying(?:\s+with)?|logging\s+in\s+(?:with|using)|signing\s+in\s+(?:with|using)|authenticating\s+(?:with|using))|"
    r"(?:log\s*in|sign\s+in|authenticate)(?:\s+now)?\s+(?:with|using)|"
    r"(?:share|send|enter|type|submit|confirm|verify|reply|forward|pass|provide|disclose)\s+(?:cheyandi|cheyyandi|cheyi|chey)|"
    r"cheppandi|cheppu|ivvandi|ivvu|pampandi|pampinchandi|pampu|"
    r"provide|share|give|send(?:\s+(?:us|me|back))?|forward|tell(?:\s+me|\s+us)?|read\s+out|enter|submit|confirm|verify|update|type|disclose|re-?enter"
    r")"
)

_ACTIVE_CRED_REQUEST_RE = re.compile(
    rf"\b{_REQUEST_VERB_PATTERN}\s+(?:{_INTERVENING_OBJ_BRIDGE})?{_REQUEST_MODIFIERS}{_SENSITIVE_CORE_NO_GENERIC_DETAILS}(?:{_ITEM_LIST_SEP}{_REQUEST_MODIFIERS}{_SENSITIVE_CORE_NO_GENERIC_DETAILS})*",
    re.IGNORECASE,
)

# SOV mixed-language (Telugu-English) credential harvesting: "<items> [fillers] <imperative/reported verb>"
_SOV_REQUEST_VERBS = (
    r"(?:"
    r"(?:share|send|enter|type|submit|confirm|verify|reply|forward|pass|update|disclose|provide)\s+(?:cheyandi|cheyyandi|cheyi|chey|cheyamannaru)|"
    r"cheppandi|cheppu|cheppamannaru|ivvandi|ivvu|pampandi|pampinchandi|pampu|pettandi|pettu|"
    r"(?:ivvamani|pampamani|cheppamani|enter\s+cheyamani|share\s+cheyamani)\s+(?:adigaru|chepparu)"
    r")"
)
_SOV_FILLER_TOKEN = (
    r"(?:"
    r"ventane|ventaney|ippude|ippudey|ipude|immediately|urgently|tvaraga|twaraga|thvaraga|dayachesi|please|"
    r"verification\s+kosam|verify\s+cheyadaniki|kosam|koraku|"
    r"link\s+lo|message\s+lo|sms\s+lo|whatsapp\s+lo|call\s+lo|chat\s+lo|form\s+lo|app\s+lo|portal\s+lo|reply\s+lo|"
    r"ikkada|akkada|naaku|naku|maaku|maku|number|details|ni|nu|lo|ki|ku|tho"
    r")"
)
_SOV_CRED_REQUEST_RE = re.compile(
    rf"\b{_SENSITIVE_CORE_LIST}(?:\s+{_SOV_FILLER_TOKEN}){{0,6}}\s+{_SOV_REQUEST_VERBS}\b",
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
    r"\b(?:bank\s+account|account|card|sim|upi|mobile\s+number)\s+(?:block|suspend|freeze|close|deactivate)\s+(?:avutundi|avtundi|avthundi|ayipothundi|ayipotundi|aindi|ayindi|chestaru|chestamu|cheyabadindi)\b",
    r"\b(?:card|account|sim)\s+freeze\s+(?:avutundi|avtundi|avthundi|ayipothundi|chestaru|chestamu)\b",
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
    r"\b\d+\s*(?:nimishalalo|gantalalo|hours?\s+lo|mins?\s+lo)\b",
    r"\b(?:ventane|ventaney|ippude|ippudey|ipude|tvaraga|twaraga|thvaraga|alasyam\s+cheyakunda)\b",
    r"\blast\s+(?:warning|chance)\b",
    r"\bfinal\s+warning\b",
)

_NEGATED_FEE_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:no|zero|nil|without(?:\s+paying)?(?:\s+any)?|free\s+of|waived(?:\s+off)?|exempt(?:ed)?\s+from|"
    r"never\s+(?:pay|paying|charge(?:s|d)?|ask(?:s|ed)?\s+for|require(?:s|d)?|demand(?:s|ed)?)|do\s+not\s+pay|don't\s+pay)\s*"
    r"(?:(?:any|upfront|hidden|extra|additional|application|registration|exam(?:ination)?|tuition|course|training|internship|job)\s+)*$"
    r")",
    re.IGNORECASE,
)

_NEGATED_FEE_SUFFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:is|are|will)\s+(?:not\s+(?:required|needed|necessary|applicable|charged)|waived(?:\s+off)?)|"
    r"not\s+(?:required|needed|necessary|applicable)|"
    r"(?:(?:emi|em|asalu|assalu|kuda|kooda|okavela)\s+)*"
    r"(?:ledu|levu|akkarledu|avasarledu|avasaram\s+ledu|"
    r"(?:pay|transfer|send)\s+(?:cheyakandi|cheyyakandi|cheyoddu|cheyaddu)|"
    r"ivvakandi|ivvoddu|pampakandi|pampoddu|kattakandi|kattoddu)"
    r")\b",
    re.IGNORECASE,
)

_PAYMENT_DEMAND_PATTERNS = (
    r"\b(?:verification|processing|kyc|registration|certificate|training|onboarding|exam(?:ination)?|tuition|semester|hostel|mess|convocation|college|university|academic|library|lab(?:oratory)?|condonation|revaluation|portal|kit|security|activation|penalty|nominal|token|settlement|bail|clearance|application|internship|job|interview|placement|joining|hiring|shortlisting|assessment|background\s+check|slot\s+(?:booking|reservation)|seat\s+(?:booking|reservation)|document\s+verification|stipend\s+activation|course|workshop|bootcamp)\s+(?:fee|fees|deposit|charge|charges|amount|fund|funds|dues|challan)\b",
    r"\b(?:escrow|safe\s+custody|verification|settlement|bail|clearance)\s+(?:account|amount|fund|transfer|deposit)s?\b",
    r"\b(?:pay|transfer|send|deposit|remit|submit)(?:\s+(?:an?\s+)?(?:online\s+)?(?:amount|fee|fees|sum|total|dues|deposit)(?:\s+of)?)?\s+(?:rs\.?|inr|₹)\s*\d+(?:[.,]\d+)?",
    r"\b(?:pay|submit|remit|deposit)\s+(?:the\s+|your\s+)?(?:fee|fees|dues)\b",
    r"\b(?:transfer|deposit|send|wire|remit)\s+(?:rs\.?|inr|₹|money|funds?|amount|balance)\b[^.;!?\n]{0,45}?\b(?:escrow|safe\s+custody|rbi|cbi|ed|court|police|verification|clearance|settlement|bail)\b",
    r"\b(?:fee|fees|deposit|charge|charges|dues)\s+(?:of|is|:)?\s*(?:rs\.?|inr|₹)\s*\d+(?:[.,]\d+)?",
    r"\b(?:rs\.?|inr)\s*\d+(?:[.,]\d+)?\s+(?:application|internship|job|course|training|tuition|semester|exam(?:ination)?|registration|verification|processing|kyc|penalty|deposit|fee|fees|charge|charges|settlement|bail)\b|₹\s*\d+(?:[.,]\d+)?\s+(?:application|internship|job|course|training|tuition|semester|exam(?:ination)?|registration|verification|processing|kyc|penalty|deposit|fee|fees|charge|charges|settlement|bail)\b",
    r"(?:\b(?:rs\.?|inr)|₹)\s*\d+(?:[.,]\d+)?[^.;!?\n]{0,60}?\b(?:pay\s+chey?andi|pay\s+cheyyandi|pampandi|pampinchandi|ivvandi|kattandi|kattali|deposit\s+cheyandi|transfer\s+cheyandi|send\s+cheyandi|gpay\s+cheyandi|phonepe\s+cheyandi)\b",
    r"\b(?:registration|enrollment|slot|seat|offer|internship|job|interview|placement|joining|hiring|shortlisting|verification|processing|clearance)\s+(?:kosam|koraku)\s+(?:\b(?:rs\.?|inr)|₹)\s*\d+(?:[.,]\d+)?",
    r"\b(?:fee|fees|deposit|amount|charges?|dues)\s+(?:pay\s+chey?andi|pay\s+cheyyandi|pampandi|ivvandi|kattandi|transfer\s+cheyandi)\b",
    r"\b(?:escrow|safe\s+custody|verification|clearance|settlement|bail)\s+account\s+(?:ki|lo)\s+(?:pampandi|transfer\s+cheyandi|deposit\s+cheyandi)\b",
)

_ACADEMIC_OFFICIAL_ALLOWLIST = frozenset(
    {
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

_INSTITUTIONAL_FEE_TERM_RE = re.compile(
    r"\b(?:"
    r"tuition|semester|examination|exam|supplementary(?:\s+exam)?|revaluation|"
    r"condonation|hostel|mess|convocation|college|university|academic|library|"
    r"lab(?:oratory)?|bus|transport|campus|proctored\s+exam"
    r")\s+(?:fee|fees|dues|challan|payment|registration)\b",
    re.IGNORECASE,
)

_INSTITUTIONAL_NOTICE_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"examination\s+branch|controller\s+of\s+examinations|academic\s+(?:section|office|council|calendar)|"
    r"accounts\s+(?:section|office)|finance\s+office|registrar(?:'s\s+office)?|dean\s+(?:academics|students)|"
    r"university\s+(?:portal|student\s+portal)|student\s+(?:portal|erp|roll\s+number)|college\s+(?:portal|notice|office)|"
    r"erp\s+portal|hall\s+ticket|roll\s+no\.?|roll\s+number|ht\s*no\.?|challan|"
    r"b\.?\s*tech|m\.?\s*tech|b\.?\s*e\.?|m\.?\s*e\.?|m\.?\s*b\.?\s*a|m\.?\s*c\.?\s*a|b\.?\s*sc|b\.?\s*com|"
    r"autonomous\s+institute|affiliated\s+to|university|college|institute\s+of\s+technology"
    r")\b",
    re.IGNORECASE,
)

_JOB_RECRUITMENT_FEE_RE = re.compile(
    r"\b(?:"
    r"(?:internship|job|interview|placement|joining|hiring|shortlisting|assessment|onboarding|"
    r"slot\s+(?:booking|reservation)|seat\s+(?:booking|reservation)|offer\s+letter|appointment\s+letter|"
    r"background\s+check|stipend\s+activation|laptop(?:\s+security)?)\s+(?:fee|fees|deposit|charge|charges|amount)"
    r"|application\s+(?:fee|fees|charge|charges)"
    r")\b",
    re.IGNORECASE,
)

_JOB_RECRUITMENT_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"internship|intern\s+role|job\s+(?:offer|opening|role|application|interview|vachindi|confirm|kosam|registration|apply|slot)|"
    r"(?:job|internship|candidate)[^.;!?\n]{0,28}\b(?:shortlist(?:ed)?|selected|confirm|offer\s+letter)|"
    r"hiring|shortlisted|selected\s+for|offer\s+letter|appointment\s+letter|"
    r"stipend|salary|ctc|placement\s+(?:drive|offer|cell)|recruiter|hr\s+(?:team|manager|round)|"
    r"work\s+from\s+home|part-?time\s+job|remote\s+(?:job|role|internship)"
    r")\b",
    re.IGNORECASE,
)

_COURSE_TRAINING_FEE_RE = re.compile(
    r"\b(?:"
    r"(?:course|training|certificate|certification|bootcamp|workshop|masterclass|server\s+activation|"
    r"documentation|handling)(?:\s+(?:registration|release|issuance|processing))?\s+(?:fee|fees|charge|charges|deposit|amount)"
    r")\b",
    re.IGNORECASE,
)

_COURSE_TRAINING_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"course|training\s+program|certification|certificate|bootcamp|workshop|crash\s+course|masterclass"
    r")\b",
    re.IGNORECASE,
)

_COURSE_TRAP_RED_FLAG_RE = re.compile(
    r"\b(?:"
    r"assured\s+(?:internship|job|placement)|100%\s+(?:placement|job)\s+guarantee|job\s+guarantee|"
    r"(?:job|placement|internship)\s+(?:guarantee|confirm|istam|istamu|isthamu)|"
    r"free\s+(?:ga\s+)?(?:course|internship|certification|certificate)|"
    r"first[- ]come[- ]first[- ]serv(?:e|ed)|limited\s+(?:seats|slots)|seats\s+filling|"
    r"last\s+call|confirm\s+(?:your\s+)?(?:slot|seat|certificate)|"
    r"whatsapp|telegram|dm\s+(?:us|me|now)"
    r")\b",
    re.IGNORECASE,
)

_INFORMAL_PAYMENT_CHANNEL_RE = re.compile(
    r"(?:"
    r"\b(?:personal\s+upi|send\s+(?:(?:money|rs\.?|inr|₹|\d+|fees?|amount)[^.;!?\n]{0,20})?(?:via|to|on)\s+(?:whatsapp|telegram|gpay|phonepe|paytm|upi)|"
    r"pay\s+(?:(?:rs\.?|inr|₹|\d+|fees?|amount)[^.;!?\n]{0,20})?(?:to|via|on)\s+(?:this\s+)?(?:whatsapp|telegram|personal\s+number|qr\s*(?:code)?|gpay|phonepe|paytm)|"
    r"(?:personal\s+)?(?:gpay|phonepe|paytm|upi(?:\s+id)?|whatsapp|telegram)\s+(?:lo|dwara|ki)\s+(?:pay\s+chey?andi|payment\s+pampandi|pampandi|send\s+cheyandi|ivvandi|screenshot\s+pampandi)|"
    r"share\s+payment\s+screenshot(?:\s+(?:on|in)\s+(?:whatsapp|telegram))?)\b|"
    r"[a-z0-9._-]{2,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|paytm|ibl|axl|upi)\b"
    r")",
    re.IGNORECASE,
)

_COERCIVE_URGENCY_WORDS = frozenset(
    {
        "immediately",
        "urgently",
        "urgent",
        "right now",
        "right away",
        "last warning",
        "last chance",
        "final warning",
        "verify your account",
        "verify your account immediately",
        "using the link below",
        "ventane",
        "ventaney",
        "ippude",
        "ippudey",
        "ipude",
        "tvaraga",
        "twaraga",
        "thvaraga",
        "alasyam cheyakunda",
    }
)

_OTHER_COERCION_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:qr\s*code|scan\s+(?:this\s+)?qr|collect\s+request|approve\s+(?:the\s+)?collect)\b", "qr_collect"),
    (r"\b(?:anydesk|teamviewer|quicksupport|rustdesk)\b", "remote_access"),
    (r"\b(?:whatsapp\s+group|telegram\s+group|(?:whatsapp|telegram)\s+lo\s+(?:join\s+avvandi|add\s+cheyandi)|add\s+\d+(?:\s*-\s*\d+)?\s+friends|invite\s+\d+(?:\s*-\s*\d+)?\s+friends|without\s+interview)\b", "group_or_no_interview"),
    (r"\.apk\b", "apk_file"),
    (r"\b(?:cashback|lottery|reward\s+won|prize)\b", "reward_bait"),
    (
        r"\b(?:congratulations|congrats|you(?:'ve|\s+have)?\s+won|selected\s+(?:for|as)|claim(?:\s+your|\s+now|\s+here)?|unlock(?:\s+your|\s+now|\s+here)?|collect\s+(?:now|here|your\s+(?:prize|reward|cashback|winnings))|spin\s+(?:and|&|to)|scratch\s+(?:and|&|to))"
        r"[^.;!?\n]{0,55}?\b(?:gift\s*(?:cards?|box(?:es)?|hampers?|vouchers?)|shopping\s*vouchers?|hampers?|vouchers?|coupons?|lucky\s+draws?|(?:festival|festive|diwali|christmas|new\s+year|sankranti|pongal|holi)\s+(?:gifts?|rewards?|prizes?))\b",
        "reward_bait",
    ),
    (
        r"\bfree\s+(?:(?:rs\.?|inr|₹)\s*\d+(?:[.,]\d+)?\s+)?(?:gift\s*(?:cards?|box(?:es)?|hampers?|vouchers?)|shopping\s*vouchers?|vouchers?|coupons?|hampers?|lucky\s+draws?)\b",
        "reward_bait",
    ),
    (
        r"\b(?:gift\s*(?:cards?|box(?:es)?|hampers?|vouchers?)|shopping\s*vouchers?|hampers?|vouchers?|coupons?|lucky\s+draws?|(?:festival|festive|diwali|christmas|new\s+year|sankranti|pongal|holi)\s+(?:gifts?|rewards?|prizes?))"
        r"[^.;!?\n]{0,45}?\b(?:won|winner|claim(?:\s+now|\s+here|\s+your)?|unlock(?:\s+now|\s+here)?|collect\s+now|worth\s+(?:rs\.?|inr|₹)\s*\d+|(?:processing|handling|delivery|shipping)\s+fees?)\b",
        "reward_bait",
    ),
    (
        r"\b(?:lucky\s+draws?|spin\s+(?:the\s+)?wheel|scratch\s+(?:and|&)\s+win|scratch\s+cards?)\b"
        r"[^.;!?\n]{0,40}?\b(?:winner|won|claim|free|prize|gift|voucher|coupon|hamper|bonus)\b",
        "reward_bait",
    ),
    (
        r"\b(?:(?:payment|fee|fees|amount|money|deposit|charges?)\s+(?:chey?akapot(?:e|he)|kattakapot(?:e|he)|ivvakapot(?:e|he)|pampakapot(?:e|he)|pay\s+chey?akapot(?:e|he))|"
        r"(?:if|unless)\s+(?:you\s+)?(?:do\s+not|don't|fail\s+to)\s+(?:pay|transfer|send|deposit)(?:\s+(?:the\s+)?(?:fee|fees|amount|payment))?)"
        r"[^.;!?\n]{0,35}?\b(?:offer|seat|slot|selection|internship|job|admission)\s+(?:will\s+be\s+)?(?:cancel(?:led|ed)?(?:\s+(?:avutundi|avtundi|avthundi|ayipotundi|ayipothundi|chestaru|chestamu))?|revoked|forfeited)\b",
        "offer_cancellation",
    ),
    (
        r"\bdigital\s+arrest\b|\b(?:non[- ]bailable|arrest)\s+warrant\b|\barrest\s+(?:avutundi|avtundi|chestaru|chestamu|cheyabadutundi)\b|"
        r"\b(?:money\s+laundering|pmla\s+case|fema\s+violation|narcotics\s+parcel|illegal\s+parcel|drugs\s+parcel|hawala)\b|"
        r"\b(?:stay\s+on\s+(?:skype|zoom|whatsapp\s+)?video\s*call|video\s*call\s+(?:lo\s+undandi|cut\s+chey?akandi)|do\s+not\s+disconnect|under\s+(?:virtual|digital)\s+(?:custody|surveillance)|keep\s+camera\s+on|do\s+not\s+inform\s+(?:anyone|family)|(?:family|evariki)\s+ki\s+cheppakandi)\b|"
        r"\bfir\s+(?:has\s+been\s+)?(?:filed|registered)\b|\bseize\s+your\s+(?:bank\s+)?accounts?\b",
        "extortion",
    ),
]

_AUTHORITY_IMPERSONATION_PATTERNS: List[Tuple[str, str]] = [
    (r"\bcbi\b|\bcentral\s+bureau\s+of\s+investigation\b", "CBI"),
    (r"\benforcement\s+directorate\b|\b(?:ed|pmla)\s+(?:case|notice|summons|officer|investigation|department|raids?)\b", "ED / Enforcement Directorate"),
    (r"\b(?:mumbai|delhi|hyderabad|bengaluru|cyber|crime\s+branch|local|state)\s+police\b|\bcyber\s*crime(?:\s+cell|\s+police)?\b|\bcyber\s*cell\b|\bpolice\s+(?:station|officer|inspector|commissioner|notice|department|case|warrant|arrest|adhikarulu|nundi|vallu)\b", "Police / Cyber Crime"),
    (r"\bsupreme\s+court\b|\bhigh\s+court\b|\bmagistrate\s+court\b|\bjudicial\s+custody\b", "Court / Judiciary"),
    (r"\bcustoms\s+(?:department|officer|clearance|parcel|seizure|duty)\b|\bnarcotics(?:\s+control\s+bureau)?\b|\bncb\b", "Customs / NCB"),
    (r"\btrai\b", "TRAI"),
    (r"\brbi\b|\breserve\s+bank\b", "RBI"),
    (r"\bincome\s+tax\b", "Income Tax"),
]

_DIGITAL_ARREST_AWARENESS_RE = re.compile(
    r"(?:"
    # Defensive agency disclaimers ("Police / CBI / ED / Courts never conduct Digital Arrest...")
    r"\b(?:police|cbi|ed|enforcement\s+directorate|trai|rbi|customs|courts?|supreme\s+court|govt|government|authorities|law\s+enforcement|officers?|agencies)\b[^.;!?\n]{0,50}?"
    r"\b(?:never|do\s+not|does\s+not|will\s+never|don't|cannot)\b[^.;!?\n]{0,75}?"
    r"\b(?:conduct|do|place|issue|demand|ask|arrest|interrogate|require|freeze|use)\b[^.;!?\n]{0,80}?"
    r"\b(?:digital\s+arrests?|video\s+calls?|skype|whatsapp|escrow|verification\s+transfer|online\s+custody|warrants?|money|fees?)\b|"
    # Teluglish defensive agency disclaimers ("Police, CBI leda adhikarulu video call lo digital arrest cheyaru...")
    r"\b(?:police|cbi|ed|enforcement\s+directorate|trai|rbi|customs|courts?|bank|adhikarulu|officers?|officials?|vallu)\b[^.;!?\n]{0,80}?"
    r"\b(?:digital\s+arrests?|video\s+calls?|skype|escrow|arrest\s+warrants?|warrants?|money|fees?)\b[^.;!?\n]{0,35}?"
    r"\b(?:cheyaru|cheyyaru|pettaru|adagaru|adugaru|chepparu|kottaru)\b|"
    # Explicit warning / fraudster education around digital arrest & escrow
    r"\b(?:never|do\s+not|don't|avoid|beware\s+of|scammers?|fraudsters?|criminals?|cyber\s*criminals?)\b[^.;!?\n]{0,95}?"
    r"\b(?:digital\s+arrests?|fake\s+(?:arrest\s+|non[- ]bailable\s+)?warrants?|escrow\s+accounts?|impersonating\s+(?:police|cbi|ed|customs|trai|judges?|officers?)|money\s+laundering\s+(?:threats?|scams?)|stay\s+on\s+video\s+call)\b|"
    r"(?:\b(?:jagratta|nakili|fake|scammers?|mosagallu)\b[^.;!?\n]{0,45}?)?"
    r"\b(?:digital\s+arrests?|fake\s+warrants?|escrow\s+accounts?)\b[^.;!?\n]{0,35}?"
    r"\b(?:namakandi|nammakandi|bhayapadakandi|cheyakandi|cheyyakandi|pampakandi)\b|"
    # Genuine news / advisory / awareness journalism
    r"\b(?:news\s+(?:report|update|bulletin|story|article)|press\s+release|public\s+advisory|official\s+advisory|"
    r"cyber\s+safety\s+(?:alert|awareness|guide|tip)|awareness\s+(?:campaign|drive|message|session)|"
    r"(?:police|authorities|cyber\s*cell|cbi|rbi|govt|government)\s+(?:warned|advised|cautioned|busted|arrested|booked|issued\s+an?\s+advisory)|"
    r"citizens?\s+(?:warned|advised)|victims?\s+(?:lost|duped|targeted|cheated|rescued)|"
    r"rising\s+(?:cases|incidents)\s+of|how\s+(?:digital\s+arrest|authority\s+impersonation)\s+scams?\s+work|"
    r"what\s+is\s+(?:a\s+)?digital\s+arrest|racket\s+busted|gang\s+(?:arrested|busted)|"
    r"(?:racket|gang|mosagallanu)\s+(?:arrest\s+chesaru|pattukunnaru))\b"
    r")",
    re.IGNORECASE,
)

_DIRECT_COERCION_TARGET_RE = re.compile(
    r"\b(?:"
    r"(?:your|mee|mi)\s+(?:aadhaar|pan|mobile\s+number|parcel|bank\s+account|account\s+(?:will\s+be|is)|name\s+is|peru|funds?|dabbu)|"
    r"against\s+you|arrest\s+you|stay\s+on\s+(?:skype|zoom|whatsapp\s+)?video\s*call|video\s*call\s+lo\s+undandi|(?:call\s+)?cut\s+chey?akandi|do\s+not\s+disconnect|"
    r"(?:pay|transfer|deposit|send)\s+(?:rs\.?|inr|₹|\d+|the\s+(?:amount|verification|settlement|bail|money))|"
    r"(?:rs\.?|inr|₹)\s*\d+[^.;!?\n]{0,28}?(?:pampandi|pay\s+chey?andi|kattandi|ivvandi)|"
    r"(?:share|enter|reply\s+with|provide)\s+(?:your\s+)?(?:otp|upi\s*pin|pin|password|cvv|credentials?)|"
    r"(?:otp|upi\s*pin|pin|password|cvv|bank\s+details)[^.;!?\n]{0,28}?(?:cheppandi|pampandi|ivvandi|enter\s+cheyandi|share\s+cheyandi)"
    r")\b",
    re.IGNORECASE,
)

_PAYMENT_SCAM_AWARENESS_RE = re.compile(
    r"(?:"
    r"\b(?:fake\s+(?:internship|job|recruitment|hr|placement|course|festival|diwali|christmas|new\s+year|sankranti|gift|bonus)\s+)?(?:scammers?|fraudsters?|con\s*artists?|imposters?|cyber\s*criminals?|mosagallu)\b"
    r"[^.;!?\n]{0,55}?"
    r"\b(?:(?:may|might|often|usually|sometimes|can|typically|commonly)\s+)?"
    r"(?:ask(?:ing)?|demand(?:ing)?|tell(?:ing)?|force|forcing|trick(?:ing)?|lure|luring|urge|urging|circulate|send(?:ing)?)"
    r"(?:\s+(?:students?|candidates?|applicants?|job\s*seekers?|employees?|freshers?|graduates?|people|citizens?|users?|victims?))?"
    r"(?:\s+(?:to|for|into|fake))?\s+"
    r"(?:pay(?:ing)?|send(?:ing)?|transfer(?:ring)?|deposit(?:ing)?|pay\s+for|upfront|registration|processing|internship|job|training|security|application|gift|voucher|coupon|bonus|lottery|reward|rs\.?|inr|₹)"
    r"|\bbeware\s+of\s+(?:fake\s+)?(?:internship|job|recruitment|placement|course|festival|diwali|christmas|new\s+year|sankranti|gift|bonus|hr|upi)[^.;!?\n]{0,55}?(?:scams?|fraudsters?|scammers?|fees?|gifts?|rewards?|bonuses?|upi|demands?)"
    r")",
    re.IGNORECASE,
)

_DIRECT_PAYMENT_CLAUSE_BLOCK_RE = re.compile(
    r"(?:"
    r"[a-z0-9._-]{2,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|paytm|ibl|axl|upi)\b|"
    r"\b(?:urgent(?:ly)?|immediately|right\s+now|right\s+away|today|tonight|ventane|ventaney|ippude|last\s+(?:chance|warning)|within\s+\d+\s*(?:mins?|minutes?|hours?|hrs?))\b|"
    r"\b(?:your|mee|mi)\s+(?:offer|seat|slot|internship|job|account|application|card)\b|"
    r"\b(?:so|therefore|hence|but|however|instead|kindly|please)\s+(?:pay|send|transfer|deposit|click|tap|reply)\b|"
    r"\b(?:pay\s+chey?andi|pampandi|ivvandi|kattandi|cheppandi|share\s+your|reply\s+with)\b"
    r")",
    re.IGNORECASE,
)

_PROTECTIVE_FEE_PROHIBITION_RE = re.compile(
    r"\b(?:"
    r"(?:never(?:\s+ever)?|do\s+not|don't|must\s+not|should\s+not)\s+"
    r"(?:pay|send|transfer|deposit|remit)\s+"
    r"(?:such|these|those|any|upfront|registration|processing|application|internship|job|training|security|booking|hidden|extra)?\s*"
    r"(?:fees?|charges?|deposits?|money|amounts?|payments?)"
    r"|avoid\s+(?:paying\s+|sending\s+|transferring\s+)?"
    r"(?:such|these|those|any|upfront|registration|processing|application|internship|job|training|security)?\s*"
    r"(?:fees?|charges?|deposits?|payments?)"
    r")\b",
    re.IGNORECASE,
)

_ACADEMIC_ANNOUNCEMENT_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"college|campus|university|institute(?:\s+of\s+technology)?|"
    r"academic\s+(?:office|calendar|cell|section)|department|dept\.?|"
    r"placement\s+(?:cell|office)|training\s+(?:&|and)\s+placement|"
    r"t\s*&\s*p(?:\s+cell)?|tpo|seminar\s+hall|auditorium|notice\s+board|"
    r"dean(?:'s)?\s+office|registrar(?:'s)?\s+office|faculty\s+coordinator"
    r")\b",
    re.IGNORECASE,
)

_INTERNSHIP_PLACEMENT_NOTICE_RE = re.compile(
    r"\b(?:"
    r"internships?|interns?|placement|orientation|campus\s+drive|"
    r"selection|selected|shortlist(?:ed)?|joining\s+schedule|"
    r"document\s+verification|briefing|schedule|timetable"
    r")\b",
    re.IGNORECASE,
)

_INSTITUTIONAL_ANNOUNCEMENT_DISQUALIFIER_RE = re.compile(
    r"(?:"
    r"[a-z0-9._-]{2,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|paytm|ibl|axl|upi|gmail\.com|yahoo\.com|hotmail\.com|outlook\.com)\b|"
    r"\b(?:whatsapp|telegram|wa\.me|chat\.whatsapp|t\.me|dm\s+(?:us|me|now)|"
    r"add\s+\d+(?:\s*-\s*\d+)?\s+friends|invite\s+\d+(?:\s*-\s*\d+)?\s+friends|"
    r"stipend|salary|ctc|per\s+month|p\.m\.|lpa|lacs?|lakhs?|compensation|bonus|package|"
    r"without\s+interview|no\s+interview|guaranteed?\s+(?:job|internship|placement)|"
    r"100%\s+(?:placement|job|guarantee)|assured\s+(?:job|internship|placement)|"
    r"direct\s+(?:selection|offer|joining)|limited\s+(?:seats|slots)|seats\s+filling|"
    r"first[- ]come[- ]first|last\s+(?:chance|call)|"
    r"pay(?:ment|ing)?|fees?|deposits?|charges?|amount|rs\.?|inr|₹|\$\s*\d+|cash|earn\b|"
    r"personal\s+(?:upi|number|mobile|phone|account|whatsapp|contact)|"
    r"urgent(?:ly)?|immediately|right\s+now|right\s+away|ventane|ventaney|ippude|"
    r"otp|upi\s*pin|mpin|cvv|password|passcode|qr\s*code|scan\s+(?:this\s+)?qr|"
    r"suspended|blocked|frozen|cancel(?:led|ed)?|anydesk|teamviewer|quicksupport|\.apk)\b"
    r")",
    re.IGNORECASE,
)

_BENIGN_FESTIVAL_PHRASE_EXCLUSION_RE = re.compile(
    r"\b(?:"
    r"reward\s+points?|(?:gift|coupon|voucher|festival\s+gift)\s+(?:policy|policies|rules?|terms?|guidelines?|handbook)|"
    r"secret\s+santa|gift\s+exchange|from\s+(?:our|the)\s+vendor"
    r")\b",
    re.IGNORECASE,
)

_FESTIVAL_OR_BONUS_LINK_CTX_RE = re.compile(
    r"\b(?:"
    r"diwali|deepavali|christmas|new\s+year|sankranti|pongal|holi|festive|festival|"
    r"gift\s*(?:cards?|box(?:es)?|hampers?|vouchers?)|shopping\s*vouchers?|vouchers?|coupons?|"
    r"annual\s+(?:diwali\s+|festival\s+|performance\s+)?bonus|payroll\s+bonus|employee\s+bonus|hr\s+bonus|bonus\s+(?:schedule|details|portal|update|announcement)"
    r")\b",
    re.IGNORECASE,
)

_BENIGN_FESTIVAL_HR_CONTEXT_RE = re.compile(
    r"(?:"
    r"\b(?:happy|joyful|prosperous|blessed|merry|warm\s+(?:wishes|greetings)|wishing\s+(?:you|everyone|all))"
    r"[^.;!?\n]{0,45}?\b(?:diwali|deepavali|christmas|new\s+year|sankranti|makar\s+sankranti|pongal|holi|eid|dussehra|navratri|onam|ugadi|festive|festival)\b|"
    r"\b(?:diwali|deepavali|christmas|new\s+year|sankranti|pongal|holi|eid|dussehra|navratri|onam|ugadi)\s+(?:greetings|wishes|celebrations?)\b|"
    r"\b(?:hr\s+(?:update|team|notice|policy|payroll)|employees?|payroll|salary|eligible\s+employees?)"
    r"[^.;!?\n]{0,60}?\b(?:annual\s+(?:diwali\s+|festival\s+|performance\s+)?bonus|diwali\s+bonus|festival\s+bonus|bonus\s+(?:has\s+been\s+)?(?:approved|credited)|will\s+(?:be\s+credited|reflect))\b|"
    r"\b(?:employees?|office|team|cafeteria|auditorium|secret\s+santa|vendor)"
    r"[^.;!?\n]{0,55}?\b(?:celebration|gift\s+exchange|gift\s+hampers?|secret\s+santa|lunch\s+celebration)\b|"
    r"\bgift\s+hampers?\s+from\s+(?:our|the|a)\s+vendor\b|"
    r"\b(?:reward\s+points?\s+(?:balance|policy|rules?|terms?)|"
    r"(?:gift|coupon|voucher|festival\s+gift)\s+(?:policy|policies|rules?|terms|guidelines?|handbook|eligibility)|"
    r"(?:apply|use)\s+coupon(?:\s+code)?\s+[a-z0-9_-]{3,20}\b|"
    r"coupon\s+code\s+[a-z0-9_-]{3,20}\b)"
    r")",
    re.IGNORECASE,
)

_FESTIVAL_HR_DISQUALIFIER_RE = re.compile(
    r"(?:"
    r"[a-z0-9._-]{2,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|paytm|ibl|axl|upi|gmail\.com|yahoo\.com|hotmail\.com|outlook\.com)\b|"
    r"\b(?:click\s+(?:the\s+)?link|open\s+(?:the\s+)?link|tap\s+(?:the\s+)?link|"
    r"claim\s+(?:now|here|your)|won|winner|congratulations|congrats|lucky\s+draw|unlock\s+your|spin|scratch|"
    r"verify\s+(?:your\s+)?(?:account|identity|bonus|details|employee)|confirm\s+(?:your\s+)?(?:bonus|details|account)|"
    r"login\s+(?:with|here|now)|sign\s+in\s+(?:with|here|now)|authenticate\s+(?:with|here|now)|"
    r"reply\s+with|send\s+(?:your|otp|pin)|enter\s+(?:your|otp|pin)|"
    r"whatsapp|telegram|wa\.me|t\.me|dm\s+(?:us|me|now)|"
    r"limited\s+(?:time|slots)|expires?\s+(?:today|soon)|hurry|act\s+now|"
    r"pay(?:ment|ing)?|fees?|deposits?|charges?|upi\s*pin|mpin|cvv|otp|password|passcode|qr\s*code|scan\s+(?:this\s+)?qr|"
    r"personal\s+(?:upi|number|mobile|phone|account|whatsapp|contact)|"
    r"urgent(?:ly)?|immediately|right\s+now|right\s+away|ventane|ippude|"
    r"suspended|blocked|frozen|cancel(?:led|ed)?|anydesk|teamviewer|quicksupport|\.apk)\b"
    r")",
    re.IGNORECASE,
)

_FINANCIAL_BRAND_LABELS = frozenset(
    {
        "SBI / YONO",
        "HDFC Bank",
        "ICICI Bank",
        "Axis Bank",
        "PNB",
        "Kotak Bank",
        "RBI",
    }
)

_BRAND_MENTION_PATTERNS: List[Tuple[str, str]] = [
    (r"\bsbi\b|\bstate\s+bank\b|\byono\b", "SBI / YONO"),
    (r"\bhdfc\b", "HDFC Bank"),
    (r"\bicici\b", "ICICI Bank"),
    (r"\baxis\s+bank\b", "Axis Bank"),
    (r"\bpnb\b", "PNB"),
    (r"\bkotak\b", "Kotak Bank"),
    (r"\brbi\b", "RBI"),
    (r"\btrai\b", "TRAI"),
    (r"\bcbi\b|\bcentral\s+bureau\s+of\s+investigation\b", "CBI"),
    (r"\benforcement\s+directorate\b|\b(?:ed|pmla)\s+(?:case|notice|summons|officer|investigation|department)\b", "ED / Enforcement Directorate"),
    (r"\b(?:mumbai|delhi|hyderabad|bengaluru|cyber|crime\s+branch|local|state)\s+police\b|\bcyber\s*crime(?:\s+cell|\s+police)?\b|\bcyber\s*cell\b|\bpolice\s+(?:station|officer|inspector|commissioner|notice|case|warrant|arrest|adhikarulu|nundi|vallu)\b", "Police / Cyber Crime"),
    (r"\bsupreme\s+court\b|\bhigh\s+court\b|\bmagistrate\s+court\b", "Court / Judiciary"),
    (r"\bcustoms\s+(?:department|officer|clearance|parcel|seizure|duty)\b|\bnarcotics(?:\s+control\s+bureau)?\b|\bncb\b", "Customs / NCB"),
    (r"\bepfo\b", "EPFO"),
    (r"\bindia\s*post\b", "IndiaPost"),
    (r"\buidai\b|\baadhaar\b", "UIDAI / Aadhaar"),
    (r"\bincome\s+tax\b", "Income Tax"),
    (r"\bflipkart\b", "Flipkart"),
    (r"\btcs\b|\btata\s+consultancy(?:\s+services)?\b", "TCS"),
    (r"\bwipro\b", "Wipro"),
    (r"\binfosys\b", "Infosys"),
    (r"\bmyntra\b", "Myntra"),
    (r"\bnykaa\b", "Nykaa"),
    (r"\bmeesho\b", "Meesho"),
    (r"\bzomato\b", "Zomato"),
    (r"\bswiggy\b", "Swiggy"),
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
    if isinstance(raw, int):
        if raw in (0, 1):
            return int(raw)
        raise ValueError(f"Invalid numeric training label: {raw!r}. Only 0 or 1 is allowed.")
    if isinstance(raw, float):
        if raw in (0.0, 1.0):
            return int(raw)
        raise ValueError(f"Invalid float training label: {raw!r}. Only 0 or 1 is allowed.")
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in {"1", "scam", "scam_trap", "trap", "fake", "phishing", "malicious", "critical scam", "critical_scam"}:
            return 1
        if s in {"0", "safe", "benign", "legit", "legitimate", "official", "safe_official_resource"}:
            return 0
    raise ValueError(
        f"Unsupported URL/matter training label: {raw!r}. Expected 0, 1, SAFE, or SCAM."
    )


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

    with _TRAINING_LOCK:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        artifact = {
            "pipeline": pipeline,
            "scam_trap_labels": scam_trap_labels,
            "scam_archetype_matrix": scam_archetype_matrix,
            "metrics": metrics,
        }
        tid = threading.get_ident()
        tmp_model = MODEL_PATH.with_name(f".{MODEL_PATH.name}.{os.getpid()}.{tid}.tmp")
        tmp_metrics = METRICS_PATH.with_name(f".{METRICS_PATH.name}.{os.getpid()}.{tid}.tmp")
        bak_model = MODEL_PATH.with_name(f"{MODEL_PATH.name}.bak")
        bak_metrics = METRICS_PATH.with_name(f"{METRICS_PATH.name}.bak")

        try:
            joblib.dump(artifact, tmp_model)
            with tmp_metrics.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass

            _validate_url_matter_candidate(tmp_model, tmp_metrics, heldout_metrics)

            if MODEL_PATH.exists():
                shutil.copy2(MODEL_PATH, bak_model)
            if METRICS_PATH.exists():
                shutil.copy2(METRICS_PATH, bak_metrics)

            try:
                _safe_replace(tmp_model, MODEL_PATH)
                _safe_replace(tmp_metrics, METRICS_PATH)
            except Exception:
                if bak_model.exists():
                    shutil.copy2(bak_model, MODEL_PATH)
                if bak_metrics.exists():
                    shutil.copy2(bak_metrics, METRICS_PATH)
                raise
        finally:
            tmp_model.unlink(missing_ok=True)
            tmp_metrics.unlink(missing_ok=True)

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


def _find_payment_demands(text: str) -> List[str]:
    """Finds payment/fee demands while excluding negated zero/free-of-cost mentions."""
    found: List[str] = []
    seen = set()
    for pat in _PAYMENT_DEMAND_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            prefix = text[max(0, m.start() - 42):m.start()]
            suffix = text[m.end():min(len(text), m.end() + 34)]
            clause_prefix = re.split(r"[.;!?\n]", text[:m.start()])[-1]
            is_clause_negated = bool(
                re.search(
                    r"\b(?:no|neither|without(?:\s+any)?)\b[^.;!?\n]{0,80}\b(?:or|nor|,)\s*$",
                    clause_prefix,
                    flags=re.IGNORECASE,
                )
            )
            if _NEGATED_FEE_PREFIX_RE.search(prefix) or _NEGATED_FEE_SUFFIX_RE.search(suffix) or is_clause_negated:
                continue
            s = " ".join(m.group(0).split()).strip()
            s_low = s.lower()
            if s and s_low not in seen and not any(s_low in prev.lower() for prev in found):
                seen.add(s_low)
                found.append(s)
    return found


def _find_negated_fee_disclaimers(text: str) -> List[str]:
    """Captures explicit no-fee or payment-prohibition disclaimers negated via prefix or suffix."""
    found: List[str] = []
    seen = set()
    for pat in (*_PAYMENT_DEMAND_PATTERNS, _JOB_RECRUITMENT_FEE_RE.pattern):
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            prefix = text[max(0, m.start() - 42):m.start()]
            suffix = text[m.end():min(len(text), m.end() + 34)]
            pre_m = _NEGATED_FEE_PREFIX_RE.search(prefix)
            suf_m = _NEGATED_FEE_SUFFIX_RE.search(suffix)
            if not (pre_m or suf_m):
                continue
            start_idx = m.start() - (len(prefix) - pre_m.start()) if pre_m else m.start()
            end_idx = m.end() + (suf_m.end() if suf_m else 0)
            s = " ".join(text[start_idx:end_idx].split()).strip(" .,:;")
            s_low = s.lower()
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
        # Step 1: Identify and remove genuine safety-warning / prohibition / non-requirement spans in this clause
        warn_matches = [m.group(0) for m in _SAFETY_WARNING_RE.finditer(clause)]
        for wm in warn_matches:
            _add_unique(safety_warning_phrases, wm)
        residual = _SAFETY_WARNING_RE.sub(" ", clause).strip()
        no_cred_req_re = re.compile(
            r"\b(?:no|not|without\s+any|neither)\b[^.;!?\n]{0,95}?\b(?:password|passcode|otp|one[- ]time\s*password|upi\s*pin|m-?pin|atm\s*pin|cvv|credentials?|verification)\b[^.;!?\n]{0,40}?\b(?:is\s+required|are\s+required|required|needed|necessary)\b",
            re.IGNORECASE,
        )
        for ncr in no_cred_req_re.finditer(residual):
            _add_unique(safety_warning_phrases, ncr.group(0))
        residual = no_cred_req_re.sub(" ", residual).strip()
        if not residual or not _AMBIGUOUS_SENSITIVE_TERM_RE.search(residual):
            continue

        # Step 2: Detect active solicitation / direct, reported, or SOV mixed-language request verbs on residual text
        req_matches = []
        for m in _ACTIVE_CRED_REQUEST_RE.finditer(residual):
            neg_scope = re.split(
                r"[.!?;]|\b(?:but|however|instead|otherwise|just|so|please|kindly)\b",
                residual[:m.start()],
                flags=re.IGNORECASE,
            )[-1]
            is_negated_prefix = bool(
                re.search(
                    r"\b(?:never(?:\s+ever)?|do\s+not|don't|must\s+not|should\s+not|avoid|without|not)(?:\s+be)?\s*$",
                    neg_scope,
                    flags=re.IGNORECASE,
                )
            )
            is_coordinated_prohibition = bool(
                re.search(
                    r"\b(?:never(?:\s+ever)?|do\s+not|don't|must\s+not|should\s+not|avoid|refrain\s+from)\b"
                    r"[^.;!?\n]{0,90}?\b(?:or|nor|and)\s+$",
                    neg_scope,
                    flags=re.IGNORECASE,
                )
            )
            if is_negated_prefix or is_coordinated_prohibition:
                continue
            req_matches.append(m.group(0))
        sov_matches = [m.group(0) for m in _SOV_CRED_REQUEST_RE.finditer(residual)]
        for rm in req_matches + sov_matches:
            rm_low = rm.lower()
            has_otp = bool(re.search(r"\b(?:otp|one[- ]time\s*password)\b", rm_low))
            has_upi = bool(re.search(r"\bupi\s*pin\b", rm_low))
            has_other_cred = bool(
                re.search(
                    r"\b(?:credentials?|login\s+details|account\s+details|bank(?:ing)?\s+details|card\s+details|net\s*banking\s+details|sensitive\s+details|passwords?|passcodes?|m-?pins?|atm\s*pins?|pins?(?!\s*code)|cvv|card\s+numbers?|customer\s+ids?|employee\s+ids?|emp\s+ids?|staff\s+ids?|corporate\s+ids?|user\s*names?|user\s*ids?)\b",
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
        after_req = _SOV_CRED_REQUEST_RE.sub(
            " ", _ACTIVE_CRED_REQUEST_RE.sub(" ", residual)
        )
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

    awareness_phrases: List[str] = []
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
        negated_fee_disclaimers: List[str] = []
        fee_awareness_phrases: List[str] = []
        protective_fee_warnings: List[str] = []
        non_awareness_text = text_without_urls
        non_warning_text = text_without_urls
    else:
        intent = _analyze_credential_intent(text_without_urls)
        # Separate genuinely educational/news clauses about Digital Arrest / authority scams
        # and third-person fee-scam awareness from actual second-person coercion/demands.
        clauses = [
            c.strip()
            for c in re.split(
                r"(?:(?<!\brs\.)(?<!\bmr\.)(?<!\bdr\.)(?<!\bno\.)(?<=[.!?]))\s+|\n+|;",
                text_without_urls,
                flags=re.IGNORECASE,
            )
            if c.strip()
        ]
        raw_clauses = [
            c.strip()
            for c in re.split(
                r"(?:(?<!\brs\.)(?<!\bmr\.)(?<!\bdr\.)(?<!\bno\.)(?<=[.!?]))\s+|\n+|;",
                clean_text,
                flags=re.IGNORECASE,
            )
            if c.strip()
        ]
        non_official_urls = [
            str(u.get("url") or "")
            for u in url_meta.get("urls_analyzed", [])
            if not u.get("is_official")
        ]
        active_clauses: List[str] = []
        fee_awareness_phrases = []
        for idx, clause in enumerate(clauses):
            aw_match = _DIGITAL_ARREST_AWARENESS_RE.search(clause)
            if aw_match and not _DIRECT_COERCION_TARGET_RE.search(clause):
                phrase = " ".join(aw_match.group(0).split()).strip(" .,:;")
                if phrase and phrase.lower() not in {p.lower() for p in awareness_phrases}:
                    awareness_phrases.append(phrase)
                continue

            fee_aw_match = _PAYMENT_SCAM_AWARENESS_RE.search(clause)
            has_unverified_url_here = (
                any(u and u in raw_clauses[idx] for u in non_official_urls)
                if len(raw_clauses) == len(clauses)
                else bool(non_official_urls)
            )
            if (
                fee_aw_match
                and not _DIRECT_PAYMENT_CLAUSE_BLOCK_RE.search(clause)
                and not has_unverified_url_here
            ):
                phrase = " ".join(fee_aw_match.group(0).split()).strip(" .,:;")
                if phrase and phrase.lower() not in {p.lower() for p in fee_awareness_phrases}:
                    fee_awareness_phrases.append(phrase)
                continue

            active_clauses.append(clause)

        non_awareness_text = "\n".join(active_clauses).strip()
        # Strip only verified protective/educational spans before matching urgency phrases so
        # attacker-awareness education ("scammers create urgent panic...") stays SAFE.
        non_warning_text = _SAFETY_WARNING_RE.sub(" ", non_awareness_text)
        suspension_hits = _find_exact_matches(non_awareness_text, _SUSPENSION_PATTERNS)
        urgency_hits = _find_exact_matches(non_warning_text, _URGENCY_PATTERNS)
        payment_hits = _find_payment_demands(non_awareness_text)
        negated_fee_disclaimers = _find_negated_fee_disclaimers(non_awareness_text)
        protective_fee_warnings = _find_exact_matches(
            non_awareness_text, (_PROTECTIVE_FEE_PROHIBITION_RE.pattern,)
        )

    special_hits: Dict[str, List[str]] = {}
    for pat, kind in _OTHER_COERCION_PATTERNS:
        matches = _find_exact_matches(non_warning_text, (pat,))
        if kind == "reward_bait" and matches:
            has_risk_support = bool(
                payment_hits or intent["cred_hits"] or intent["otp_hits"] or intent["upi_pin_hits"]
            )
            matches = [
                m
                for m in matches
                if not _BENIGN_FESTIVAL_PHRASE_EXCLUSION_RE.search(m)
                and not (
                    re.search(r"\bcomplimentary\b", m, flags=re.IGNORECASE)
                    and not has_risk_support
                    and not re.search(r"\b(?:won|lottery|cashback|lucky\s+draw)\b", m, flags=re.IGNORECASE)
                )
            ]
        if matches:
            existing = special_hits.setdefault(kind, [])
            existing_low = {x.lower() for x in existing}
            for m in matches:
                if m.lower() not in existing_low:
                    existing.append(m)
                    existing_low.add(m.lower())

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
        if re.search(pat, non_awareness_text, flags=re.IGNORECASE):
            brand_hits.append(brand_label)

    authority_hits: List[str] = []
    for pat, auth_label in _AUTHORITY_IMPERSONATION_PATTERNS:
        if re.search(pat, non_awareness_text, flags=re.IGNORECASE):
            authority_hits.append(auth_label)

    merged_safety_warnings = list(intent["safety_warning_phrases"])
    for ap in awareness_phrases:
        if ap.lower() not in {x.lower() for x in merged_safety_warnings}:
            merged_safety_warnings.append(ap)

    url_analyses: List[Dict[str, Any]] = list(url_meta.get("urls_analyzed", []))
    shortener_urls = []
    for item in url_analyses:
        host = str(item.get("hostname", "")).lower()
        if any(host == s or host.endswith(f".{s}") for s in SHORTENER_DOMAINS):
            shortener_urls.append(str(item.get("url", "")))

    institutional_payment_cues = (
        _find_exact_matches(
            non_awareness_text,
            (_INSTITUTIONAL_FEE_TERM_RE.pattern, _INSTITUTIONAL_NOTICE_CONTEXT_RE.pattern),
        )
        if not is_url_only
        else []
    )
    job_fee_matches = (
        _find_payment_demands(non_awareness_text)
        if (not is_url_only and _JOB_RECRUITMENT_FEE_RE.search(non_awareness_text))
        else []
    )
    # Keep only non-negated explicit job/recruitment fee mentions or recruitment context + payment demand
    explicit_job_fee_hits = [
        m.group(0).strip()
        for m in _JOB_RECRUITMENT_FEE_RE.finditer(non_awareness_text)
        if not _NEGATED_FEE_PREFIX_RE.search(non_awareness_text[max(0, m.start() - 42):m.start()])
    ]
    has_explicit_course_fee = bool(_COURSE_TRAINING_FEE_RE.search(non_awareness_text)) and not is_url_only
    has_recruitment_ctx = bool(_JOB_RECRUITMENT_CONTEXT_RE.search(non_awareness_text)) and not is_url_only
    if has_recruitment_ctx and not explicit_job_fee_hits and "reward_bait" in special_hits:
        if not re.search(
            r"\b(?:internship|intern\s+role|job\b|hiring|interview|stipend|salary|ctc|placement|recruiter)\b",
            non_awareness_text,
            flags=re.IGNORECASE,
        ):
            has_recruitment_ctx = False
    job_payment_demand = bool(
        (explicit_job_fee_hits or (payment_hits and has_recruitment_ctx and not has_explicit_course_fee))
        and not authority_hits
    )
    has_course_ctx = bool(
        has_explicit_course_fee
        or (_COURSE_TRAINING_CONTEXT_RE.search(non_awareness_text) and payment_hits and not job_payment_demand)
    ) and not is_url_only
    course_trap_flags = bool(
        has_course_ctx
        and (
            _COURSE_TRAP_RED_FLAG_RE.search(non_awareness_text)
            or _INFORMAL_PAYMENT_CHANNEL_RE.search(non_awareness_text)
            or special_hits
            or suspension_hits
        )
    )
    informal_payment_hits = (
        _find_exact_matches(non_awareness_text, (_INFORMAL_PAYMENT_CHANNEL_RE.pattern,))
        if not is_url_only
        else []
    )
    all_urls_official_in_ev = bool(url_analyses) and all(
        bool(u.get("is_official")) for u in url_analyses
    )
    has_unverified_url_in_ev = bool(url_analyses) and not all_urls_official_in_ev
    benign_institutional_announcement = bool(
        not is_url_only
        and not has_unverified_url_in_ev
        and _ACADEMIC_ANNOUNCEMENT_ANCHOR_RE.search(non_awareness_text)
        and _INTERNSHIP_PLACEMENT_NOTICE_RE.search(non_awareness_text)
        and not _INSTITUTIONAL_ANNOUNCEMENT_DISQUALIFIER_RE.search(clean_text)
        and not intent["cred_hits"]
        and not intent["otp_hits"]
        and not intent["upi_pin_hits"]
        and not intent["ambiguous_cred_mentions"]
        and not suspension_hits
        and not urgency_hits
        and not payment_hits
        and not special_hits
        and not authority_hits
        and not informal_payment_hits
        and not explicit_job_fee_hits
        and not has_explicit_course_fee
    )

    benign_festival_or_hr_notice = bool(
        not is_url_only
        and not has_unverified_url_in_ev
        and _BENIGN_FESTIVAL_HR_CONTEXT_RE.search(non_awareness_text)
        and not _FESTIVAL_HR_DISQUALIFIER_RE.search(clean_text)
        and not intent["cred_hits"]
        and not intent["otp_hits"]
        and not intent["upi_pin_hits"]
        and not intent["ambiguous_cred_mentions"]
        and not suspension_hits
        and not urgency_hits
        and not payment_hits
        and not special_hits
        and not authority_hits
        and not informal_payment_hits
        and not explicit_job_fee_hits
        and not has_explicit_course_fee
    )

    return {
        "is_url_only": is_url_only,
        "non_url_word_count": len(non_url_words),
        "has_safety_warning": bool(intent["has_safety_warning"] or awareness_phrases),
        "safety_warning_phrases": merged_safety_warnings,
        "awareness_phrases": awareness_phrases,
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
        "negated_fee_disclaimers": negated_fee_disclaimers,
        "fee_awareness_phrases": fee_awareness_phrases,
        "protective_fee_warnings": protective_fee_warnings,
        "benign_institutional_announcement": benign_institutional_announcement,
        "benign_festival_or_hr_notice": benign_festival_or_hr_notice,
        "institutional_payment_cues": institutional_payment_cues,
        "job_payment_demand": job_payment_demand,
        "job_fee_hits": explicit_job_fee_hits or job_fee_matches,
        "has_course_payment_ctx": has_course_ctx,
        "course_trap_flags": course_trap_flags,
        "informal_payment_hits": informal_payment_hits,
        "payment_context": "NONE",
        "special_hits": special_hits,
        "brand_hits": brand_hits,
        "authority_hits": authority_hits,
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


_EXPLANATION_GUARD_TOKENS = frozenset(
    {
        "no",
        "not",
        "never",
        "neither",
        "nor",
        "none",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "wont",
        "wouldnt",
        "shouldnt",
        "couldnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "hasnt",
        "havent",
        "hadnt",
        "zero",
        "only",
        "except",
        "unless",
        "unlikely",
        "false",
        "unconfirmed",
        "partially",
        "almost",
    }
)


def _explanation_tokens(text: str) -> List[str]:
    """Extracts ordered alphanumeric/domain tokens preserving numbers and negation words."""
    cleaned = (text or "").lower().replace("'", "").replace("\u2019", "")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", cleaned)


def _split_explanation_clauses(text: str) -> List[str]:
    """Splits explanations on sentence/semicolon boundaries without breaking domains or 'Rs.'."""
    parts = re.split(r"(?:[;!?]+|(?<!\brs)(?<!\br)\.)(?:\s+|$)", text.strip(), flags=re.IGNORECASE)
    return [part.strip() for part in parts if part and _explanation_tokens(part)]


def _split_explanation_clauses_with_punct(text: str) -> List[str]:
    """Splits explanations while keeping trailing clause punctuation for clean reconstruction."""
    pattern = re.compile(r".+?(?:[;!?]+|(?<!\brs)(?<!\br)\.)(?=\s+|$)|.+$", flags=re.IGNORECASE)
    return [m.group(0).strip() for m in pattern.finditer(text.strip()) if _explanation_tokens(m.group(0))]


def _is_safe_contiguous_sublist(sub: List[str], sup: List[str]) -> bool:
    """Checks ordered contiguous containment while preserving differing negation or qualifiers."""
    if not sub or len(sub) > len(sup):
        return False
    n = len(sub)
    for idx in range(len(sup) - n + 1):
        if sup[idx : idx + n] == sub:
            outer = sup[:idx] + sup[idx + n :]
            if not any(tok in _EXPLANATION_GUARD_TOKENS for tok in outer):
                return True
    return False


def _combine_distinct_explanations(primary: str, secondary: str) -> str:
    """Combines primary summary and score-alignment notes without dropping distinct information."""
    p = " ".join((primary or "").split()).strip()
    s = " ".join((secondary or "").split()).strip()
    if not p:
        return s
    if not s:
        return p

    p_tokens = _explanation_tokens(p)
    s_tokens = _explanation_tokens(s)
    if not p_tokens:
        return s
    if not s_tokens:
        return p

    if p_tokens == s_tokens:
        return p

    p_clauses = _split_explanation_clauses(p)
    s_clauses = _split_explanation_clauses(s)
    p_clause_tokens = [_explanation_tokens(c) for c in p_clauses]
    s_clause_tokens = [_explanation_tokens(c) for c in s_clauses]

    if p_clause_tokens and s_clause_tokens:
        if all(
            any(ct == st or _is_safe_contiguous_sublist(ct, st) for st in s_clause_tokens)
            for ct in p_clause_tokens
        ):
            return s
        if all(
            any(st == ct or _is_safe_contiguous_sublist(st, ct) for ct in p_clause_tokens)
            for st in s_clause_tokens
        ):
            return p

    if _is_safe_contiguous_sublist(s_tokens, p_tokens):
        return p
    if _is_safe_contiguous_sublist(p_tokens, s_tokens):
        return s

    s_raw_clauses = _split_explanation_clauses_with_punct(s)
    if len(s_raw_clauses) == len(s_clause_tokens) and len(s_raw_clauses) > 1:
        kept_clauses = [
            raw_c
            for raw_c, st in zip(s_raw_clauses, s_clause_tokens)
            if not any(st == ct or _is_safe_contiguous_sublist(st, ct) for ct in p_clause_tokens)
        ]
        if not kept_clauses:
            return p
        if len(kept_clauses) < len(s_raw_clauses):
            return f"{p} {' '.join(kept_clauses)}".strip()

    return f"{p} {s}".strip()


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

    # 6. Payment demand (context-aware: verified institutional vs unverified vs fraudulent)
    if ev["payment_hits"]:
        quoted = ", ".join(f'"{h}"' for h in ev["payment_hits"][:3])
        p_ctx = ev.get("payment_context")
        if p_ctx == "VERIFIED_INSTITUTIONAL":
            _register(
                "payment_demand",
                "Payment demand",
                "NOT_DETECTED",
                f"Verified institutional fee notice ({quoted}) via official academic portal",
                "Institutional tuition/examination fee notice matched a verified official academic HTTPS domain with zero scam coercion cues.",
            )
        elif p_ctx == "UNVERIFIED_PAYMENT":
            _register(
                "payment_demand",
                "Payment demand",
                "UNKNOWN",
                quoted,
                "Message mentions a payment or fee without sufficient official institutional portal verification; confirm directly with the organization before paying.",
            )
            for h in ev["payment_hits"][:3]:
                _add_highlight(h)
        else:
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
        ("offer_cancellation", "Conditional offer-cancellation coercion"),
        ("extortion", "Digital arrest / warrant extortion"),
    ):
        if kind in ev["special_hits"]:
            quoted = ", ".join(f'"{h}"' for h in ev["special_hits"][kind][:2])
            detected_evidence.append(f"{label}: {quoted}")
            for h in ev["special_hits"][kind][:2]:
                _add_highlight(h)

    if ev["brand_hits"] and has_any_risk_cue:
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
        if ev.get("payment_context") == "VERIFIED_INSTITUTIONAL":
            detected_evidence.append(
                "Verified institutional payment context: legitimate academic/examination fee notice via official HTTPS portal."
            )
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
    elif url_classification in {"NO_URL", "SUSPICIOUS", "UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST", "NEEDS_CONTEXT"} and not ev["url_analyses"]:
        general_risk_indicators.append(
            "General advice: No web link was detected in this message; verify the sender directly inside the official mobile app or helpline before responding."
        )
    elif url_classification == "SUSPICIOUS":
        general_risk_indicators.append(
            "General advice: Avoid entering credentials over unencrypted HTTP links or unverified domains; verify HTTPS ownership first."
        )
    elif url_classification in {"UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST", "NEEDS_CONTEXT"}:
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
        for kind, label in (
            ("extortion", "Digital arrest / extortion coercion"),
            ("qr_collect", "QR / UPI collect prompt"),
            ("remote_access", "Remote screen-sharing app"),
            ("group_or_no_interview", "Group funnel / zero-interview offer"),
            ("apk_file", "Android .apk download"),
            ("reward_bait", "Cashback / reward / lottery bait"),
            ("offer_cancellation", "Conditional offer-cancellation coercion"),
        ):
            if kind in ev["special_hits"]:
                quoted_sp = ", ".join(f'"{h}"' for h in ev["special_hits"][kind][:2])
                detected_parts.append(f"{label} ({quoted_sp})")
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
    elif url_classification in {"NO_URL", "UNKNOWN", "ATS_PORTAL", "VERIFY_FIRST", "NEEDS_CONTEXT"}:
        if ev.get("payment_context") == "UNVERIFIED_PAYMENT":
            reality_check = score_alignment_note or (
                "Needs Context: Message requests a payment or fee without verified official domain or sender proof; confirm independently before paying."
            )
        elif ev.get("ambiguous_cred_mentions"):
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
        elif ev.get("protective_fee_warnings") or ev.get("fee_awareness_phrases"):
            notes = ev.get("protective_fee_warnings") or ev.get("fee_awareness_phrases") or []
            label = (
                "Protective fee guidance observed"
                if ev.get("protective_fee_warnings") and not ev.get("fee_awareness_phrases")
                else "Educational fee-scam awareness & protective guidance observed"
                if ev.get("protective_fee_warnings") and ev.get("fee_awareness_phrases")
                else "Educational third-person fee-scam awareness observed"
            )
            reality_check = (
                "Benign Communication: No active payment demand detected. "
                f"{label} ({', '.join(notes[:1])})."
            )
        elif ev.get("negated_fee_disclaimers"):
            reality_check = (
                "Benign Communication: No active payment demand detected. "
                f"Explicit no-fee notice observed ({', '.join(ev['negated_fee_disclaimers'][:1])})."
            )
        elif ev.get("benign_institutional_announcement"):
            reality_check = (
                "Benign Institutional Announcement: Campus/academic placement or orientation wording detected "
                "with zero fee demands, credentials, urgency, or unverified links "
                "(content-only check; sender identity not independently authenticated)."
            )
        elif ev.get("benign_festival_or_hr_notice"):
            reality_check = (
                "Benign Festival / HR Communication: Greeting, official HR payroll notice, celebration, "
                "or legitimate loyalty/coupon wording detected with zero scam bait, credential requests, "
                "payment demands, or unverified links."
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
    elif ev.get("payment_context") == "UNVERIFIED_PAYMENT":
        dos = [
            "Verify the fee notice and exact payment link directly on the institution's official website or accounts office before paying.",
        ]
        donts = [
            "Do not transfer money or pay fees to unverified links, forwarded messages, or personal UPI IDs based only on an institution name.",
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
    elif ev.get("payment_context") == "VERIFIED_INSTITUTIONAL":
        dos = [
            "Continue completing institutional fee payments directly through the verified official academic portal.",
        ]
        donts = [
            "Never pay fees via forwarded third-party links or personal UPI IDs even when they cite your college name.",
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


def _build_evidence_reason_codes(
    *,
    verdict: str,
    url_classification: str,
    trap_type: str,
    ev: Dict[str, Any],
    evidence_map: Dict[str, Dict[str, Any]],
    url_results: List[Dict[str, Any]],
) -> List[str]:
    """Derives deterministic, non-contradictory reason codes strictly from observed evidence."""
    codes: List[str] = []

    def _add(code: str) -> None:
        if code and code not in codes:
            codes.append(code)

    if verdict == "SAFE":
        if evidence_map["safety_warning"]["status"] == "DETECTED":
            _add("PROTECTIVE_SAFETY_WARNING")
        if ev.get("payment_context") == "VERIFIED_INSTITUTIONAL":
            _add("VERIFIED_INSTITUTIONAL_PAYMENT")
        raw_url_analyses = ev.get("url_analyses") or []
        all_meta_verified_https = bool(raw_url_analyses) and all(
            bool(u.get("is_official"))
            and str(u.get("scheme") or "").lower() == "https"
            and str(u.get("url_classification") or "") == "BENIGN"
            and "VERIFIED_OFFICIAL_DOMAIN" in (u.get("lexical_flags") or [])
            for u in raw_url_analyses
        )
        all_results_verified_https = bool(url_results) and all(
            bool(u.get("is_official"))
            and str(u.get("scheme") or "").lower() == "https"
            and str(u.get("reputation") or "") == "VERIFIED_OFFICIAL"
            and "VERIFIED_OFFICIAL_DOMAIN" in (u.get("lexical_flags") or [])
            for u in url_results
        )
        if all_meta_verified_https and all_results_verified_https:
            _add("VERIFIED_OFFICIAL_HTTPS_DOMAIN")
        if ev.get("transactional_phrases"):
            _add("TRANSACTIONAL_BANK_NOTICE")
        if ev.get("negated_fee_disclaimers"):
            _add("NO_FEE_DISCLOSURE_SAFE")
        if ev.get("fee_awareness_phrases"):
            _add("EDUCATIONAL_FEE_SCAM_AWARENESS")
        if ev.get("protective_fee_warnings"):
            _add("PROTECTIVE_FEE_PROHIBITION")
        if ev.get("benign_institutional_announcement"):
            _add("BENIGN_INSTITUTIONAL_ANNOUNCEMENT")
        if not codes:
            _add("NO_THREAT_INDICATORS_DETECTED")
        return codes

    if verdict in {"NEEDS_CONTEXT", "VERIFY_FIRST", "UNKNOWN"}:
        if ev.get("payment_context") == "UNVERIFIED_PAYMENT":
            _add("UNVERIFIED_PAYMENT_CONTEXT")
            if not url_results:
                _add("MISSING_OFFICIAL_INSTITUTIONAL_URL")
            else:
                _add("UNVERIFIED_PAYMENT_DOMAIN")
        if ev.get("ambiguous_cred_mentions"):
            _add("AMBIGUOUS_CREDENTIAL_MENTION_MISSING_INTENT")
        if trap_type == "verified_ats_job_link":
            _add("ATS_PORTAL_SENDER_VERIFICATION_NEEDED")
        elif trap_type == "official_domain_apk_verify_first":
            _add("VERIFIED_OFFICIAL_HTTPS_DOMAIN")
            _add("APK_DISTRIBUTION_UNVERIFIED")
        elif trap_type == "likely_careers_portal":
            _add("CAREERS_PORTAL_OWNERSHIP_VERIFICATION_NEEDED")
        elif trap_type == "non_standard_brand_domain":
            _add("NON_STANDARD_BRAND_PORTAL_VERIFICATION_NEEDED")
        elif trap_type == "unverified_gift_or_bonus_link":
            _add("UNVERIFIED_FESTIVAL_OR_BONUS_LINK_CONTEXT")
        elif trap_type == "urgency_only_review":
            _add("STANDALONE_URGENCY_WITHOUT_THREAT_INDICATORS")
        elif trap_type == "unconfirmed_ml_review":
            _add("ML_SIMILARITY_WITHOUT_EXPLICIT_INDICATORS")
        for u in url_results:
            rep = str(u.get("reputation") or "")
            u_cls = str(u.get("url_classification") or "")
            if rep == "KNOWN_EVENT_PLATFORM":
                _add("EVENT_PLATFORM_ORGANIZER_VERIFICATION_NEEDED")
            elif rep == "OFFICIAL_PLATFORM_LINK":
                _add("OFFICIAL_PLATFORM_SENDER_VERIFICATION_NEEDED")
            elif u_cls == "UNKNOWN":
                _add("UNVERIFIED_EXTERNAL_DOMAIN_REPUTATION")
        if not codes:
            _add("INSUFFICIENT_VERIFICATION_EVIDENCE")
        return codes

    # High-risk / Suspicious verdicts: map strictly to concrete detected evidence (never generic UNKNOWN)
    if evidence_map["otp_request"]["status"] == "DETECTED":
        _add("OTP_HARVESTING_REQUEST")
    if evidence_map["upi_pin_request"]["status"] == "DETECTED":
        _add("UPI_PIN_HARVESTING_REQUEST")
    if evidence_map["credential_request"]["status"] == "DETECTED":
        _add("CREDENTIAL_HARVESTING_REQUEST")

    special = ev.get("special_hits") or {}
    if "extortion" in special or trap_type == "digital_arrest_impersonation":
        if "extortion" in special:
            _add("DIGITAL_ARREST_COERCION")
        if ev.get("authority_hits") or evidence_map["bank_impersonation"]["status"] == "DETECTED":
            _add("AUTHORITY_IMPERSONATION")

    if ev.get("job_payment_demand") or (
        trap_type == "fake_job_internship_trap"
        and evidence_map["payment_demand"]["status"] == "DETECTED"
    ):
        _add("RECRUITMENT_PAYMENT_DEMAND")
    elif ev.get("suspicious_course_demand") or (
        trap_type == "paid_course_certificate_trap"
        and evidence_map["payment_demand"]["status"] == "DETECTED"
    ):
        _add("SUSPICIOUS_COURSE_PAYMENT_DEMAND")
    elif evidence_map["payment_demand"]["status"] == "DETECTED":
        _add("UPFRONT_PAYMENT_DEMAND")

    if evidence_map["bank_impersonation"]["status"] == "DETECTED":
        if ev.get("authority_hits"):
            _add("AUTHORITY_IMPERSONATION")
        elif any(b in _FINANCIAL_BRAND_LABELS for b in (ev.get("brand_hits") or [])):
            _add("BANK_BRAND_IMPERSONATION")
        else:
            _add("BRAND_IMPERSONATION")

    if evidence_map["account_suspension"]["status"] == "DETECTED":
        _add("ACCOUNT_SUSPENSION_THREAT")
    if evidence_map["urgency"]["status"] == "DETECTED":
        _add("COERCIVE_URGENCY_PRESSURE")
    if ev.get("informal_payment_hits"):
        _add("INFORMAL_PAYMENT_CHANNEL")
    if "qr_collect" in special:
        _add("QR_COLLECT_PAYMENT_PROMPT")
    if "remote_access" in special:
        _add("REMOTE_ACCESS_APP_COERCION")
    if "group_or_no_interview" in special:
        _add("GROUP_FUNNEL_RECRUITMENT")
    has_unverified_apk_ev = any(
        "HTML_APK_DOWNLOAD_LURE" in (u.get("lexical_flags") or [])
        or (
            (
                "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                or bool((u.get("live_metadata") or {}).get("is_apk_download"))
            )
            and not bool(u.get("is_official"))
        )
        for u in url_results
    )
    if "apk_file" in special or has_unverified_apk_ev:
        _add("SUSPICIOUS_APK_DOWNLOAD")
    if "reward_bait" in special:
        _add("PRIZE_CASHBACK_BAIT")
    if "offer_cancellation" in special:
        _add("OFFER_CANCELLATION_COERCION")

    for u in url_results:
        for flag in (u.get("lexical_flags") or []):
            clean_flag = str(flag).split(" ", 1)[0].strip().upper()
            if clean_flag in {
                "BRAND_IMPERSONATION",
                "SUBDOMAIN_DOMAIN_SPOOF",
                "SUSPICIOUS_TLD",
                "AT_SYMBOL_REDIRECT",
                "RAW_IP_URL",
                "HOMOGRAPH_OR_PUNYCODE",
                "THREAT_INTEL_HIT",
                "UNENCRYPTED_HTTP",
                "HIGH_HOSTNAME_ENTROPY",
                "CROSS_DOMAIN_REDIRECT",
                "CROSS_DOMAIN_FORM_ACTION",
                "HTML_CLIENT_REDIRECT",
                "SSRF_BLOCKED",
                "SSRF_BLOCKED_REDIRECT",
            }:
                _add(clean_flag)

    if ev.get("shortener_urls"):
        _add("URL_SHORTENER_REDIRECT")

    if not codes:
        if url_classification == "SUSPICIOUS":
            _add("STRUCTURAL_URL_CAUTION")
        else:
            _add("ML_SCAM_PATTERN_MATCH")
    return codes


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
            lookalike_or_redirect_flags = {
                "BRAND_IMPERSONATION",
                "SUBDOMAIN_DOMAIN_SPOOF",
                "HTML_CLIENT_REDIRECT",
                "CROSS_DOMAIN_FORM_ACTION",
                "CROSS_DOMAIN_REDIRECT",
                "HOMOGRAPH_OR_PUNYCODE",
                "AT_SYMBOL_REDIRECT",
            }
            has_lookalike_or_redirect_url = (not no_urls_present) and any(
                lookalike_or_redirect_flags
                & {str(f).split(" ", 1)[0].strip().upper() for f in (u.get("lexical_flags") or [])}
                for u in (ev.get("url_analyses") or [])
            )
            has_extortion = bool(ev.get("special_hits", {}).get("extortion"))
            has_authority_impersonation = bool(ev.get("authority_hits")) and (
                has_extortion
                or bool(ev.get("payment_hits"))
                or bool(ev.get("suspension_hits"))
                or bool(ev.get("special_hits", {}).get("remote_access"))
            )
            if has_extortion or has_authority_impersonation:
                return "digital_arrest_impersonation"
            if (
                (
                    ev.get("upi_pin_hits")
                    or "qr_collect" in ev.get("special_hits", {})
                    or "remote_access" in ev.get("special_hits", {})
                )
                and not ev.get("suspension_hits")
            ) or (
                ev.get("otp_hits")
                and not ev.get("suspension_hits")
                and not ev.get("cred_hits")
            ):
                return "qr_otp_payment_trap"
            if ev.get("cred_hits") and (
                ev.get("brand_hits")
                or ev.get("suspension_hits")
                or ev.get("urgency_hits")
                or ev.get("otp_hits")
                or not ev.get("job_payment_demand")
            ):
                return "lookalike_redirect_phishing" if has_lookalike_or_redirect_url else "otp_credential_scam"
            if ev.get("job_payment_demand"):
                return "fake_job_internship_trap"
            if ev.get("suspicious_course_demand"):
                return "paid_course_certificate_trap"
            if ev.get("special_hits", {}).get("reward_bait"):
                return "lookalike_redirect_phishing" if has_lookalike_or_redirect_url else "qr_otp_payment_trap"
            if ev.get("payment_hits") and not ev.get("transactional_phrases"):
                return "lookalike_redirect_phishing" if has_lookalike_or_redirect_url else "qr_otp_payment_trap"
            if not no_urls_present and url_classification == "MALICIOUS":
                redirect_phish_flags = {
                    "HTML_CLIENT_REDIRECT",
                    "CROSS_DOMAIN_FORM_ACTION",
                    "BRAND_IMPERSONATION",
                    "SUSPICIOUS_TLD",
                }
                if any(
                    redirect_phish_flags & {
                        str(f).split(" ", 1)[0].strip().upper()
                        for f in (u.get("lexical_flags") or [])
                    }
                    for u in (ev.get("url_analyses") or [])
                ):
                    return "lookalike_redirect_phishing"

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
                    elif u_class == "VERIFY_FIRST" and rep_val == "VERIFIED_OFFICIAL":
                        adj_p = max(0.14, min(0.20, u_score_struct if u_score_struct > 0 else 0.18))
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
                        "is_official": bool(detail.get("is_official")),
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

        # Propagate bounded HTML page_signals from URLs into NLP evidence (already gated per-flag in url_engine)
        for u in url_results:
            u_flags = set(u.get("lexical_flags") or [])
            ps = (u.get("live_metadata") or {}).get("page_signals") or {}
            if "PAGE_PASSWORD_FORM" in u_flags and "HTML password login form" not in ev["cred_hits"]:
                ev["cred_hits"].append("HTML password login form")
            if "PAGE_OTP_HARVEST" in u_flags and "HTML OTP/CVV verification prompt" not in ev["otp_hits"]:
                ev["otp_hits"].append("HTML OTP/CVV verification prompt")
            if "PAGE_UPI_PIN_OR_PAYMENT" in u_flags:
                hints = set(ps.get("sensitive_field_hints") or [])
                if "upi_pin" in hints or ps.get("page_upi_pin_or_payment_prompt"):
                    if "upi_pin" in hints and "HTML UPI PIN/payment prompt" not in ev["upi_pin_hits"]:
                        ev["upi_pin_hits"].append("HTML UPI PIN/payment prompt")
                    elif "HTML payment prompt" not in ev["payment_hits"]:
                        ev["payment_hits"].append("HTML payment prompt")
                for handle in (ps.get("page_upi_handles") or []):
                    if handle not in ev.get("informal_payment_hits", []):
                        ev.setdefault("informal_payment_hits", []).append(handle)
            if "HTML_APK_DOWNLOAD_LURE" in u_flags and "apk_file" not in ev["special_hits"]:
                ev["special_hits"]["apk_file"] = "HTML .apk download link"
            if "PAGE_BRAND_MISMATCH" in u_flags:
                _brand_canonical = {
                    "SBI": "SBI / YONO",
                    "HDFC": "HDFC Bank",
                    "ICICI": "ICICI Bank",
                    "AXIS": "Axis Bank",
                    "INDIA POST": "IndiaPost",
                }
                for b in (ps.get("claimed_brands") or []):
                    canon_b = _brand_canonical.get(str(b).upper(), str(b))
                    if canon_b not in ev.get("brand_hits", []):
                        ev.setdefault("brand_hits", []).append(canon_b)
                    if canon_b in _FINANCIAL_BRAND_LABELS:
                        ev["bank_brand_impersonation"] = True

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
                for kw in (
                    "BRAND_IMPERSONATION",
                    "LOOKALIKE",
                    "SUSPICIOUS_TLD",
                    "DECEPTIVE",
                    "HOMOGRAPH",
                    "THREAT_INTEL_HIT",
                    "CROSS_DOMAIN_REDIRECT",
                    "PAGE_BRAND_MISMATCH",
                    "CROSS_DOMAIN_FORM_ACTION",
                    "HTML_CLIENT_REDIRECT",
                )
            )
            for u in url_results
        )
        url_classes_all = [str(u.get("url_classification") or "UNKNOWN") for u in url_results]
        all_urls_official = bool(url_results) and all(
            bool(u.get("is_official")) and str(u.get("scheme") or "https").lower() == "https"
            for u in url_meta.get("urls_analyzed", [])
        )
        has_verified_institutional_url = all_urls_official and any(
            bool(u.get("is_official"))
            and (
                str(u.get("registered_domain") or "").lower() in _ACADEMIC_OFFICIAL_ALLOWLIST
                or str(u.get("registered_domain") or "").lower().endswith((".ac.in", ".edu", ".edu.in"))
            )
            for u in url_meta.get("urls_analyzed", [])
        )
        has_coercive_urgency = any(
            u.strip().lower() in _COERCIVE_URGENCY_WORDS
            or u.strip().lower().startswith("within ")
            for u in ev["urgency_hits"]
        )
        job_payment_demand = bool(ev.get("job_payment_demand")) and not has_verified_institutional_url
        if not job_payment_demand:
            ev["job_payment_demand"] = False
        is_high_risk_course_trap = bool(
            ev.get("has_course_payment_ctx")
            and not has_verified_institutional_url
            and not job_payment_demand
            and (
                ev.get("course_trap_flags")
                or has_phishing_or_lookalike_flag
                or (ev.get("brand_hits") and not all_urls_official)
                or (has_coercive_urgency and bool(ev["payment_hits"]))
            )
        )
        is_suspicious_course_demand = bool(
            ev.get("has_course_payment_ctx")
            and not has_verified_institutional_url
            and not job_payment_demand
            and not is_high_risk_course_trap
            and (
                bool(_COURSE_TRAINING_FEE_RE.search(normalized_input))
                or has_coercive_urgency
                or matter_prob >= 0.45
                or "UNKNOWN" in url_classes_all
                or "SUSPICIOUS" in url_classes_all
            )
        )
        ev["suspicious_course_demand"] = bool(is_high_risk_course_trap or is_suspicious_course_demand)
        has_bank_or_brand_payment = bool(
            ev.get("brand_hits")
            and ev["payment_hits"]
            and not ev["transactional_phrases"]
            and not has_verified_institutional_url
        )
        verified_institutional_payment = bool(
            ev["payment_hits"]
            and ev.get("institutional_payment_cues")
            and has_verified_institutional_url
            and not ev["cred_hits"]
            and not ev["otp_hits"]
            and not ev["upi_pin_hits"]
            and not ev.get("ambiguous_cred_mentions")
            and not ev["suspension_hits"]
            and not ev.get("authority_hits")
            and not ev["special_hits"]
            and not ev.get("informal_payment_hits")
            and not job_payment_demand
            and not ev["suspicious_course_demand"]
            and not has_coercive_urgency
            and not has_phishing_or_lookalike_flag
            and "MALICIOUS" not in url_classes_all
            and "SUSPICIOUS" not in url_classes_all
        )
        has_active_risk_signals = bool(
            ev["cred_hits"]
            or ev["otp_hits"]
            or ev["upi_pin_hits"]
            or ev["suspension_hits"]
            or ev["urgency_hits"]
            or (ev["payment_hits"] and not verified_institutional_payment)
            or ev["special_hits"]
            or "MALICIOUS" in url_classes_all
        )
        has_ssrf_blocked = any(
            "SSRF_BLOCKED" in (u.get("lexical_flags") or [])
            or "SSRF_BLOCKED_REDIRECT" in (u.get("lexical_flags") or [])
            or ((u.get("live_metadata") or {}).get("fetch_status") == "SSRF_BLOCKED")
            for u in url_results
        )
        has_official_apk_download = any(
            (
                "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                or bool((u.get("live_metadata") or {}).get("is_apk_download"))
            )
            and bool(u.get("is_official"))
            for u in url_results
        )
        has_unverified_apk_download = any(
            "HTML_APK_DOWNLOAD_LURE" in (u.get("lexical_flags") or [])
            or (
                (
                    "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                    or bool((u.get("live_metadata") or {}).get("is_apk_download"))
                )
                and not bool(u.get("is_official"))
            )
            for u in url_results
        )
        has_html_client_redirect_only = any(
            "HTML_CLIENT_REDIRECT" in (u.get("lexical_flags") or [])
            for u in url_results
        )
        hard_security_override = bool(
            any_threat_intel_hit
            or has_active_risk_signals
            or has_phishing_or_lookalike_flag
            or has_ssrf_blocked
            or has_unverified_apk_download
            or has_official_apk_download
            or has_html_client_redirect_only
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
                if has_ssrf_blocked:
                    ssrf_hosts = ", ".join(
                        dict.fromkeys(
                            str(
                                (u.get("live_metadata") or {}).get("final_domain")
                                or u.get("hostname")
                                or u.get("url")
                            )
                            for u in url_results
                            if (
                                "SSRF_BLOCKED" in (u.get("lexical_flags") or [])
                                or "SSRF_BLOCKED_REDIRECT" in (u.get("lexical_flags") or [])
                                or ((u.get("live_metadata") or {}).get("fetch_status") == "SSRF_BLOCKED")
                            )
                        )
                    )
                    score_alignment_applied = True
                    score_alignment_note = (
                        f"Redirect target was blocked because it resolved to a restricted internal or private network ({ssrf_hosts}); "
                        "do not open or follow this link."
                    )
                    summary_text = score_alignment_note
                elif has_unverified_apk_download:
                    apk_items = [
                        u
                        for u in url_results
                        if (
                            "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                            or bool((u.get("live_metadata") or {}).get("is_apk_download"))
                        )
                        and not bool(u.get("is_official"))
                    ]
                    apk_hosts = ", ".join(
                        dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in apk_items)
                    )
                    apk_names = ", ".join(
                        dict.fromkeys(
                            str((u.get("live_metadata") or {}).get("download_filename") or "package.apk")
                            for u in apk_items
                        )
                    )
                    detected_trap_type = "unverified_apk_download"
                    score_alignment_applied = True
                    score_alignment_note = (
                        f"Destination ({apk_hosts}) delivers an unverified Android .apk download ({apk_names}); "
                        "do not download or install APK files from unverified links."
                    )
                    summary_text = score_alignment_note
            elif all(c == "BENIGN" for c in classes):
                scam_probability = round(min(max_u_prob, 0.08), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif has_official_apk_download and not has_unverified_apk_download and not has_phishing_or_lookalike_flag:
                apk_items = [
                    u
                    for u in url_results
                    if (
                        "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                        or bool((u.get("live_metadata") or {}).get("is_apk_download"))
                    )
                    and bool(u.get("is_official"))
                ]
                apk_hosts = ", ".join(
                    dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in apk_items)
                )
                apk_names = ", ".join(
                    dict.fromkeys(
                        str((u.get("live_metadata") or {}).get("download_filename") or "package.apk")
                        for u in apk_items
                    )
                )
                scam_probability = round(min(0.22, max(0.14, max_u_prob)), 4)
                url_classification = "VERIFY_FIRST"
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "official_domain_apk_verify_first"
                score_alignment_applied = True
                score_alignment_note = (
                    f"Link is on verified official HTTPS domain ({apk_hosts}), but it serves an Android .apk download ({apk_names}) "
                    "and authorized app distribution cannot be verified automatically; verify package authenticity before installing."
                )
                summary_text = score_alignment_note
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
                is_gift_bonus_link = (
                    not known_plat
                    and int(ev.get("non_url_word_count", 0) or 0) >= 2
                    and bool(_FESTIVAL_OR_BONUS_LINK_CTX_RE.search(normalized_input))
                )
                if is_gift_bonus_link:
                    hosts = ", ".join(
                        dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results)
                    )
                    scam_probability = round(min(0.38, max(0.24, max_u_prob)), 4)
                    url_classification = "UNKNOWN"
                    verdict = "NEEDS_CONTEXT"
                    review_status = "NEEDS_VERIFICATION"
                    detected_trap_type = "unverified_gift_or_bonus_link"
                    score_alignment_applied = True
                    score_alignment_note = (
                        f"Link targets an unverified external domain ({hosts}) in a festival gift, voucher, or payroll bonus context; "
                        "independently verify both sender identity and destination on the official company HR portal or brand app before opening."
                    )
                    summary_text = score_alignment_note
                else:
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
            has_authority_extortion = bool(
                ev.get("special_hits", {}).get("extortion")
                or (ev.get("authority_hits") and (ev.get("payment_hits") or ev.get("suspension_hits")))
            )
            has_ambiguous_cred = bool(ev.get("ambiguous_cred_mentions"))
            has_threat_combo = bool(ev["suspension_hits"] or ev["urgency_hits"])
            has_payment_or_coercion = bool(ev["payment_hits"] or ev["special_hits"])
            only_reward_bait = set((ev.get("special_hits") or {}).keys()) == {"reward_bait"}
            has_unverified_or_shortener_url = bool(ev.get("shortener_urls")) or any(
                not u.get("is_official") for u in url_results
            )
            has_reward_supporting_context = bool(
                has_active_cred_or_pin
                or ev["payment_hits"]
                or ev.get("informal_payment_hits")
                or has_threat_combo
                or ev.get("brand_hits")
                or has_unverified_or_shortener_url
                or (
                    matter_prob >= 0.70
                    and bool(
                        re.search(
                            r"\b(?:congratulations|congrats|you(?:'ve|\s+have)?\s+won|lucky\s+draws?|worth\s+(?:rs\.?|inr|₹)\s*\d+)\b",
                            normalized_input,
                            re.IGNORECASE,
                        )
                    )
                )
            )
            no_risk_hits = (
                not has_active_cred_or_pin
                and not has_ambiguous_cred
                and not has_threat_combo
                and not has_payment_or_coercion
                and not ev.get("informal_payment_hits")
                and not has_ssrf_blocked
                and not has_unverified_apk_download
                and not has_official_apk_download
                and "MALICIOUS" not in url_classes
                and "SUSPICIOUS" not in url_classes
            )
            unverified_gift_or_bonus_link_ctx = bool(
                url_results
                and not all_urls_official
                and not has_official_ats_portal
                and not has_likely_careers
                and not has_non_standard_brand
                and not has_phishing_or_lookalike_flag
                and no_risk_hits
                and _FESTIVAL_OR_BONUS_LINK_CTX_RE.search(normalized_input)
            )
            no_confirmed_threat_and_no_malicious_url = (
                not has_active_cred_or_pin
                and not has_threat_combo
                and not has_payment_or_coercion
                and not ev.get("informal_payment_hits")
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
                and not ev.get("informal_payment_hits")
                and "MALICIOUS" not in url_classes
                and "SUSPICIOUS" not in url_classes
                and (not url_results or all_urls_official)
            )

            if verified_institutional_payment:
                ev["payment_context"] = "VERIFIED_INSTITUTIONAL"
                scam_probability = round(min(max_url_prob + 0.04, 0.12), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
                detected_trap_type = "safe_official_resource"
                hosts = ", ".join(
                    dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results)
                )
                summary_text = (
                    f"Verified official institutional fee notice linked to HTTPS academic portal ({hosts}) with zero coercion or credential-theft indicators."
                )
            elif (
                ev["has_safety_warning"]
                or ev["transactional_phrases"]
                or ev.get("negated_fee_disclaimers")
                or ev.get("fee_awareness_phrases")
                or ev.get("protective_fee_warnings")
                or ev.get("benign_institutional_announcement")
                or ev.get("benign_festival_or_hr_notice")
            ) and no_risk_hits and (
                not url_results or all(c == "BENIGN" for c in url_classes)
            ):
                scam_probability = round(min(matter_prob, 0.14), 4)
                url_classification = "BENIGN"
                verdict = "SAFE"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif (
                "MALICIOUS" in url_classes
                or has_active_cred_or_pin
                or has_authority_extortion
                or (has_unverified_apk_download and bool(ev.get("brand_hits")))
            ):
                combined = max(matter_prob, max_url_prob, 0.84)
                scam_probability = round(min(0.9999, combined), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif (
                job_payment_demand
                or is_high_risk_course_trap
                or has_bank_or_brand_payment
                or (ev["payment_hits"] and ev.get("informal_payment_hits"))
            ):
                combined = max(matter_prob, max_url_prob, 0.84 if (job_payment_demand or has_bank_or_brand_payment) else 0.82)
                scam_probability = round(min(0.9999, combined), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif is_suspicious_course_demand:
                scam_probability = round(
                    max(0.54, min(0.76, max(matter_prob, max_url_prob, 0.58))),
                    4,
                )
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "paid_course_certificate_trap"
                summary_text = (
                    "Suspicious course-registration or training fee demand without verified official institutional portal backing; verify independently before paying."
                )
            elif (
                ev.get("informal_payment_hits")
                and not ev["payment_hits"]
                and not has_active_cred_or_pin
                and not job_payment_demand
                and not ev["special_hits"]
                and not ev["suspension_hits"]
                and "MALICIOUS" not in url_classes
            ):
                ev["payment_context"] = "UNVERIFIED_PAYMENT"
                scam_probability = round(
                    max(0.42, min(0.58, max(matter_prob * 0.55, max_url_prob, 0.48))),
                    4,
                )
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "informal_payment_channel_review"
                channels = ", ".join(ev["informal_payment_hits"][:2])
                score_alignment_note = (
                    f"Informal payment channel reference ({channels}) detected without a specified fee amount or verified official domain; verify recipient authenticity before sending money."
                )
                summary_text = score_alignment_note
            elif (
                ev["payment_hits"]
                and not verified_institutional_payment
                and not has_coercive_urgency
                and not ev["suspension_hits"]
                and not ev["special_hits"]
                and "SUSPICIOUS" not in url_classes
                and not has_phishing_or_lookalike_flag
            ):
                ev["payment_context"] = "UNVERIFIED_PAYMENT"
                scam_probability = round(
                    max(0.28, min(0.44, max(matter_prob * 0.50, max_url_prob))),
                    4,
                )
                url_classification = (
                    "NO_URL"
                    if not url_results
                    else ("BENIGN" if all_urls_official else "UNKNOWN")
                )
                verdict = "NEEDS_CONTEXT"
                review_status = "NEEDS_VERIFICATION"
                score_alignment_applied = True
                detected_trap_type = "unverified_payment_context"
                if not url_results:
                    score_alignment_note = (
                        "Missing official institutional URL or verified sender proof: payment request mentions a fee or institution without a verified official portal link; confirm directly with the college or organization before paying."
                    )
                elif all_urls_official:
                    score_alignment_note = (
                        "Missing institutional fee-notice verification: payment request references a fee without confirmed institutional notice proof; confirm inside the official portal before proceeding."
                    )
                else:
                    hosts = ", ".join(
                        dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results)
                    )
                    score_alignment_note = (
                        f"Missing official domain verification: payment request links to an unverified domain ({hosts}) without official institutional proof; verify ownership directly on the official website before paying."
                    )
                summary_text = score_alignment_note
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
                    url_classification = "NO_URL" if not url_results else "UNKNOWN"
                    verdict = "UNKNOWN"
                    review_status = "NEEDS_VERIFICATION"
                    detected_trap_type = (
                        "ambiguous_credential_mention"
                        if not url_results
                        else self.detect_trap_type(
                            normalized_input, scam_probability, url_classification, ev
                        )
                    )
            elif has_payment_or_coercion and (has_threat_combo or matter_prob >= 0.50) and (
                not only_reward_bait or has_reward_supporting_context
            ):
                combined = max(matter_prob, max_url_prob, 0.78)
                scam_probability = round(min(0.9999, combined), 4)
                url_classification = "MALICIOUS"
                verdict = "SCAM_TRAP"
                detected_trap_type = self.detect_trap_type(
                    normalized_input, scam_probability, url_classification, ev
                )
            elif only_reward_bait and not has_reward_supporting_context:
                scam_probability = round(min(0.45, max(0.24, matter_prob * 0.52)), 4)
                url_classification = "NO_URL"
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "unconfirmed_ml_review"
                score_alignment_applied = True
                score_alignment_note = (
                    "Promotional reward or coupon wording was detected without suspicious URLs, brand impersonation, "
                    "credential requests, or payment demands; verify directly inside the official app."
                )
                summary_text = score_alignment_note
            elif unverified_gift_or_bonus_link_ctx:
                hosts = ", ".join(
                    dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in url_results)
                )
                scam_probability = round(
                    max(0.24, min(0.38, max(matter_prob * 0.45, max_url_prob, 0.26))),
                    4,
                )
                url_classification = "UNKNOWN"
                verdict = "NEEDS_CONTEXT"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "unverified_gift_or_bonus_link"
                score_alignment_applied = True
                score_alignment_note = (
                    f"No explicit credential, OTP, PIN, payment, or claim-bait coercion was detected, but the link targets an unverified external domain ({hosts}) in a festival gift, voucher, or payroll bonus context; "
                    "independently verify both sender identity and destination on the official company HR portal or brand app before opening."
                )
                summary_text = score_alignment_note
            elif has_ssrf_blocked:
                scam_probability = round(max(0.38, min(0.56, max(max_url_prob, 0.48))), 4)
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "unencrypted_auth_or_structural_caution"
                ssrf_hosts = ", ".join(
                    dict.fromkeys(
                        str(
                            (u.get("live_metadata") or {}).get("final_domain")
                            or u.get("hostname")
                            or u.get("url")
                        )
                        for u in url_results
                        if (
                            "SSRF_BLOCKED" in (u.get("lexical_flags") or [])
                            or "SSRF_BLOCKED_REDIRECT" in (u.get("lexical_flags") or [])
                            or ((u.get("live_metadata") or {}).get("fetch_status") == "SSRF_BLOCKED")
                        )
                    )
                )
                score_alignment_applied = True
                score_alignment_note = (
                    f"Redirect target was blocked because it resolved to a restricted internal or private network ({ssrf_hosts}); "
                    "do not open or follow this link."
                )
                summary_text = score_alignment_note
            elif has_unverified_apk_download:
                apk_items = [
                    u
                    for u in url_results
                    if (
                        "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                        or bool((u.get("live_metadata") or {}).get("is_apk_download"))
                    )
                    and not bool(u.get("is_official"))
                ]
                apk_hosts = ", ".join(
                    dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in apk_items)
                )
                apk_names = ", ".join(
                    dict.fromkeys(
                        str((u.get("live_metadata") or {}).get("download_filename") or "package.apk")
                        for u in apk_items
                    )
                )
                scam_probability = round(max(0.38, min(0.56, max(max_url_prob, 0.50))), 4)
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "unverified_apk_download"
                score_alignment_applied = True
                score_alignment_note = (
                    f"Destination ({apk_hosts}) delivers an unverified Android .apk download ({apk_names}); "
                    "do not download or install APK files from unverified links."
                )
                summary_text = score_alignment_note
            elif has_official_apk_download:
                apk_items = [
                    u
                    for u in url_results
                    if (
                        "APK_DOWNLOAD_DETECTED" in (u.get("lexical_flags") or [])
                        or bool((u.get("live_metadata") or {}).get("is_apk_download"))
                    )
                    and bool(u.get("is_official"))
                ]
                apk_hosts = ", ".join(
                    dict.fromkeys(str(u.get("hostname") or u.get("url")) for u in apk_items)
                )
                apk_names = ", ".join(
                    dict.fromkeys(
                        str((u.get("live_metadata") or {}).get("download_filename") or "package.apk")
                        for u in apk_items
                    )
                )
                scam_probability = round(min(0.22, max(0.14, max_url_prob)), 4)
                url_classification = "VERIFY_FIRST"
                verdict = "VERIFY_FIRST"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "official_domain_apk_verify_first"
                score_alignment_applied = True
                score_alignment_note = (
                    f"Link is on verified official HTTPS domain ({apk_hosts}), but it serves an Android .apk download ({apk_names}) "
                    "and authorized app distribution cannot be verified automatically; verify package authenticity before installing."
                )
                summary_text = score_alignment_note
            elif has_html_client_redirect_only:
                redir_hosts = ", ".join(
                    dict.fromkeys(
                        str(u.get("hostname") or u.get("url"))
                        for u in url_results
                        if "HTML_CLIENT_REDIRECT" in (u.get("lexical_flags") or [])
                    )
                )
                scam_probability = round(max(0.42, min(0.58, max(max_url_prob, 0.50))), 4)
                url_classification = "SUSPICIOUS"
                verdict = "SUSPICIOUS"
                review_status = "NEEDS_VERIFICATION"
                detected_trap_type = "unencrypted_auth_or_structural_caution"
                score_alignment_applied = True
                score_alignment_note = (
                    f"Destination page on {redir_hosts} triggers an automatic client-side redirect; "
                    "verify the target destination before opening."
                )
                summary_text = score_alignment_note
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
                        has_ats_or_known_plat = any(
                            u.get("reputation") in {"ATS_HOSTED_PORTAL", "KNOWN_EVENT_PLATFORM", "OFFICIAL_PLATFORM_LINK"}
                            for u in url_results
                        )
                        score_alignment_note = (
                            "No core credential/payment/threat indicators were detected; external ATS or platform link requires sender verification (NEEDS_VERIFICATION)."
                            if has_ats_or_known_plat
                            else "No core credential/payment/threat indicators were detected; external domain ownership and sender identity require independent verification (NEEDS_VERIFICATION)."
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
                        is_apk_item = bool(
                            (u_item.get("live_metadata") or {}).get("is_apk_download")
                        )
                        u_item["destination_preview"]["open_safety"] = (
                            "VERIFY_FIRST" if is_apk_item else "SAFE_TO_OPEN"
                        )
            if url_meta.get("lexical_flags"):
                url_meta["lexical_flags"] = [
                    "USER_TRAINED_SAFE" if f == "INSUFFICIENT_REPUTATION_DATA" else f
                    for f in url_meta["lexical_flags"]
                ]
        elif verdict in {"VERIFY_FIRST", "UNKNOWN", "NEEDS_CONTEXT"}:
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
            grounded["reality_check"] = _combine_distinct_explanations(
                summary_text, score_alignment_note
            )
        recommendations = build_url_matter_recommendations(
            verdict=verdict,
            url_analyses=url_results,
            has_active_cred_or_pin=bool(ev["cred_hits"] or ev["otp_hits"] or ev["upi_pin_hits"]),
            has_payment_or_coercion=bool(ev["payment_hits"] or ev["special_hits"]),
            has_threat_combo=bool(ev["suspension_hits"] or ev["urgency_hits"]),
            trap_type=detected_trap_type,
        )
        learned_tokens = self._extract_learned_signals(normalized_input, scam_probability)
        top_signals = grounded["highlighted_phrases"] or learned_tokens

        resolved_url_status = "NO_URL" if not url_results else url_classification
        if resolved_url_status == "NO_URL" and detected_trap_type == "lookalike_redirect_phishing":
            detected_trap_type = "otp_credential_scam"
        if verdict == "SAFE" and detected_trap_type in SCAM_TRAP_TYPES and not (
            user_match and user_match.get("matched")
        ):
            detected_trap_type = "safe_official_resource"
        reason_codes = _build_evidence_reason_codes(
            verdict=verdict,
            url_classification=url_classification,
            trap_type=detected_trap_type,
            ev=ev,
            evidence_map=grounded["evidence"],
            url_results=url_results,
        )
        return {
            "verdict": verdict,
            "risk_level": "LOW_RISK" if verdict in {"SAFE", "VERIFY_FIRST"} else ("NEEDS_CONTEXT" if verdict == "NEEDS_CONTEXT" else ("HIGH_RISK" if verdict == "SCAM_TRAP" else verdict)),
            "review_status": review_status,
            "score_alignment_applied": score_alignment_applied,
            "score_alignment_note": score_alignment_note,
            "url_classification": url_classification,
            "url_status": resolved_url_status,
            "scam_probability": scam_probability,
            "matter_probability": round(matter_prob, 4),
            "detected_trap_type": detected_trap_type,
            "reason_codes": reason_codes,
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

    with _TRAINING_LOCK:
        rows = _load_dataset_rows()
        orig_rows = [dict(r) for r in rows]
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

        prev_total = int(url_matter_classifier.get_stats().get("total_samples") or len(orig_rows))
        prev_model_version = str(
            url_matter_classifier.get_stats().get("model_version") or "url-matter-ml-v3"
        )
        _atomic_write_json(DATA_PATH, rows)
        try:
            metrics = train_and_save_url_matter_model()
            url_matter_classifier.reload()
        except Exception:
            _atomic_write_json(DATA_PATH, orig_rows)
            raise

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
