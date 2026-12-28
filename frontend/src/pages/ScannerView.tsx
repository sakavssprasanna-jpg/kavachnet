import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  AudioLines,
  BrainCircuit,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  FileAudio,
  FileLock2,
  Globe2,
  HelpCircle,
  Info,
  Layers,
  Link2,
  Lock,
  Maximize2,
  MessageSquareWarning,
  Mic,
  MicOff,
  PhoneCall,
  QrCode,
  Radio,
  RotateCcw,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Unlock,
  Upload,
  X,
} from 'lucide-react';
import { RadialGauge } from '../components/RadialGauge';
import { SeverityBadge } from '../components/SeverityBadge';
import { NLP_PRESETS } from '../data/presets';
import {
  analyzeUrlMatter,
  analyzeVisualQr,
  analyzeVoiceCall,
  extractUrlsFromText,
  fetchCallMlStats,
  fetchUrlMatterStats,
  trainCallModel,
  trainUrlMatterModel,
  trainUrlMatterModelDetailed,
} from '../services/api';
import type {
  CallMlMetrics,
  NlpAnalysisResult,
  ScannerTab,
  UnifiedScanResult,
  UrlMatterMetrics,
  UrlMatterTrainingStatus,
  VisionAnalysisResult,
  VoiceAnalysisResult,
} from '../types/kavach';
import { buildVoiceConfidenceDisplay } from '../utils/voiceMetricsDisplay';

interface ScannerViewProps {
  activeTab: ScannerTab;
  onChangeTab: (tab: ScannerTab) => void;
  onSaveToVault: (result: UnifiedScanResult) => Promise<void>;
  onEscalateToCopilot: (result: UnifiedScanResult) => void;
}

/** Zero-re-render rAF pointer tracker for spotlight cards. */
function useScannerSpotlight<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  const onMouseMove = (e: React.MouseEvent<T>) => {
    if (!ref.current) return;
    const clientX = e.clientX;
    const clientY = e.clientY;
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const node = ref.current;
      if (!node) return;
      const rect = node.getBoundingClientRect();
      node.style.setProperty('--mx', `${clientX - rect.left}px`);
      node.style.setProperty('--my', `${clientY - rect.top}px`);
    });
  };

  return { ref, onMouseMove };
}

const KNOWN_URL_SHORTENERS = new Set([
  'bit.ly',
  'tinyurl.com',
  't.co',
  'cutt.ly',
  'is.gd',
  'rebrand.ly',
  'shorturl.at',
  'rb.gy',
  't.ly',
  'goo.gl',
  'ow.ly',
  'tiny.cc',
]);

const RISKY_TLDS = ['.xyz', '.top', '.click', '.tk', '.gq', '.zip', '.club'];

interface ParsedUrlInspection {
  rawUrl: string;
  normalizedUrl: string;
  protocol: 'HTTPS' | 'HTTP' | 'OTHER';
  hadExplicitScheme: boolean;
  hostname: string;
  subdomain: string;
  registeredDomain: string;
  pathname: string;
  queryParams: Array<[string, string]>;
  hasAtRedirect: boolean;
  hasPunycodeOrNonAscii: boolean;
  isShortener: boolean;
  suspiciousTld: string | null;
}

function parseUrlForInspection(rawUrl: string): ParsedUrlInspection | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  const hadExplicitScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(trimmed);
  const candidate = hadExplicitScheme ? trimmed : `https://${trimmed}`;
  try {
    const parsed = new URL(candidate);
    const hostname = parsed.hostname.toLowerCase();
    const parts = hostname.split('.').filter(Boolean);
    const isMultiPartTld =
      parts.length >= 3 &&
      ['in', 'uk', 'au', 'jp'].includes(parts[parts.length - 1]) &&
      ['co', 'gov', 'ac', 'org', 'nic', 'edu', 'net'].includes(
        parts[parts.length - 2]
      );
    const rootCount = isMultiPartTld ? 3 : 2;
    const registeredDomain =
      parts.length >= rootCount
        ? parts.slice(parts.length - rootCount).join('.')
        : hostname;
    const subdomain =
      parts.length > rootCount
        ? parts.slice(0, parts.length - rootCount).join('.')
        : '—';
    const suspiciousTld =
      RISKY_TLDS.find((tld) => hostname.endsWith(tld)) || null;

    return {
      rawUrl: trimmed,
      normalizedUrl: parsed.href,
      protocol:
        parsed.protocol === 'http:'
          ? 'HTTP'
          : parsed.protocol === 'https:'
            ? 'HTTPS'
            : 'OTHER',
      hadExplicitScheme,
      hostname,
      subdomain,
      registeredDomain,
      pathname: parsed.pathname || '/',
      queryParams: Array.from(parsed.searchParams.entries()),
      hasAtRedirect: trimmed.includes('@'),
      hasPunycodeOrNonAscii:
        hostname.includes('xn--') || /[^\x00-\x7F]/.test(hostname),
      isShortener: KNOWN_URL_SHORTENERS.has(registeredDomain) || KNOWN_URL_SHORTENERS.has(hostname),
      suspiciousTld,
    };
  } catch {
    return null;
  }
}

function normalizeNoteKey(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

const THREAT_FLAG_PATTERN =
  /(BRAND_IMPERSONATION|SUSPICIOUS_TLD|AT_SYMBOL_REDIRECT|RAW_IP_URL|SUBDOMAIN_DOMAIN_SPOOF|NEWLY_REGISTERED_DOMAIN|THREAT_INTEL_HIT|UNENCRYPTED_HTTP|INSECURE_HTTP|HIGH_HOSTNAME_ENTROPY)/i;

function buildPlainLanguageSummary(res: NlpAnalysisResult): {
  whatItIs: string;
  reasonsTitle: string;
  reasons: string[];
  riskFlags: string[];
} {
  const isUrlOnly =
    Boolean(res.inputUrl.trim() || res.extractedIndicators.urls.length > 0) &&
    res.inputText.trim().split(/\s+/).filter(Boolean).length <= 4;

  let whatItIs: string;
  if (
    res.plainSummary &&
    (res.verdict === 'VERIFY_FIRST' ||
      res.verdict === 'NEEDS_CONTEXT' ||
      res.detectedTrapType === 'verified_ats_job_link' ||
      res.detectedTrapType === 'verified_domain_review_text' ||
      res.detectedTrapType === 'unconfirmed_ml_review' ||
      res.detectedTrapType === 'urgency_only_review' ||
      res.detectedTrapType === 'non_standard_brand_domain' ||
      res.detectedTrapType === 'unverified_payment_context')
  ) {
    whatItIs = res.plainSummary;
  } else if (isUrlOnly) {
    whatItIs =
      res.verdict === 'SAFE'
        ? `A verified/benign web link (${res.detectedCategory}) showing no phishing or malicious URL indicators.`
        : res.verdict === 'VERIFY_FIRST'
          ? `An official ATS or brand/internal link (${res.detectedCategory}) with zero scam triggers; verify independently on the official portal.`
          : res.verdict === 'CRITICAL SCAM' || res.verdict === 'SUSPICIOUS'
            ? `A suspicious or deceptive web link flagged under "${res.detectedCategory}" (${res.verdict}).`
            : `An unverified standalone URL with insufficient live reputation proof (${res.verdict}).`;
  } else if (res.verdict === 'VERIFY_FIRST') {
    whatItIs =
      res.plainSummary ||
      `An internship/job share with an official ATS portal link and zero scam triggers; verify job ID on the careers page.`;
  } else if (res.verdict === 'CRITICAL SCAM') {
    whatItIs = `A high-risk "${res.detectedCategory}" scam/phishing message designed to pressure urgent action, steal credentials, or demand payment.`;
  } else if (res.verdict === 'SUSPICIOUS') {
    whatItIs = `A suspicious "${res.detectedCategory}" message showing partial scam, urgency, or unverified link signals.`;
  } else if (res.verdict === 'SAFE') {
    whatItIs = `A ${res.detectedCategory.toLowerCase()} message with no credential-theft request, coercion, or malicious link detected.`;
  } else {
    whatItIs = `An unverified "${res.detectedCategory}" message lacking enough reputation or threat proof to confirm safety.`;
  }

  const reasons: string[] = [];
  const riskFlags: string[] = [];
  const seenKeys = new Set<string>();
  const isSafeOrVerify = res.verdict === 'SAFE' || res.verdict === 'VERIFY_FIRST';
  const seenRepHosts = new Set<string>();
  const seenQuotedEvidences = new Set<string>();
  const pushUnique = (line: string) => {
    const clean = line.trim();
    const key = normalizeNoteKey(clean);
    if (!clean || !key || seenKeys.has(key)) return;
    if (isSafeOrVerify && (THREAT_FLAG_PATTERN.test(clean) || /brand impersonation|\bSCAM_TRAP\b/i.test(clean))) {
      return;
    }
    const quotedMatch = clean.match(/^[^:]+:\s*("[^"]+")$/);
    if (quotedMatch) {
      const quotedNorm = quotedMatch[1].trim().toLowerCase();
      if (seenQuotedEvidences.has(quotedNorm)) return;
      seenQuotedEvidences.add(quotedNorm);
    }
    const repHostMatch = clean.match(
      /^(?:URL & domain reputation|ATS-hosted recruiting portal|Official HTTPS allowlist match)[^()]*\((?:[^()•]*•\s*)?([^()]+)\)/i
    );
    if (repHostMatch) {
      const repHost = repHostMatch[1].trim().toLowerCase();
      if (seenRepHosts.has(repHost)) return;
      seenRepHosts.add(repHost);
    }
    seenKeys.add(key);
    reasons.push(clean);
  };

  for (const ev of res.detectedEvidence || []) {
    pushUnique(ev);
    if (reasons.length >= 4) break;
  }

  if (reasons.length < 4 && res.evidenceItems) {
    for (const item of res.evidenceItems) {
      if (item.status === 'DETECTED') {
        if (!isSafeOrVerify) {
          pushUnique(`${item.indicator}: ${item.evidence}`);
        }
      } else if (
        isSafeOrVerify &&
        item.status === 'NOT_DETECTED' &&
        /credential|otp|pin|payment/i.test(item.indicator)
      ) {
        pushUnique(`${item.indicator}: not requested (${item.evidence})`);
      }
      if (reasons.length >= 4) break;
    }
  }

  if (res.lexicalFlags?.length) {
    for (const flag of res.lexicalFlags) {
      if (THREAT_FLAG_PATTERN.test(flag)) {
        if (!riskFlags.includes(flag)) riskFlags.push(flag);
      } else if (reasons.length < 4) {
        pushUnique(`URL signal: ${flag.replace(/_/g, ' ').toLowerCase()}`);
      }
    }
  }

  if (reasons.length < 4 && res.highlightedPhrases?.length && !isSafeOrVerify) {
    pushUnique(
      `Matched wording: "${res.highlightedPhrases.slice(0, 3).join('", "')}"`
    );
  }

  if (reasons.length < 4 && res.generalRiskIndicators?.length) {
    for (const gen of res.generalRiskIndicators) {
      pushUnique(gen);
      if (reasons.length >= 5) break;
    }
  }

  if (reasons.length === 0) {
    pushUnique(
      res.verdict === 'SAFE'
        ? 'No credential request, urgent coercion, or risky URL flags matched the submitted content.'
        : 'No verified official source proof or explicit risk trigger was confirmed in the provided input.'
    );
  }

  const reasonsTitle =
    res.verdict === 'SAFE'
      ? 'Why it appears safe'
      : res.verdict === 'VERIFY_FIRST'
        ? 'Why risk is low & verify-first'
        : res.verdict === 'CRITICAL SCAM' || res.verdict === 'SUSPICIOUS'
          ? 'Why this is flagged as spam / scam'
          : 'Why verification is inconclusive';

  return {
    whatItIs,
    reasonsTitle,
    reasons: reasons.slice(0, 5),
    riskFlags,
  };
}

interface VoiceSpeechRecognitionEvent {
  results: ArrayLike<
    ArrayLike<{ transcript: string }> & { isFinal?: boolean }
  >;
}

interface VoiceSpeechRecognition {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  continuous: boolean;
  onresult: ((event: VoiceSpeechRecognitionEvent) => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type VoiceSpeechRecognitionCtor = new () => VoiceSpeechRecognition;

interface ParsedUpiQrFields {
  pa?: string;
  pn?: string;
  am?: string;
  tn?: string;
}

function parseUpiQrParams(payload: string): ParsedUpiQrFields | null {
  const trimmed = payload.trim();
  if (!trimmed.toLowerCase().startsWith('upi://')) {
    return null;
  }
  const qIdx = trimmed.indexOf('?');
  if (qIdx === -1) return {};
  try {
    const params = new URLSearchParams(trimmed.slice(qIdx + 1));
    const fields: ParsedUpiQrFields = {};
    const pa = params.get('pa')?.trim();
    const pn = params.get('pn')?.trim();
    const am = params.get('am')?.trim();
    const tn = params.get('tn')?.trim();
    if (pa) fields.pa = pa;
    if (pn) fields.pn = pn;
    if (am) fields.am = am;
    if (tn) fields.tn = tn;
    return fields;
  } catch {
    return {};
  }
}

export const ScannerView: React.FC<ScannerViewProps> = ({
  activeTab,
  onChangeTab,
  onSaveToVault,
  onEscalateToCopilot,
}) => {
  // Tab A: Isolated NLP & URL Shield state
  const [smsText, setSmsText] = useState('');
  const [nlpExtraUrl, setNlpExtraUrl] = useState('');
  const [nlpInputMode, setNlpInputMode] = useState<'combined' | 'message' | 'url'>(
    'combined'
  );
  const [showNlpRetrainDrawer, setShowNlpRetrainDrawer] = useState(false);
  const [showTechnicalAudit, setShowTechnicalAudit] = useState(false);
  const [inspectedUrl, setInspectedUrl] = useState<string | null>(null);
  const [confirmOpenUrl, setConfirmOpenUrl] = useState<string | null>(null);
  const [uploadedMatterFileName, setUploadedMatterFileName] = useState<string | null>(
    null
  );
  const [urlMatterStats, setUrlMatterStats] = useState<UrlMatterMetrics | null>(
    null
  );
  const [showTrainingProof, setShowTrainingProof] = useState(false);
  const [urlMatterTrainBusy, setUrlMatterTrainBusy] = useState(false);
  const [urlMatterTrainNotice, setUrlMatterTrainNotice] = useState<string | null>(
    null
  );
  const [nlpResult, setNlpResult] = useState<NlpAnalysisResult | null>(null);
  const [nlpLoading, setNlpLoading] = useState(false);
  const nlpInputSpotlight = useScannerSpotlight<HTMLDivElement>();
  const nlpOutputSpotlight = useScannerSpotlight<HTMLDivElement>();

  // Tab B: Minimal Voice Guard state (empty by default)
  const [voiceFileName, setVoiceFileName] = useState('');
  const [voiceFileObj, setVoiceFileObj] = useState<File | null>(null);
  const [voiceAudioPreviewUrl, setVoiceAudioPreviewUrl] = useState<string | null>(
    null
  );
  const [voiceTranscript, setVoiceTranscript] = useState('');
  const [editableCallMatter, setEditableCallMatter] = useState('');
  const [reanalyzingMatter, setReanalyzingMatter] = useState(false);
  const [voiceResult, setVoiceResult] = useState<VoiceAnalysisResult | null>(null);
  const [voiceLoading, setVoiceLoading] = useState(false);
  const [showCallQuestions, setShowCallQuestions] = useState(false);
  const [voiceInputTab, setVoiceInputTab] = useState<'upload' | 'mic'>('upload');
  const [voiceListening, setVoiceListening] = useState(false);
  const [voiceMicLang, setVoiceMicLang] = useState<'en-IN' | 'te-IN' | 'hi-IN'>('en-IN');
  const [voiceMicError, setVoiceMicError] = useState<string | null>(null);
  const [showVoiceRetrainDrawer, setShowVoiceRetrainDrawer] = useState(false);
  const voiceInputSpotlight = useScannerSpotlight<HTMLDivElement>();
  const voiceOutputSpotlight = useScannerSpotlight<HTMLDivElement>();
  const voiceRecognitionRef = useRef<VoiceSpeechRecognition | null>(null);
  const voiceMicBaseTextRef = useRef('');

  useEffect(() => {
    return () => {
      if (voiceRecognitionRef.current) {
        try {
          voiceRecognitionRef.current.stop();
        } catch {
          // ignore cleanup errors
        }
        voiceRecognitionRef.current = null;
      }
    };
  }, []);

  // Trainable Call Authenticity ML Model state
  const [callMlStats, setCallMlStats] = useState<CallMlMetrics | null>(null);
  const [showCallTrainingProof, setShowCallTrainingProof] = useState(false);
  const [mlTrainingBusy, setMlTrainingBusy] = useState(false);
  const [mlTrainNotice, setMlTrainNotice] = useState<string | null>(null);

  useEffect(() => {
    void fetchCallMlStats().then((stats) => {
      if (stats) setCallMlStats(stats);
    });
  }, []);

  // Tab C: Minimal Visual & QR Shield state
  const [visionFileName, setVisionFileName] = useState('');
  const [uploadedFileObj, setUploadedFileObj] = useState<File | null>(null);
  const [uploadedImgUrl, setUploadedImgUrl] = useState<string | null>(null);
  const [editableVisualText, setEditableVisualText] = useState('');
  const [visionResult, setVisionResult] = useState<VisionAnalysisResult | null>(
    null
  );
  const [visionLoading, setVisionLoading] = useState(false);
  const [visionTrainBusy, setVisionTrainBusy] = useState(false);
  const [visionTrainNotice, setVisionTrainNotice] = useState<string | null>(
    null
  );
  const [visionTrainError, setVisionTrainError] = useState<string | null>(null);
  const [visionTrainingStatus, setVisionTrainingStatus] =
    useState<UrlMatterTrainingStatus | null>(null);
  const [showVisualEvidenceBreakdown, setShowVisualEvidenceBreakdown] =
    useState(false);
  const [visionImgDimensions, setVisionImgDimensions] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const [showVisionFullImage, setShowVisionFullImage] = useState(false);
  const [showVisionOcrText, setShowVisionOcrText] = useState(true);
  const [showVisionRetrainDrawer, setShowVisionRetrainDrawer] = useState(false);
  const visionInputSpotlight = useScannerSpotlight<HTMLDivElement>();
  const visionOutputSpotlight = useScannerSpotlight<HTMLDivElement>();

  // Shared fusion & vault state
  const [latestFusion, setLatestFusion] = useState<UnifiedScanResult | null>(
    null
  );
  const [savingVault, setSavingVault] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [fusionCopied, setFusionCopied] = useState(false);
  const fusionHeroSpotlight = useScannerSpotlight<HTMLDivElement>();

  const visionFileInputRef = useRef<HTMLInputElement | null>(null);
  const voiceFileInputRef = useRef<HTMLInputElement | null>(null);
  const matterFileInputRef = useRef<HTMLInputElement | null>(null);

  // Fetch live URL-Matter ML stats on mount (leave input empty by default)
  useEffect(() => {
    void fetchUrlMatterStats().then((stats) => {
      if (stats) setUrlMatterStats(stats);
    });
  }, []);

  const liveExtractedUrls = extractUrlsFromText(
    [smsText, nlpExtraUrl].filter(Boolean).join(' ')
  );

  const handleRunNlp = async (
    matter = smsText,
    extraUrl = nlpExtraUrl,
    modeOverride?: 'combined' | 'message' | 'url'
  ) => {
    const mode = modeOverride ?? nlpInputMode;
    const effectiveText = mode === 'url' ? '' : matter;
    const effectiveUrl = mode === 'message' ? '' : extraUrl;
    if (!effectiveText.trim() && !effectiveUrl.trim()) return;

    setNlpLoading(true);
    setSavedNotice(null);
    setShowTechnicalAudit(false);
    setInspectedUrl(null);
    setConfirmOpenUrl(null);
    const res = await analyzeUrlMatter(effectiveText, effectiveUrl);
    setNlpResult(res);
    if (res.mlMetrics) {
      setUrlMatterStats(res.mlMetrics);
    }
    setLatestFusion(res);
    setNlpLoading(false);
  };

  const handleApplyNlpPreset = (presetKey: keyof typeof NLP_PRESETS) => {
    const preset = NLP_PRESETS[presetKey];
    const targetMode: 'combined' | 'message' | 'url' = preset.url
      ? 'combined'
      : 'message';
    setNlpInputMode(targetMode);
    setSmsText(preset.message);
    setNlpExtraUrl(preset.url);
    setUploadedMatterFileName(null);
    setUrlMatterTrainNotice(null);
    void handleRunNlp(preset.message, preset.url, targetMode);
  };

  const handleClearMatterInput = () => {
    setSmsText('');
    setNlpExtraUrl('');
    setUploadedMatterFileName(null);
    setUrlMatterTrainNotice(null);
    setShowTechnicalAudit(false);
    setInspectedUrl(null);
    setConfirmOpenUrl(null);
    setNlpResult(null);
  };

  const handleMatterFileUpload = async (
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const rawContent = await file.text();
      const trimmed = rawContent.slice(0, 12000).trim();
      if (!trimmed) {
        setUrlMatterTrainNotice(`Uploaded file "${file.name}" had no readable text.`);
        return;
      }
      setUploadedMatterFileName(file.name);
      if (nlpInputMode === 'url') {
        setNlpInputMode('combined');
      }
      setSmsText(trimmed);
      setUrlMatterTrainNotice(null);
      void handleRunNlp(trimmed, nlpExtraUrl, nlpInputMode === 'url' ? 'combined' : nlpInputMode);
    } catch {
      setUrlMatterTrainNotice(`Could not read text from "${file.name}".`);
    }
  };

  const handleTrainUrlMatter = async (label: 0 | 1) => {
    const payloadText = (
      nlpResult?.trainablePayload ||
      [smsText, nlpExtraUrl].filter(Boolean).join(' ')
    ).trim();
    if (payloadText.length < 4) {
      setUrlMatterTrainNotice('Enter or upload text before training.');
      return;
    }
    setUrlMatterTrainBusy(true);
    setUrlMatterTrainNotice(null);
    const prevCount = urlMatterStats?.total_samples;
    const res = await trainUrlMatterModel({
      text: payloadText,
      label,
      trap_type: label === 0 ? 'safe_official_resource' : undefined,
    });
    if (!res) {
      setUrlMatterTrainBusy(false);
      setUrlMatterTrainNotice(
        'Backend unreachable: start FastAPI (`uvicorn main:app`) to retrain.'
      );
      return;
    }
    setUrlMatterStats(res.metrics);
    const rescored = await analyzeUrlMatter(
      nlpInputMode === 'url' ? '' : smsText || payloadText,
      nlpInputMode === 'message' ? '' : nlpExtraUrl
    );
    setNlpResult(rescored);
    setLatestFusion(rescored);
    setUrlMatterTrainBusy(false);
    if (res.training_message) {
      setUrlMatterTrainNotice(res.training_message);
    } else if (res.sample_updated || prevCount === res.metrics.total_samples) {
      setUrlMatterTrainNotice(
        `Updated existing sample (${res.metrics.total_samples} total). Input re-scored.`
      );
    } else {
      const countText =
        prevCount !== undefined
          ? `${prevCount} -> ${res.metrics.total_samples} samples`
          : `${res.metrics.total_samples} samples`;
      setUrlMatterTrainNotice(
        `Trained as ${label === 1 ? 'SCAM' : 'SAFE'} (${countText}). Input re-scored.`
      );
    }
  };

  const handleRunVoice = async (
    file = voiceFileName,
    transcript = voiceTranscript,
    fileObj = voiceFileObj
  ) => {
    setVoiceLoading(true);
    setSavedNotice(null);
    setShowCallQuestions(false);
    setMlTrainNotice(null);
    const res = await analyzeVoiceCall(file, transcript, false, fileObj);
    setVoiceResult(res);
    if (res.mlMetrics) {
      setCallMlStats(res.mlMetrics);
    }
    const extractedMatter = res.callMatter || res.transcript || '';
    const hasSpeech =
      res.speechDetected ??
      Boolean(
        extractedMatter &&
          extractedMatter.toLowerCase() !== 'no speech detected in media' &&
          extractedMatter.toLowerCase() !== 'no speech matter detected in media'
      );
    setEditableCallMatter(hasSpeech ? extractedMatter : '');
    if (hasSpeech && fileObj && !transcript.trim()) {
      setVoiceTranscript(extractedMatter);
    }
    setLatestFusion(res);
    setVoiceLoading(false);
  };

  const handleReanalyzeCallMatter = async () => {
    const edited = editableCallMatter.trim();
    if (!edited) return;
    setReanalyzingMatter(true);
    setShowCallQuestions(false);
    setMlTrainNotice(null);
    const rescored = await analyzeVoiceCall(
      voiceFileName || 'Live_Call_Transcript.txt',
      '',
      false,
      null,
      edited
    );
    setVoiceResult((prev) =>
      prev
        ? {
            ...rescored,
            audioReceived: prev.audioReceived,
            audioFilename: prev.audioFilename,
            audioSizeBytes: prev.audioSizeBytes,
            audioDurationSec: prev.audioDurationSec,
            asrStatus: 'user-transcript-override',
          }
        : rescored
    );
    setLatestFusion(rescored);
    setReanalyzingMatter(false);
  };

  const handleTrainCallModel = async (label: 0 | 1) => {
    const sampleText = (
      editableCallMatter ||
      voiceResult?.callMatter ||
      voiceResult?.transcript ||
      voiceTranscript ||
      ''
    ).trim();
    if (
      sampleText.length < 4 ||
      sampleText.toLowerCase() === 'no speech detected in media' ||
      sampleText.toLowerCase() === 'no speech matter detected in media'
    ) {
      setMlTrainNotice('Extract or enter spoken call matter before training.');
      return;
    }
    setMlTrainingBusy(true);
    setMlTrainNotice(null);
    const prevCount = callMlStats?.total_samples;
    const res = await trainCallModel({
      text: sampleText,
      label,
    });
    if (!res) {
      setMlTrainingBusy(false);
      setMlTrainNotice(
        'Backend unreachable: start FastAPI (`uvicorn main:app`) to retrain.'
      );
      return;
    }
    setCallMlStats(res.metrics);
    const rescored = await analyzeVoiceCall(
      voiceFileName || 'Live_Call_Transcript.txt',
      sampleText,
      false,
      null
    );
    setVoiceResult((prev) =>
      prev
        ? {
            ...rescored,
            audioReceived: prev.audioReceived,
            audioFilename: prev.audioFilename,
            audioSizeBytes: prev.audioSizeBytes,
            audioDurationSec: prev.audioDurationSec,
            asrStatus: prev.asrStatus,
            detectedLanguage: prev.detectedLanguage,
          }
        : rescored
    );
    setLatestFusion(rescored);
    setMlTrainingBusy(false);
    const countLabel =
      prevCount !== undefined
        ? `${prevCount} -> ${res.metrics.total_samples} samples`
        : `${res.metrics.total_samples} samples`;
    setMlTrainNotice(
      `Trained as ${label === 1 ? 'FAKE CALL' : 'REAL CALL'} (${countLabel}). Call re-scored.`
    );
  };

  const stopVoiceMic = () => {
    if (voiceRecognitionRef.current) {
      try {
        voiceRecognitionRef.current.stop();
      } catch {
        // ignore stop errors
      }
      voiceRecognitionRef.current = null;
    }
    setVoiceListening(false);
  };

  const startVoiceMic = () => {
    setVoiceMicError(null);
    if (typeof window === 'undefined') {
      setVoiceMicError('Live microphone capture is unavailable in this environment.');
      return;
    }
    const win = window as unknown as {
      SpeechRecognition?: VoiceSpeechRecognitionCtor;
      webkitSpeechRecognition?: VoiceSpeechRecognitionCtor;
    };
    const Recognition = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!Recognition) {
      setVoiceMicError(
        'Browser SpeechRecognition is unsupported here. Paste call matter below or upload an .mp4 / audio recording.'
      );
      return;
    }

    stopVoiceMic();
    try {
      const recognition = new Recognition();
      recognition.lang = voiceMicLang;
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;
      recognition.continuous = true;
      voiceMicBaseTextRef.current = voiceTranscript.trim();

      recognition.onresult = (event) => {
        let spoken = '';
        for (let i = 0; i < event.results.length; i++) {
          const piece = event.results[i][0]?.transcript || '';
          if (piece) spoken += `${spoken ? ' ' : ''}${piece.trim()}`;
        }
        const combined = [voiceMicBaseTextRef.current, spoken.trim()]
          .filter(Boolean)
          .join(' ');
        setVoiceTranscript(combined);
      };

      recognition.onerror = (event) => {
        const err = event?.error || 'unknown';
        if (err === 'not-allowed' || err === 'service-not-allowed') {
          setVoiceMicError(
            'Microphone access was denied. Allow mic permission in your browser or upload a call recording instead.'
          );
        } else if (err !== 'aborted') {
          setVoiceMicError(
            `Live mic stopped (${err}). You can retry, edit the captured matter, or upload audio.`
          );
        }
        setVoiceListening(false);
      };

      recognition.onend = () => {
        setVoiceListening(false);
        voiceRecognitionRef.current = null;
      };

      voiceRecognitionRef.current = recognition;
      recognition.start();
      setVoiceListening(true);
    } catch {
      setVoiceMicError(
        'Could not start live microphone capture. Please paste call text or upload an audio/.mp4 file.'
      );
      setVoiceListening(false);
    }
  };

  const clearVoiceInput = () => {
    stopVoiceMic();
    if (voiceAudioPreviewUrl) {
      URL.revokeObjectURL(voiceAudioPreviewUrl);
    }
    setVoiceAudioPreviewUrl(null);
    setVoiceFileObj(null);
    setVoiceFileName('');
    setVoiceTranscript('');
    setEditableCallMatter('');
    setVoiceResult(null);
    setShowCallQuestions(false);
    setMlTrainNotice(null);
    setVoiceMicError(null);
    setShowVoiceRetrainDrawer(false);
  };

  const selectVoiceMediaFile = (file: File | undefined | null) => {
    if (!file) return;
    stopVoiceMic();
    if (voiceAudioPreviewUrl) {
      URL.revokeObjectURL(voiceAudioPreviewUrl);
    }
    const mediaUrl = URL.createObjectURL(file);
    setVoiceAudioPreviewUrl(mediaUrl);
    setVoiceFileObj(file);
    setVoiceFileName(file.name);
    setVoiceTranscript('');
    setVoiceInputTab('upload');
    void handleRunVoice(file.name, '', file);
  };

  const handleVoiceFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    selectVoiceMediaFile(file);
  };

  const handleVoiceDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    selectVoiceMediaFile(file);
  };

  const clearVisionInput = () => {
    if (uploadedImgUrl) {
      URL.revokeObjectURL(uploadedImgUrl);
    }
    setUploadedImgUrl(null);
    setUploadedFileObj(null);
    setVisionFileName('');
    setEditableVisualText('');
    setVisionResult(null);
    setVisionTrainNotice(null);
    setVisionTrainError(null);
    setVisionTrainingStatus(null);
    setShowVisualEvidenceBreakdown(false);
    setVisionImgDimensions(null);
    setShowVisionFullImage(false);
    setShowVisionRetrainDrawer(false);
  };

  const handleRunVision = async (
    file = visionFileName,
    previewUrl = uploadedImgUrl,
    fileObj = uploadedFileObj
  ) => {
    if (!fileObj) return;
    setVisionLoading(true);
    setSavedNotice(null);
    setVisionTrainNotice(null);
    const res = await analyzeVisualQr(file, previewUrl, fileObj);
    setVisionResult(res);
    setEditableVisualText(res.extractedText || '');
    if (res.mlMetrics) {
      setUrlMatterStats(res.mlMetrics);
    }
    setLatestFusion(res);
    setVisionLoading(false);
  };

  const handleSelectVisionFile = (file: File | undefined | null) => {
    if (!file) return;
    if (uploadedImgUrl) {
      URL.revokeObjectURL(uploadedImgUrl);
    }
    const objectUrl = URL.createObjectURL(file);
    setUploadedFileObj(file);
    setVisionFileName(file.name);
    setUploadedImgUrl(objectUrl);
    setVisionResult(null);
    setEditableVisualText('');
    setVisionTrainNotice(null);
    setVisionTrainError(null);
    setVisionTrainingStatus(null);
    setShowVisualEvidenceBreakdown(false);
    setVisionImgDimensions(null);
    setShowVisionFullImage(false);
  };

  const handleVisionFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    handleSelectVisionFile(file);
  };

  const handleVisionDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    handleSelectVisionFile(file);
  };

  const handleVisionPaste = (e: React.ClipboardEvent<HTMLDivElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (item.kind === 'file' && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          handleSelectVisionFile(file);
          return;
        }
      }
    }
  };

  const handleTrainVisualMatter = async (label: 0 | 1) => {
    if (visionTrainBusy) return;
    setVisionTrainBusy(true);
    setVisionTrainNotice(null);
    setVisionTrainError(null);
    setVisionTrainingStatus(null);

    try {
      const qrPart = (visionResult?.qrCodes || [])
        .map((q) => q.payload)
        .filter(Boolean)
        .join(' ')
        .trim();
      const textPart = editableVisualText.trim();
      const primaryUrl =
        visionResult?.extractedIndicators?.urls?.[0] ||
        visionResult?.qrCodes?.find((q) => q.type === 'url')?.payload ||
        '';
      const resolvedFileName = (visionFileName || uploadedFileObj?.name || '').trim();

      let resolvedSha256 = (visionResult?.imageForensics?.sha256_hash || '').trim();
      if (!resolvedSha256 && uploadedFileObj && typeof crypto !== 'undefined' && crypto.subtle) {
        try {
          const buf = await uploadedFileObj.arrayBuffer();
          const digest = await crypto.subtle.digest('SHA-256', buf);
          resolvedSha256 = Array.from(new Uint8Array(digest))
            .map((b) => b.toString(16).padStart(2, '0'))
            .join('');
        } catch {
          // ignore WebCrypto fallback failure
        }
      }

      const payloadText =
        [qrPart, textPart].filter(Boolean).join('\n').trim() ||
        (visionResult?.trainablePayload || '').trim() ||
        (visionResult?.visualSignature || '').trim() ||
        (resolvedSha256 ? `visual_sha256:${resolvedSha256.slice(0, 32)}` : '') ||
        (resolvedFileName ? `visual_image:${resolvedFileName}` : '');

      if (payloadText.length < 4) {
        setVisionTrainError(
          'No QR payload, OCR text, or image hash available to train. Upload an image first.'
        );
        return;
      }

      const prevCount = urlMatterStats?.total_samples;
      const { data: res, error: trainError } = await trainUrlMatterModelDetailed({
        text: payloadText,
        label,
        trap_type: label === 0 ? 'safe_official_resource' : undefined,
        modality: 'visual_qr_shield',
        source: 'user_feedback',
        ocr_text: textPart || undefined,
        qr_payload: qrPart || undefined,
        url: primaryUrl || undefined,
        sha256: resolvedSha256 || undefined,
        file_name: resolvedFileName || undefined,
      });

      if (!res) {
        setVisionTrainError(
          trainError || 'Retrain failed: backend did not return a valid response.'
        );
        return;
      }

      const refreshedStats = await fetchUrlMatterStats();
      const latestStats = refreshedStats || res.metrics;
      setUrlMatterStats(latestStats);

      // Immediately re-scan using the reloaded .joblib classifier so the demo reflects the new verdict cleanly
      const rescored = uploadedFileObj
        ? await analyzeVisualQr(
            visionFileName || uploadedFileObj.name,
            uploadedImgUrl,
            uploadedFileObj,
            textPart && textPart !== (visionResult?.extractedText || '').trim()
              ? textPart
              : ''
          )
        : null;

      if (rescored) {
        setVisionResult(rescored);
        setLatestFusion(rescored);
      } else {
        const fallback = await analyzeUrlMatter(payloadText);
        setVisionResult((prev) =>
          prev
            ? {
                ...prev,
                verdict: fallback.verdict,
                riskScore: fallback.riskScore,
                mlVerdict:
                  fallback.verdict === 'CRITICAL SCAM'
                    ? 'SCAM_TRAP'
                    : fallback.verdict === 'SUSPICIOUS'
                      ? 'SUSPICIOUS'
                      : 'SAFE',
                scamProbability: fallback.scamProbability,
                detectedTrapType: fallback.detectedTrapType,
                reasons: fallback.realityCheck
                  ? [fallback.realityCheck]
                  : prev.reasons,
                trainablePayload: payloadText,
                mlMetrics: latestStats,
              }
            : prev
        );
      }

      // Preserve freshly persisted stats across re-scan
      setUrlMatterStats(latestStats);
      setVisionTrainingStatus(res.training_status || null);
      const countLabel = res.sample_updated
        ? `Updated existing sample (${latestStats.total_samples} total samples)`
        : prevCount !== undefined
          ? `${prevCount} -> ${latestStats.total_samples} samples`
          : `${latestStats.total_samples} samples`;
      const activeMlLabel = rescored?.mlClassification
        ? `${rescored.mlClassification.ml_verdict} (${(rescored.mlClassification.scam_probability * 100).toFixed(1)}% scam prob, ${rescored.mlClassification.model_version || latestStats.model_version || 'updated model'})`
        : latestStats.model_version || 'updated model';
      const caveat =
        rescored && rescored.verdict === 'NEEDS_CONTEXT' && label === 0
          ? ' • Overall verdict stays NEEDS_CONTEXT until official domain ownership is independently verified.'
          : '';
      setVisionTrainNotice(
        `Trained as ${label === 1 ? 'SCAM' : 'SAFE'} (${countLabel}). Re-scan used ${activeMlLabel}${caveat}`
      );
    } catch (err) {
      setVisionTrainError(
        err instanceof Error ? err.message : 'Unexpected error during model retraining.'
      );
    } finally {
      setVisionTrainBusy(false);
    }
  };

  const handleSaveVault = async (result: UnifiedScanResult) => {
    setSavingVault(true);
    await onSaveToVault(result);
    setSavingVault(false);
    setSavedNotice(
      `Sealed "${result.modality}" forensic snapshot into SHA-256 Evidence Vault.`
    );
  };

  const canAnalyzeNlp =
    nlpInputMode === 'url'
      ? Boolean(nlpExtraUrl.trim())
      : nlpInputMode === 'message'
        ? Boolean(smsText.trim())
        : Boolean(smsText.trim() || nlpExtraUrl.trim());

  const riskBarSegmentsFilled = nlpResult
    ? Math.max(1, Math.min(10, Math.round(nlpResult.riskScore / 10)))
    : 0;
  const riskSegmentColor = !nlpResult
    ? 'bg-white/10'
    : nlpResult.riskScore >= 70 || nlpResult.verdict === 'CRITICAL SCAM'
      ? 'bg-[#f43f5e]'
      : nlpResult.riskScore >= 35 || nlpResult.verdict === 'SUSPICIOUS'
        ? 'bg-[#f59e0b]'
        : 'bg-[#10b981]';

  return (
    <div className="space-y-6">
      {savedNotice && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          <span className="flex items-center gap-2 font-medium">
            <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
            {savedNotice}
          </span>
          <button
            onClick={() => setSavedNotice(null)}
            className="text-emerald-300 hover:text-white font-semibold cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* TAB A: DEDICATED ISOLATED NLP & URL SHIELD WORKSPACE */}
      {activeTab === 'nlp' && (
        <div className="space-y-5">
          {/* Executive Header Strip (Emerald/Teal Prismatic Accent) */}
          <section className="kn-card relative overflow-hidden px-5 py-4 sm:px-6">
            <div
              className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-emerald-400 via-teal-400 to-cyan-400 pointer-events-none"
              aria-hidden="true"
            />
            <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
              <div className="flex items-start gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-400/35 bg-gradient-to-br from-emerald-500/20 to-teal-500/15 text-emerald-300 shrink-0">
                  <ShieldCheck className="h-5 w-5" />
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h1 className="font-display text-lg sm:text-xl font-extrabold tracking-tight text-white">
                      NLP &amp; URL Shield
                    </h1>
                    {nlpResult && (
                      <span
                        className={`rounded-full border px-2.5 py-0.5 kn-mono text-[10px] font-semibold ${
                          nlpResult.isFallback
                            ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                            : 'border-emerald-400/35 bg-emerald-500/15 text-emerald-200'
                        }`}
                      >
                        {nlpResult.isFallback ? 'Offline Fallback' : 'Live ML Backend'}
                      </span>
                    )}
                    {urlMatterStats?.model_version && (
                      <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 kn-mono text-[10px] text-slate-300">
                        {urlMatterStats.model_version}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Calibrated ML + context-aware credential intent, allowlist validation, and URL entropy inspection.
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                {/* Compact Mode Switch: Combined / Message / URL */}
                <div
                  role="group"
                  aria-label="Scanner Input Mode"
                  className="inline-flex items-center rounded-xl border border-white/10 bg-[#060911]/80 p-1"
                >
                  {(
                    [
                      { id: 'combined', label: 'Combined' },
                      { id: 'message', label: 'Message' },
                      { id: 'url', label: 'URL' },
                    ] as const
                  ).map((modeOpt) => {
                    const isModeActive = nlpInputMode === modeOpt.id;
                    return (
                      <button
                        key={modeOpt.id}
                        type="button"
                        onClick={() => setNlpInputMode(modeOpt.id)}
                        className={`kn-press-detent rounded-lg px-3 py-1 text-[11px] font-semibold cursor-pointer ${
                          isModeActive
                            ? 'bg-gradient-to-r from-emerald-400 to-teal-400 text-[#060911] font-bold'
                            : 'text-slate-400 hover:text-slate-100'
                        }`}
                      >
                        {modeOpt.label}
                      </button>
                    );
                  })}
                </div>

                {/* Model Calibration / Proof Trigger */}
                <button
                  type="button"
                  onClick={() => setShowTrainingProof(true)}
                  className="kn-press-detent inline-flex items-center gap-2 rounded-xl border border-emerald-400/30 bg-emerald-500/10 hover:bg-emerald-500/20 px-3 py-1.5 kn-mono text-[11px] font-semibold text-emerald-200 cursor-pointer"
                >
                  <BrainCircuit className="h-3.5 w-3.5 text-emerald-300" />
                  <span>Model Proof</span>
                  {urlMatterStats && (
                    <span className="text-slate-300 hidden sm:inline">
                      • {(urlMatterStats.accuracy * 100).toFixed(1)}% Acc •{' '}
                      {(urlMatterStats.f1 * 100).toFixed(1)}% F1 •{' '}
                      {urlMatterStats.total_samples}
                    </span>
                  )}
                </button>
              </div>
            </div>
          </section>

          {/* Executive Two-Column Workspace */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Left Column: Spotlight-Enabled Input & Presets */}
            <div
              ref={nlpInputSpotlight.ref}
              onMouseMove={nlpInputSpotlight.onMouseMove}
              className="lg:col-span-6 kn-card kn-prism-frame kn-spotlight-card kn-spotlight-emerald overflow-hidden p-5 sm:p-6 space-y-4"
            >
              <div
                className="absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-emerald-400 via-teal-400 to-cyan-400 pointer-events-none"
                aria-hidden="true"
              />

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="kn-mono text-[10px] font-bold uppercase tracking-wider text-[#10b981]">
                    Input &amp; Presets
                  </span>
                  <h2 className="font-display text-sm font-bold text-white">
                    {nlpInputMode === 'url'
                      ? 'Inspect Suspicious URL'
                      : nlpInputMode === 'message'
                        ? 'Inspect SMS / Message Matter'
                        : 'Inspect Message & Embedded URLs'}
                  </h2>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => matterFileInputRef.current?.click()}
                    className="kn-press-detent inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] px-2.5 py-1.5 text-[11px] font-medium text-slate-200 cursor-pointer"
                  >
                    <Upload className="h-3 w-3 text-emerald-300" />
                    <span>Upload (.txt/.eml)</span>
                  </button>
                  {(smsText || nlpExtraUrl || nlpResult) && (
                    <button
                      type="button"
                      onClick={handleClearMatterInput}
                      className="kn-press-detent inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#060911]/70 hover:text-white px-2.5 py-1.5 text-[11px] text-slate-400 cursor-pointer"
                    >
                      <RotateCcw className="h-3 w-3" />
                      <span>Reset</span>
                    </button>
                  )}
                </div>

                <input
                  ref={matterFileInputRef}
                  type="file"
                  accept=".txt,.eml,.html,.htm,text/plain,text/html"
                  onChange={handleMatterFileUpload}
                  className="hidden"
                />
              </div>

              {uploadedMatterFileName && (
                <div className="flex items-center justify-between rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-3 py-1.5 text-[11px] text-emerald-100">
                  <span className="truncate">Loaded: {uploadedMatterFileName}</span>
                  <button
                    type="button"
                    onClick={() => setUploadedMatterFileName(null)}
                    className="text-emerald-300 hover:text-white cursor-pointer shrink-0 ml-2"
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {nlpInputMode !== 'url' && (
                <div className="space-y-1.5">
                  <label className="text-[11px] font-semibold text-slate-300">
                    SMS, WhatsApp, Email, or Job Offer Text
                  </label>
                  <textarea
                    rows={nlpInputMode === 'message' ? 8 : 6}
                    value={smsText}
                    onChange={(e) => setSmsText(e.target.value)}
                    placeholder="Paste suspicious SMS, WhatsApp/Telegram message, KYC alert, or offer letter text..."
                    className="w-full rounded-xl border border-white/10 bg-[#060911]/85 px-3.5 py-3 text-sm text-slate-100 leading-relaxed placeholder:text-slate-500 focus:border-emerald-400/60 focus:outline-none"
                  />
                </div>
              )}

              {nlpInputMode !== 'message' && (
                <div className="space-y-1.5">
                  <label className="text-[11px] font-semibold text-slate-300">
                    Target URL {nlpInputMode === 'combined' ? '(Optional)' : ''}
                  </label>
                  <div className="relative">
                    <Link2 className="h-4 w-4 text-emerald-400/80 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={nlpExtraUrl}
                      onChange={(e) => setNlpExtraUrl(e.target.value)}
                      placeholder="https://example-login-verify.xyz/..."
                      className="w-full rounded-xl border border-white/10 bg-[#060911]/85 pl-9 pr-3.5 py-2.5 kn-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-400/60 focus:outline-none"
                    />
                  </div>
                </div>
              )}

              {liveExtractedUrls.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <span className="text-[10px] kn-mono uppercase text-slate-400 mr-1">
                    Detected URLs:
                  </span>
                  {liveExtractedUrls.map((u) => (
                    <span
                      key={u}
                      className="inline-flex items-center gap-1 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 kn-mono text-[11px] text-emerald-200 break-all"
                    >
                      <Globe2 className="h-3 w-3 shrink-0 text-emerald-300" />
                      {u}
                    </span>
                  ))}
                </div>
              )}

              {/* Compact Preset Chips */}
              <div className="space-y-1.5 pt-1 border-t border-white/[0.07]">
                <div className="flex items-center gap-1.5 text-[10px] kn-mono uppercase tracking-wider text-slate-400">
                  <Sparkles className="h-3 w-3 text-emerald-300" />
                  <span>Quick Indian Cyber Test Presets</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(
                    [
                      { key: 'digitalArrest', label: 'Digital Arrest' },
                      { key: 'fakeSbiKyc', label: 'Fake SBI KYC' },
                      { key: 'fakeInternship', label: 'Fake Internship' },
                      { key: 'paidCourseTrap', label: 'Course Fee Trap' },
                      { key: 'safeOfficial', label: 'Safe Official Portal' },
                    ] as const
                  ).map((chip) => (
                    <button
                      key={chip.key}
                      type="button"
                      onClick={() => handleApplyNlpPreset(chip.key)}
                      className={`kn-press-detent rounded-lg border px-2.5 py-1 text-[11px] font-medium cursor-pointer ${
                        chip.key === 'safeOfficial'
                          ? 'border-emerald-400/30 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-200'
                          : 'border-white/10 bg-white/[0.04] hover:bg-white/[0.09] text-slate-200'
                      }`}
                    >
                      {chip.label}
                    </button>
                  ))}
                </div>
              </div>

              <button
                type="button"
                onClick={() => void handleRunNlp()}
                disabled={nlpLoading || !canAnalyzeNlp}
                className="kn-press-detent w-full flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-emerald-400 via-teal-400 to-cyan-400 hover:from-emerald-300 hover:to-cyan-300 disabled:opacity-45 px-4 py-2.5 text-xs font-bold text-[#060911] cursor-pointer"
              >
                <ScanSearch className="h-4 w-4" />
                <span>{nlpLoading ? 'Analyzing Threat Signals...' : 'Analyze Threat'}</span>
              </button>
            </div>

            {/* Right Column: Verdict, Segmented Bar, Grounded Proof & Actions */}
            <div
              ref={nlpOutputSpotlight.ref}
              onMouseMove={nlpOutputSpotlight.onMouseMove}
              className="lg:col-span-6 kn-card kn-spotlight-card kn-spotlight-emerald overflow-hidden p-5 sm:p-6 space-y-4"
            >
              {nlpResult ? (
                <>
                  {(nlpResult.isFallback || nlpResult.backendError) && (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-400/30 bg-amber-500/[0.08] px-3 py-1.5 text-[11px] text-amber-200">
                      <span className="inline-flex items-center gap-1.5">
                        <Info className="h-3.5 w-3.5 text-amber-300 shrink-0" />
                        <span className="font-semibold">Offline Heuristic Mode:</span>
                        <span className="text-amber-100/90">
                          Local rules &amp; static URL parse active (no live ML or WHOIS fetch).
                        </span>
                      </span>
                      {nlpResult.backendError && (
                        <span
                          title={nlpResult.backendError}
                          className="kn-mono text-[10px] text-amber-300/80 underline decoration-dotted cursor-help"
                        >
                          Offline details
                        </span>
                      )}
                    </div>
                  )}

                  {/* Verdict & Tabular Risk Score Header */}
                  <div className="space-y-3 border-b border-white/[0.08] pb-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0">
                        <span className="kn-mono text-[10px] font-bold uppercase tracking-wider text-slate-400">
                          Classification Verdict
                        </span>
                        <h3 className="font-display text-base sm:text-lg font-extrabold text-white mt-0.5">
                          {nlpResult.detectedCategory}
                        </h3>
                        {nlpResult.detectedTrapType && (
                          <div className="kn-mono text-[11px] text-amber-300 mt-0.5">
                            {nlpResult.detectedTrapType}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-3 shrink-0">
                        <div className="text-right">
                          <div className="kn-mono text-[10px] uppercase text-slate-400">
                            Risk Score
                          </div>
                          <div className="kn-mono text-2xl font-extrabold text-white kn-tabular leading-tight">
                            {nlpResult.riskScore}
                            <span className="text-xs font-semibold text-slate-400">
                              /100
                            </span>
                          </div>
                          {nlpResult.scamProbability !== undefined && (
                            <div className="kn-mono text-[10px] text-slate-400 kn-tabular">
                              ML Prob {(nlpResult.scamProbability * 100).toFixed(1)}%
                            </div>
                          )}
                        </div>
                        <SeverityBadge verdict={nlpResult.verdict} size="md" />
                      </div>
                    </div>

                    {/* Segmented Risk Bar */}
                    <div className="space-y-1">
                      <div className="grid grid-cols-10 gap-1" aria-hidden="true">
                        {Array.from({ length: 10 }).map((_, idx) => (
                          <span
                            key={idx}
                            className={`h-1.5 rounded-full ${
                              idx < riskBarSegmentsFilled
                                ? riskSegmentColor
                                : 'bg-white/10'
                            }`}
                          />
                        ))}
                      </div>
                    </div>

                    {/* Plain-Language Summary: What this message is -> Recommended Next Steps -> Why & Chips */}
                    {(() => {
                      const plain = buildPlainLanguageSummary(nlpResult);
                      const nextSteps = (
                        nlpResult.recommendations &&
                        nlpResult.recommendations.length > 0
                          ? nlpResult.recommendations
                          : nlpResult.dos || []
                      ).slice(0, 3);
                      return (
                        <div className="rounded-xl border border-white/10 bg-[#060911]/70 px-3.5 py-3 space-y-2.5">
                          <div>
                            <div className="kn-mono text-[10px] uppercase tracking-wider text-cyan-300 font-bold">
                              What this message is
                            </div>
                            <p className="text-xs text-slate-100 leading-relaxed mt-0.5">
                              {plain.whatItIs}
                            </p>
                          </div>

                          {nextSteps.length > 0 && (
                            <div className="rounded-lg border border-cyan-400/20 bg-cyan-500/[0.05] px-3 py-2.5 space-y-1.5">
                              <div className="kn-mono text-[10px] uppercase tracking-wider text-cyan-300 font-bold flex items-center gap-1.5">
                                <CheckCircle2 className="h-3.5 w-3.5" />
                                <span>Recommended Next Steps</span>
                              </div>
                              <ul className="list-disc pl-4 space-y-1 text-xs text-slate-100 leading-relaxed">
                                {nextSteps.map((step, idx) => (
                                  <li key={idx}>{step}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          <div className="pt-1.5 border-t border-white/[0.07]">
                            <div className="kn-mono text-[10px] uppercase tracking-wider text-slate-300 font-bold">
                              {plain.reasonsTitle}
                            </div>
                            <ul className="mt-1 list-disc pl-4 space-y-0.5 text-[11px] text-slate-200">
                              {plain.reasons.map((reason, idx) => (
                                <li key={idx}>{reason}</li>
                              ))}
                            </ul>
                          </div>

                          {plain.riskFlags.length > 0 && (
                            <div className="pt-1.5 border-t border-white/[0.07] space-y-1">
                              <div className="kn-mono text-[10px] uppercase tracking-wider text-rose-300 font-bold">
                                Risk flags
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {plain.riskFlags.map((flag) => (
                                  <span
                                    key={flag}
                                    className="rounded border border-rose-500/35 bg-rose-500/10 px-1.5 py-0.5 kn-mono text-[10px] text-rose-200"
                                  >
                                    {flag}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })()}

                    {/* Domain Allowlist, Entropy & WHOIS Chips (hide Entropy/WHOIS on message-only NO_URL scans) */}
                    {(() => {
                      const hasUrlForBadges =
                        Boolean(
                          nlpResult.extractedUrlsBreakdown?.length ||
                            nlpResult.extractedIndicators.urls.length
                        ) &&
                        nlpResult.urlStatus !== 'NO_URL' &&
                        nlpResult.urlClassification !== 'NO_URL';
                      return (
                        <div className="flex flex-wrap items-center gap-1.5 pt-1">
                          <span className="rounded-md border border-white/10 bg-[#060911]/70 px-2 py-0.5 kn-mono text-[10px] text-slate-200">
                            URL Status:{' '}
                            {hasUrlForBadges
                              ? nlpResult.urlStatus ||
                                nlpResult.urlClassification ||
                                'NONE'
                              : 'NO_URL'}
                          </span>
                          {hasUrlForBadges && (
                            <>
                              <span className="rounded-md border border-white/10 bg-[#060911]/70 px-2 py-0.5 kn-mono text-[10px] text-cyan-200">
                                Entropy: {nlpResult.urlShannonEntropy.toFixed(2)}
                              </span>
                              <span className="rounded-md border border-white/10 bg-[#060911]/70 px-2 py-0.5 kn-mono text-[10px] text-slate-300">
                                WHOIS Age:{' '}
                                {nlpResult.domainAgeDays !== null
                                  ? `${nlpResult.domainAgeDays}d`
                                  : 'Unavailable'}
                              </span>
                            </>
                          )}
                          {nlpResult.lexicalFlags?.map((flag) => (
                            <span
                              key={flag}
                              className={`rounded-md border px-2 py-0.5 kn-mono text-[10px] font-semibold ${
                                flag === 'VERIFIED_OFFICIAL_DOMAIN'
                                  ? 'border-emerald-400/35 bg-emerald-500/15 text-emerald-200'
                                  : flag === 'INSUFFICIENT_REPUTATION_DATA'
                                    ? 'border-sky-400/30 bg-sky-500/10 text-sky-200'
                                    : 'border-amber-400/35 bg-amber-500/10 text-amber-200'
                              }`}
                            >
                              {flag}
                            </span>
                          ))}
                          {nlpResult.reasonCodes
                            ?.filter(
                              (code) =>
                                !(nlpResult.lexicalFlags || []).some(
                                  (f) => f.split(' ')[0].toUpperCase() === code
                                )
                            )
                            .map((code) => (
                              <span
                                key={`rc-${code}`}
                                className={`rounded-md border px-2 py-0.5 kn-mono text-[10px] font-semibold ${
                                  nlpResult.verdict === 'SAFE'
                                    ? 'border-emerald-400/30 bg-emerald-500/10 text-emerald-200'
                                    : nlpResult.verdict === 'NEEDS_CONTEXT' ||
                                        nlpResult.verdict === 'VERIFY_FIRST' ||
                                        nlpResult.verdict === 'UNKNOWN'
                                      ? 'border-sky-400/30 bg-sky-500/10 text-sky-200'
                                      : 'border-rose-400/35 bg-rose-500/10 text-rose-200'
                                }`}
                              >
                                {code}
                              </span>
                            ))}
                        </div>
                      );
                    })()}
                  </div>

                  {/* Click/Inspect URL — What's inside */}
                  {(() => {
                    const candidateUrls = Array.from(
                      new Set(
                        [
                          ...(nlpResult.extractedUrlsBreakdown?.map((b) => b.url) || []),
                          ...nlpResult.extractedIndicators.urls,
                          ...liveExtractedUrls,
                          ...(nlpExtraUrl.trim() ? [nlpExtraUrl.trim()] : []),
                        ].filter(Boolean)
                      )
                    );
                    if (candidateUrls.length === 0) return null;

                    return (
                      <div className="space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11px] font-semibold text-slate-200 inline-flex items-center gap-1.5">
                            <Globe2 className="h-3.5 w-3.5 text-cyan-300" />
                            <span>URL Inspector (Click URL to see what&apos;s inside)</span>
                          </span>
                          <span className="kn-mono text-[10px] text-slate-400">
                            {candidateUrls.length} URL(s)
                          </span>
                        </div>

                        <div className="space-y-2">
                          {candidateUrls.map((rawUrl) => {
                            const breakdownItem =
                              nlpResult.extractedUrlsBreakdown?.find(
                                (b) => b.url === rawUrl
                              );
                            const parsed = parseUrlForInspection(rawUrl);
                            const isExpanded =
                              inspectedUrl === rawUrl ||
                              (inspectedUrl === null && candidateUrls.length === 1);
                            const requiresOpenWarning =
                              nlpResult.verdict !== 'SAFE' ||
                              parsed?.protocol !== 'HTTPS' ||
                              (breakdownItem && breakdownItem.verdict !== 'SAFE');

                            return (
                              <div
                                key={rawUrl}
                                className="rounded-xl border border-white/[0.09] bg-[#060911]/80 overflow-hidden"
                              >
                                <button
                                  type="button"
                                  onClick={() =>
                                    setInspectedUrl((prev) =>
                                      prev === rawUrl ? '' : rawUrl
                                    )
                                  }
                                  aria-expanded={isExpanded}
                                  className="w-full flex items-center justify-between gap-2 px-3 py-2 text-xs text-left hover:bg-white/[0.03] transition-colors cursor-pointer"
                                >
                                  <span className="inline-flex items-center gap-1.5 min-w-0">
                                    {parsed?.protocol === 'HTTPS' ? (
                                      <Lock className="h-3 w-3 text-emerald-300 shrink-0" />
                                    ) : (
                                      <Unlock className="h-3 w-3 text-rose-300 shrink-0" />
                                    )}
                                    <span className="kn-mono text-cyan-200 truncate">
                                      {rawUrl}
                                    </span>
                                  </span>

                                  <div className="flex items-center gap-2 shrink-0">
                                    {breakdownItem && (() => {
                                      const inspectorBadge =
                                        breakdownItem.url_classification === 'ATS_PORTAL' ||
                                        breakdownItem.reputation === 'ATS_HOSTED_PORTAL'
                                          ? 'ATS_PORTAL'
                                          : breakdownItem.verdict === 'VERIFY_FIRST' ||
                                              breakdownItem.url_classification === 'VERIFY_FIRST' ||
                                              breakdownItem.reputation === 'NON_STANDARD_BRAND_DOMAIN'
                                            ? 'VERIFY_FIRST'
                                            : breakdownItem.verdict;
                                      return (
                                        <>
                                          <span className="kn-mono font-bold text-white kn-tabular">
                                            {(breakdownItem.scam_probability * 100).toFixed(1)}%
                                          </span>
                                          <span
                                            className={`rounded-full border px-2 py-0.5 kn-mono text-[10px] font-bold ${
                                              inspectorBadge === 'SCAM_TRAP'
                                                ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                                                : inspectorBadge === 'SUSPICIOUS'
                                                  ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                                                  : inspectorBadge === 'ATS_PORTAL' ||
                                                      inspectorBadge === 'VERIFY_FIRST'
                                                    ? 'border-teal-400/40 bg-teal-500/15 text-teal-200'
                                                    : inspectorBadge === 'UNKNOWN'
                                                      ? 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                                                      : 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                                            }`}
                                          >
                                            {inspectorBadge}
                                          </span>
                                        </>
                                      );
                                    })()}
                                    {isExpanded ? (
                                      <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
                                    ) : (
                                      <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
                                    )}
                                  </div>
                                </button>

                                {isExpanded && (
                                  <div className="border-t border-white/[0.07] px-3 py-2.5 space-y-2 text-[11px]">
                                    {(breakdownItem?.destination_preview ||
                                      breakdownItem?.live_metadata) && (() => {
                                      const lm = breakdownItem?.live_metadata;
                                      const preview =
                                        breakdownItem?.destination_preview;
                                      const resolvedTitle =
                                        lm?.page_title || preview?.page_title;
                                      const isLiveMeta =
                                        Boolean(resolvedTitle) ||
                                        lm?.source === 'LIVE_METADATA' ||
                                        preview?.source === 'LIVE_METADATA';

                                      const httpBadge = (() => {
                                        if (!lm) return null;
                                        if (lm.fetch_status === 'OK') {
                                          return {
                                            label: lm.http_status
                                              ? `${lm.http_status} OK`
                                              : '200 OK',
                                            cls: 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200',
                                          };
                                        }
                                        if (lm.fetch_status === 'NOT_FOUND') {
                                          return {
                                            label: `${lm.http_status || 404} Not Found`,
                                            cls: 'border-amber-400/40 bg-amber-500/15 text-amber-200',
                                          };
                                        }
                                        if (lm.fetch_status === 'BLOCKED') {
                                          return {
                                            label: lm.http_status
                                              ? `Blocked (${lm.http_status})`
                                              : 'Blocked',
                                            cls: 'border-amber-400/40 bg-amber-500/15 text-amber-200',
                                          };
                                        }
                                        if (lm.fetch_status === 'SSRF_BLOCKED') {
                                          return {
                                            label: 'SSRF Blocked',
                                            cls: 'border-rose-500/40 bg-rose-500/15 text-rose-200',
                                          };
                                        }
                                        if (lm.fetch_status === 'TIMEOUT') {
                                          return {
                                            label: 'Timeout',
                                            cls: 'border-amber-400/40 bg-amber-500/15 text-amber-200',
                                          };
                                        }
                                        if (lm.fetch_status === 'UNAVAILABLE') {
                                          return {
                                            label: 'Unavailable',
                                            cls: 'border-white/15 bg-white/[0.06] text-slate-300',
                                          };
                                        }
                                        if (lm.fetch_status === 'SKIPPED') {
                                          return {
                                            label: 'Fetch Skipped',
                                            cls: 'border-white/15 bg-white/[0.06] text-slate-300',
                                          };
                                        }
                                        return {
                                          label: lm.http_status
                                            ? `HTTP ${lm.http_status}`
                                            : 'Fetch Error',
                                          cls: 'border-rose-500/40 bg-rose-500/15 text-rose-200',
                                        };
                                      })();

                                      const rawRedirectHosts =
                                        lm?.redirect_hops &&
                                        lm.redirect_hops.length > 0
                                          ? [
                                              ...lm.redirect_hops,
                                              ...(lm.final_url ? [lm.final_url] : []),
                                            ]
                                              .map(
                                                (u) =>
                                                  parseUrlForInspection(u)
                                                    ?.hostname || u
                                              )
                                              .filter(Boolean)
                                          : [];
                                      const redirectHosts: string[] = [];
                                      for (const rh of rawRedirectHosts) {
                                        if (
                                          redirectHosts.length === 0 ||
                                          redirectHosts[
                                            redirectHosts.length - 1
                                          ].toLowerCase() !== rh.toLowerCase()
                                        ) {
                                          redirectHosts.push(rh);
                                        }
                                      }
                                      const distinctRedirectHostCount = new Set(
                                        redirectHosts.map((h) => h.toLowerCase())
                                      ).size;
                                      const showRedirectChain =
                                        redirectHosts.length > 1 &&
                                        distinctRedirectHostCount > 1;

                                      return (
                                        <div className="rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-2 space-y-1.5">
                                          <div className="flex flex-wrap items-center justify-between gap-2">
                                            <span className="kn-mono text-[10px] uppercase tracking-wider text-slate-300 font-semibold">
                                              What Happens If You Open This Link
                                            </span>
                                            <div className="flex flex-wrap items-center gap-1.5">
                                              {httpBadge && (
                                                <span
                                                  className={`rounded-full border px-2 py-0.5 kn-mono text-[10px] font-bold ${httpBadge.cls}`}
                                                >
                                                  {httpBadge.label}
                                                </span>
                                              )}
                                              {preview && (
                                                <span
                                                  className={`rounded-full border px-2 py-0.5 kn-mono text-[10px] font-bold ${
                                                    preview.open_safety ===
                                                    'SAFE_TO_OPEN'
                                                      ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                                                      : preview.open_safety ===
                                                          'DO_NOT_OPEN'
                                                        ? 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                                                        : 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                                                  }`}
                                                >
                                                  {preview.open_safety ===
                                                  'SAFE_TO_OPEN'
                                                    ? 'Safe to open'
                                                    : preview.open_safety ===
                                                        'DO_NOT_OPEN'
                                                      ? 'Do NOT open'
                                                      : 'Verify first'}
                                                </span>
                                              )}
                                              <span
                                                className={`rounded border px-1.5 py-0.5 kn-mono text-[9px] ${
                                                  isLiveMeta
                                                    ? 'border-cyan-400/35 bg-cyan-500/10 text-cyan-200 font-semibold'
                                                    : 'border-white/10 bg-[#060911]/80 text-slate-300'
                                                }`}
                                              >
                                                {isLiveMeta
                                                  ? 'Live page title'
                                                  : 'Domain & path preview'}
                                              </span>
                                            </div>
                                          </div>

                                          {preview && (
                                            <p className="text-[11px] text-slate-100 leading-relaxed">
                                              {preview.summary}
                                            </p>
                                          )}

                                          {resolvedTitle && (
                                            <div className="text-[10px] kn-mono text-cyan-200 truncate">
                                              Page title: {resolvedTitle}
                                            </div>
                                          )}

                                          {lm?.meta_description && (
                                            <p className="text-[10px] text-slate-300 line-clamp-2 mb-1">
                                              Meta description:{' '}
                                              {lm.meta_description}
                                            </p>
                                          )}

                                          {showRedirectChain && (
                                            <div className="flex flex-wrap items-center gap-1.5 mt-1.5 pt-1.5 border-t border-white/[0.06] text-[10px] kn-mono">
                                              <span className="text-slate-400">
                                                Redirect chain:
                                              </span>
                                              <span className="text-amber-200 break-all">
                                                {redirectHosts.join(' → ')}
                                              </span>
                                              {lm?.cross_domain_redirect && (
                                                <span className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 text-[9px] text-rose-200 font-bold">
                                                  Cross-domain redirect
                                                </span>
                                              )}
                                            </div>
                                          )}

                                          {lm &&
                                            lm.fetch_status !== 'OK' &&
                                            lm.reason && (
                                              <div className="text-[10px] kn-mono text-slate-400">
                                                Status note: {lm.reason}
                                              </div>
                                            )}
                                        </div>
                                      );
                                    })()}

                                    <div className="flex flex-wrap items-center justify-between gap-2">
                                      <span
                                        className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 kn-mono text-[10px] ${
                                          nlpResult.isFallback
                                            ? 'border-amber-400/35 bg-amber-500/10 text-amber-200'
                                            : 'border-cyan-400/30 bg-cyan-500/10 text-cyan-200'
                                        }`}
                                      >
                                        {nlpResult.isFallback
                                          ? 'Offline static parse only — no live page fetched'
                                          : breakdownItem?.live_metadata
                                                ?.fetch_status === 'OK'
                                            ? 'SSRF-guarded live HTML inspection (<=50KB, no JS)'
                                            : 'Live ML + lexical/WHOIS audit (external HTML unavailable or skipped)'}
                                      </span>

                                      {parsed && (
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setConfirmOpenUrl((prev) =>
                                              prev === rawUrl ? null : rawUrl
                                            )
                                          }
                                          className="kn-press-detent inline-flex items-center gap-1 rounded border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] px-2 py-0.5 kn-mono text-[10px] text-slate-200 cursor-pointer"
                                        >
                                          <ExternalLink className="h-3 w-3" />
                                          <span>Open Externally</span>
                                        </button>
                                      )}
                                    </div>

                                    {confirmOpenUrl === rawUrl && parsed && (
                                      <div className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-2 space-y-1.5 text-[11px]">
                                        <p className="text-rose-100">
                                          {requiresOpenWarning
                                            ? `Warning: Risk is ${nlpResult.verdict} (${parsed.protocol}). Opening ${parsed.hostname} externally is not recommended.`
                                            : `Confirm opening verified link (${parsed.hostname}) in a new browser tab.`}
                                        </p>
                                        <div className="flex items-center gap-2">
                                          <a
                                            href={parsed.normalizedUrl}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            onClick={() => setConfirmOpenUrl(null)}
                                            className="rounded bg-rose-500/80 hover:bg-rose-500 px-2 py-0.5 text-[10px] font-bold text-white"
                                          >
                                            Proceed to Tab
                                          </a>
                                          <button
                                            type="button"
                                            onClick={() => setConfirmOpenUrl(null)}
                                            className="rounded border border-white/15 px-2 py-0.5 text-[10px] text-slate-200 cursor-pointer"
                                          >
                                            Cancel
                                          </button>
                                        </div>
                                      </div>
                                    )}

                                    {parsed ? (
                                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 kn-mono text-[10px]">
                                        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5">
                                          <span className="text-slate-400">Protocol: </span>
                                          <span
                                            className={
                                              parsed.protocol === 'HTTPS'
                                                ? 'text-emerald-300 font-bold'
                                                : 'text-rose-300 font-bold'
                                            }
                                          >
                                            {parsed.protocol}
                                            {!parsed.hadExplicitScheme
                                              ? ' (assumed for parse)'
                                              : parsed.protocol === 'HTTP'
                                                ? ' (Unencrypted warning)'
                                                : ''}
                                          </span>
                                        </div>
                                        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5 truncate">
                                          <span className="text-slate-400">Host / Domain: </span>
                                          <span className="text-white">{parsed.hostname}</span>
                                        </div>
                                        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5 truncate">
                                          <span className="text-slate-400">Subdomain: </span>
                                          <span className="text-cyan-200">{parsed.subdomain}</span>
                                        </div>
                                        <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5 truncate">
                                          <span className="text-slate-400">Path: </span>
                                          <span className="text-slate-200">{parsed.pathname}</span>
                                        </div>
                                      </div>
                                    ) : (
                                      <p className="text-amber-200">
                                        Could not structurally parse this URL string locally.
                                      </p>
                                    )}

                                    {parsed && parsed.queryParams.length > 0 && (
                                      <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5 space-y-1">
                                        <div className="kn-mono text-[10px] text-slate-400">
                                          Query / Tracking Params ({parsed.queryParams.length}):
                                        </div>
                                        <div className="flex flex-wrap gap-1">
                                          {parsed.queryParams.map(([k, v], qIdx) => (
                                            <span
                                              key={`${k}-${qIdx}`}
                                              className="rounded border border-white/10 bg-[#060911] px-1.5 py-0.5 kn-mono text-[10px] text-amber-200 break-all"
                                            >
                                              {k}={v}
                                            </span>
                                          ))}
                                        </div>
                                      </div>
                                    )}

                                    {parsed &&
                                      (parsed.isShortener ||
                                        parsed.hasPunycodeOrNonAscii ||
                                        parsed.suspiciousTld ||
                                        parsed.hasAtRedirect) && (
                                        <div className="flex flex-wrap gap-1.5 pt-0.5">
                                          {parsed.isShortener && (
                                            <span className="rounded border border-amber-400/35 bg-amber-500/10 px-2 py-0.5 kn-mono text-[10px] text-amber-200">
                                              URL Shortener (destination hidden without redirect check)
                                            </span>
                                          )}
                                          {parsed.hasPunycodeOrNonAscii && (
                                            <span className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 kn-mono text-[10px] text-rose-200">
                                              Homograph / Punycode Characters Detected
                                            </span>
                                          )}
                                          {parsed.suspiciousTld && (
                                            <span className="rounded border border-amber-400/35 bg-amber-500/10 px-2 py-0.5 kn-mono text-[10px] text-amber-200">
                                              High-Risk TLD ({parsed.suspiciousTld})
                                            </span>
                                          )}
                                          {parsed.hasAtRedirect && (
                                            <span className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 kn-mono text-[10px] text-rose-200">
                                              &quot;@&quot; Authority Redirect Pattern
                                            </span>
                                          )}
                                        </div>
                                      )}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })()}

                  {/* Collapsible Technical Proof & Audit (<details> closed by default) */}
                  {(() => {
                    const plainKeys = new Set(
                      buildPlainLanguageSummary(nlpResult).reasons.map(
                        normalizeNoteKey
                      )
                    );
                    const realityText = (
                      nlpResult.realityCheck || nlpResult.summary
                    ).trim();
                    const realityKey = normalizeNoteKey(realityText);
                    const dedupSeen = new Set<string>(plainKeys);
                    if (realityKey) dedupSeen.add(realityKey);

                    const uniqueDetectedEvidence = (
                      nlpResult.detectedEvidence || []
                    ).filter((item) => {
                      const k = normalizeNoteKey(item);
                      if (!k || dedupSeen.has(k)) return false;
                      dedupSeen.add(k);
                      return true;
                    });

                    const uniqueGeneralIndicators = (
                      nlpResult.generalRiskIndicators || []
                    ).filter((item) => {
                      const k = normalizeNoteKey(item);
                      if (!k || dedupSeen.has(k)) return false;
                      dedupSeen.add(k);
                      return true;
                    });

                    return (
                      <details
                        open={showTechnicalAudit}
                        onToggle={(e) =>
                          setShowTechnicalAudit(e.currentTarget.open)
                        }
                        className="rounded-xl border border-emerald-400/20 bg-emerald-500/[0.04] px-4 py-2.5"
                      >
                        <summary className="flex items-center justify-between gap-2 cursor-pointer list-none select-none py-1">
                          <span className="kn-mono text-[10px] uppercase tracking-wider text-emerald-300 font-bold">
                            Technical Proof &amp; Audit
                          </span>
                          <span className="kn-mono text-[10px] text-cyan-300 hover:text-cyan-200 font-semibold">
                            {showTechnicalAudit ? 'Hide details' : 'Show all'}
                          </span>
                        </summary>

                        <div className="pt-2.5 mt-2 border-t border-white/[0.08] space-y-2.5">
                          <div>
                            <div className="kn-mono text-[10px] uppercase tracking-wider text-emerald-300 font-semibold mb-1">
                              Reality Check
                            </div>
                            <p className="text-xs text-slate-200 leading-relaxed">
                              {realityText}
                            </p>
                          </div>

                          {nlpResult.highlightedPhrases &&
                            nlpResult.highlightedPhrases.length > 0 && (
                              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                <span className="text-[10px] kn-mono text-slate-400">
                                  Matched Evidence:
                                </span>
                                {nlpResult.highlightedPhrases.map((phrase) => (
                                  <span
                                    key={phrase}
                                    className="rounded border border-amber-400/35 bg-amber-500/10 px-1.5 py-0.5 kn-mono text-[10px] text-amber-200"
                                  >
                                    {phrase}
                                  </span>
                                ))}
                              </div>
                            )}

                          {uniqueDetectedEvidence.length > 0 && (
                            <div className="pt-1.5 border-t border-white/[0.08] space-y-1">
                              <div className="text-[10px] kn-mono uppercase text-emerald-300 font-semibold">
                                Detected Input Evidence
                              </div>
                              <ul className="list-disc pl-4 space-y-0.5 text-[11px] text-slate-200">
                                {uniqueDetectedEvidence.map((evItem, idx) => (
                                  <li key={idx}>{evItem}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {nlpResult.evidenceItems &&
                            nlpResult.evidenceItems.length > 0 && (
                              <div className="pt-1.5 border-t border-white/[0.08] space-y-1.5">
                                <div className="text-[10px] kn-mono uppercase text-slate-400 font-semibold">
                                  Structured Indicator Audit (Intent &amp; Negation)
                                </div>
                                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                                  {nlpResult.evidenceItems.map((it) => (
                                    <div
                                      key={it.indicator}
                                      className="rounded-lg border border-white/[0.07] bg-[#060911]/80 px-2.5 py-1.5 text-[10px]"
                                    >
                                      <div className="flex items-center justify-between gap-1 kn-mono">
                                        <span className="text-slate-300 font-semibold truncate">
                                          {it.indicator}
                                        </span>
                                        <span
                                          className={
                                            it.status === 'DETECTED'
                                              ? 'text-rose-300 font-bold'
                                              : it.status === 'UNKNOWN'
                                                ? 'text-sky-300 font-bold'
                                                : 'text-emerald-300/80'
                                          }
                                        >
                                          {it.status}
                                        </span>
                                      </div>
                                      <div className="text-slate-400 truncate mt-0.5">
                                        {it.evidence}
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}

                          {uniqueGeneralIndicators.length > 0 && (
                            <div className="pt-1.5 border-t border-white/[0.08] space-y-1">
                              <div className="text-[10px] kn-mono uppercase text-slate-400 font-semibold">
                                General Risk Indicators
                              </div>
                              <ul className="list-disc pl-4 space-y-0.5 text-[11px] text-slate-300">
                                {uniqueGeneralIndicators.map((indItem, idx) => (
                                  <li key={idx}>{indItem}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      </details>
                    );
                  })()}

                  {/* Primary Escalation / Vault Actions */}
                  <div className="flex flex-wrap items-center gap-2.5 pt-1 border-t border-white/[0.08]">
                    <button
                      type="button"
                      onClick={() => onEscalateToCopilot(nlpResult)}
                      className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-amber-400 to-rose-400 hover:from-amber-300 hover:to-rose-300 px-3.5 py-2 text-xs font-bold text-[#060911] cursor-pointer"
                    >
                      <MessageSquareWarning className="h-3.5 w-3.5" />
                      <span>Send to Recovery / 1930 Draft</span>
                    </button>

                    <button
                      type="button"
                      disabled={savingVault}
                      onClick={() => void handleSaveVault(nlpResult)}
                      className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-slate-100 cursor-pointer"
                    >
                      <FileLock2 className="h-3.5 w-3.5 text-emerald-300" />
                      <span>{savingVault ? 'Sealing...' : 'Seal SHA-256'}</span>
                    </button>
                  </div>

                  {/* Collapsible Active Learning Retrain Drawer */}
                  <div className="rounded-xl border border-white/[0.08] bg-[#060911]/60 overflow-hidden">
                    <button
                      type="button"
                      onClick={() => setShowNlpRetrainDrawer((prev) => !prev)}
                      aria-expanded={showNlpRetrainDrawer}
                      className="w-full flex items-center justify-between gap-2 px-3.5 py-2.5 text-left text-xs font-semibold text-slate-200 hover:bg-white/[0.03] transition-colors cursor-pointer"
                    >
                      <span className="inline-flex items-center gap-2">
                        <SlidersHorizontal className="h-3.5 w-3.5 text-emerald-300" />
                        <span>Active Learning Retrain</span>
                        {urlMatterStats && (
                          <span className="kn-mono text-[10px] text-slate-400">
                            ({urlMatterStats.total_samples} samples)
                          </span>
                        )}
                      </span>
                      {showNlpRetrainDrawer ? (
                        <ChevronUp className="h-4 w-4 text-slate-400" />
                      ) : (
                        <ChevronDown className="h-4 w-4 text-slate-400" />
                      )}
                    </button>

                    {showNlpRetrainDrawer && (
                      <div className="px-3.5 pb-3.5 pt-2 border-t border-white/[0.07] space-y-2.5">
                        <p className="text-[11px] text-slate-400">
                          Persist this sample to `url_matter_dataset.json` and hot-reload the calibrated ML classifier.
                        </p>
                        <div className="flex flex-wrap gap-2">
                          <button
                            type="button"
                            disabled={urlMatterTrainBusy}
                            onClick={() => void handleTrainUrlMatter(1)}
                            className="kn-press-detent rounded-xl border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-rose-200 cursor-pointer"
                          >
                            Mark &amp; Train as Scam
                          </button>
                          <button
                            type="button"
                            disabled={urlMatterTrainBusy}
                            onClick={() => void handleTrainUrlMatter(0)}
                            className="kn-press-detent rounded-xl border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-emerald-200 cursor-pointer"
                          >
                            Mark &amp; Train as Safe
                          </button>
                        </div>
                        {urlMatterTrainNotice && (
                          <div className="text-[11px] kn-mono text-emerald-200">
                            {urlMatterTrainNotice}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <div className="py-20 text-center space-y-3">
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-emerald-400/25 bg-emerald-500/10 mx-auto text-emerald-300">
                    <ScanSearch className="h-6 w-6" />
                  </div>
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-slate-200">
                      Ready to inspect messages and links
                    </p>
                    <p className="text-xs text-slate-400 max-w-sm mx-auto">
                      Paste text/URLs on the left or pick a preset to view calibrated risk scoring, URL reputation, and intent evidence.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* On-Demand Model Training Proof Drawer / Modal */}
          {showTrainingProof && (
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4"
              role="dialog"
              aria-modal="true"
              aria-label="Model Training Proof"
            >
              <div className="kn-card kn-prism-frame w-full max-w-3xl max-h-[85vh] overflow-y-auto p-5 sm:p-6 space-y-5">
                <div className="flex items-start justify-between gap-3 border-b border-white/[0.08] pb-3">
                  <div>
                    <div className="text-[11px] kn-mono uppercase tracking-wider text-emerald-300 font-bold">
                      Model Training Proof
                    </div>
                    <h3 className="text-base font-bold text-white mt-0.5">
                      Word/Char TF-IDF + Calibrated Logistic Regression
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowTrainingProof(false)}
                    className="kn-press-detent rounded-lg border border-white/15 bg-white/[0.05] hover:bg-white/[0.1] p-1.5 text-slate-300 hover:text-white cursor-pointer"
                    aria-label="Close Model Training Proof"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                {urlMatterStats ? (
                  <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 kn-mono text-xs">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Accuracy</div>
                      <div className="font-bold text-emerald-300">
                        {(urlMatterStats.accuracy * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Precision</div>
                      <div className="font-bold text-cyan-300">
                        {(urlMatterStats.precision * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Recall</div>
                      <div className="font-bold text-sky-300">
                        {(urlMatterStats.recall * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">F1 Score</div>
                      <div className="font-bold text-amber-300">
                        {(urlMatterStats.f1 * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Total</div>
                      <div className="font-bold text-white">
                        {urlMatterStats.total_samples}
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">User-Trained</div>
                      <div className="font-bold text-indigo-300">
                        {urlMatterStats.user_trained_samples}
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-amber-300">
                    Start FastAPI backend to load live training metrics.
                  </p>
                )}

                {urlMatterStats?.top_learned_features && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 p-3 space-y-1.5">
                      <div className="text-[10px] kn-mono uppercase text-rose-300">
                        Top Learned Scam Signals
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {urlMatterStats.top_learned_features.scam_tokens.map(
                          (t) => (
                            <span
                              key={t.token}
                              className="rounded border border-rose-500/35 bg-rose-500/10 px-2 py-0.5 kn-mono text-[10px] text-rose-200"
                            >
                              {t.token} (+{t.weight})
                            </span>
                          )
                        )}
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 p-3 space-y-1.5">
                      <div className="text-[10px] kn-mono uppercase text-emerald-300">
                        Top Learned Safe Signals
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {urlMatterStats.top_learned_features.safe_tokens.map(
                          (t) => (
                            <span
                              key={t.token}
                              className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 kn-mono text-[10px] text-emerald-200"
                            >
                              {t.token} (-{t.weight})
                            </span>
                          )
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {urlMatterStats?.recent_trained_samples &&
                  urlMatterStats.recent_trained_samples.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-xs font-bold text-white">
                        Recent Trained Samples
                      </div>
                      <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
                        {urlMatterStats.recent_trained_samples.map((s, idx) => (
                          <div
                            key={`${s.trap_type}-${idx}`}
                            className="rounded-xl border border-white/[0.08] bg-[#060911]/80 px-3 py-2 space-y-1"
                          >
                            <div className="flex items-center justify-between gap-2 text-[10px] kn-mono">
                              <span
                                className={
                                  s.label === 1
                                    ? 'font-bold text-rose-300'
                                    : 'font-bold text-emerald-300'
                                }
                              >
                                {s.label === 1 ? 'SCAM' : 'SAFE'} • {s.trap_type}
                              </span>
                              <span className="text-slate-400">
                                {s.source === 'user_feedback'
                                  ? 'User-Trained'
                                  : 'Dataset Seed'}
                              </span>
                            </div>
                            <p className="text-[11px] text-slate-300 line-clamp-2">
                              {s.text}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB B: VOICE GUARD & MULTILINGUAL CALL ML */}
      {/* TAB B: VOICE GUARD (ISOLATED MODERN CALL AUTHENTICITY WORKSPACE) */}
      {activeTab === 'voice' && (
        <div className="space-y-5">
          {/* Header & Live Status Strip */}
          <div className="kn-card px-4 py-3.5 sm:px-5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-rose-500/20 via-violet-500/15 to-cyan-500/20 border border-rose-400/35 text-rose-300 shrink-0">
                <PhoneCall className="h-4.5 w-4.5" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="font-display text-base font-bold text-white tracking-tight">
                    Voice Guard
                  </h2>

                  {/* Live Status Pill */}
                  {voiceListening ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-400/40 bg-rose-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider text-rose-200">
                      <span className="h-1.5 w-1.5 rounded-full bg-rose-400 animate-pulse motion-reduce:animate-none" />
                      Listening ({voiceMicLang})
                    </span>
                  ) : voiceLoading || reanalyzingMatter ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider text-cyan-200">
                      <span className="h-1.5 w-1.5 rounded-full bg-cyan-300 animate-pulse motion-reduce:animate-none" />
                      Analyzing
                    </span>
                  ) : voiceResult ? (
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider ${
                        voiceResult.verdict === 'CRITICAL SCAM'
                          ? 'border-rose-400/40 bg-rose-500/15 text-rose-200'
                          : voiceResult.verdict === 'SUSPICIOUS'
                            ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                            : voiceResult.verdict === 'SAFE'
                              ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                              : 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          voiceResult.verdict === 'CRITICAL SCAM'
                            ? 'bg-rose-400'
                            : voiceResult.verdict === 'SUSPICIOUS'
                              ? 'bg-amber-400'
                              : voiceResult.verdict === 'SAFE'
                                ? 'bg-emerald-400'
                                : 'bg-sky-400'
                        }`}
                      />
                      Complete
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.04] px-2.5 py-0.5 kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                      <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
                      Idle
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Multilingual Call Authenticity, Digital Arrest &amp; Trap Forensics
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden sm:inline-flex items-center gap-1.5 rounded-xl border border-white/[0.09] bg-[#060911]/70 px-3 py-1.5 kn-mono text-[11px] text-slate-300">
                <Globe2 className="h-3.5 w-3.5 text-cyan-300" />
                <span>English • Telugu • Hindi • Teluglish</span>
              </span>

              <button
                type="button"
                onClick={() => setShowCallTrainingProof(true)}
                className="kn-press-detent inline-flex items-center gap-2 rounded-xl border border-cyan-400/35 bg-cyan-500/10 hover:bg-cyan-500/20 px-3 py-1.5 kn-mono text-[11px] font-semibold text-cyan-200 cursor-pointer"
              >
                <BrainCircuit className="h-3.5 w-3.5 text-cyan-300" />
                <span>Model Training Proof</span>
                {callMlStats && (
                  <span className="text-slate-300 hidden md:inline kn-tabular">
                    • {(callMlStats.accuracy * 100).toFixed(1)}% Acc •{' '}
                    {(callMlStats.f1 * 100).toFixed(1)}% F1 •{' '}
                    {callMlStats.total_samples}
                  </span>
                )}
              </button>
            </div>
          </div>

          {/* Clean Two-Column Desktop Layout */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* LEFT PANEL — Input & Live Call Controls */}
            <div
              ref={voiceInputSpotlight.ref}
              onMouseMove={voiceInputSpotlight.onMouseMove}
              className="lg:col-span-5 kn-card kn-spotlight-card p-5 space-y-4"
            >
              {/* Mode Switcher Tabs + Clear */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-xl border border-white/[0.1] bg-[#060911]/85 p-1 gap-1">
                  <button
                    type="button"
                    onClick={() => setVoiceInputTab('upload')}
                    className={`kn-press-detent inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                      voiceInputTab === 'upload'
                        ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/40'
                        : 'text-slate-400 hover:text-slate-200 border border-transparent'
                    }`}
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>Upload Audio / .mp4</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setVoiceInputTab('mic')}
                    className={`kn-press-detent inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                      voiceInputTab === 'mic'
                        ? 'bg-rose-500/20 text-rose-200 border border-rose-400/40'
                        : 'text-slate-400 hover:text-slate-200 border border-transparent'
                    }`}
                  >
                    <Radio className="h-3.5 w-3.5" />
                    <span>Live Call / Mic</span>
                  </button>
                </div>

                {(voiceFileObj || voiceTranscript || voiceResult || voiceListening) && (
                  <button
                    type="button"
                    onClick={clearVoiceInput}
                    className="kn-press-detent inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] hover:bg-white/[0.08] px-2.5 py-1.5 text-[11px] font-medium text-slate-300 hover:text-white cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" />
                    <span>Clear</span>
                  </button>
                )}
              </div>

              <input
                ref={voiceFileInputRef}
                type="file"
                accept="audio/*,video/*,.mp3,.wav,.m4a,.ogg,.webm,.mp4"
                onChange={handleVoiceFileChange}
                className="sr-only"
              />

              {/* Mode Panel A: Upload Audio / .mp4 */}
              {voiceInputTab === 'upload' ? (
                <div className="space-y-3">
                  <div
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={handleVoiceDrop}
                    onClick={() => voiceFileInputRef.current?.click()}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        voiceFileInputRef.current?.click();
                      }
                    }}
                    className="group relative flex flex-col items-center justify-center rounded-2xl border border-dashed border-cyan-400/30 bg-[#060911]/75 hover:border-cyan-300/60 hover:bg-cyan-500/[0.04] px-4 py-6 text-center cursor-pointer transition-colors"
                  >
                    <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300 mb-2.5 group-hover:scale-105 transition-transform">
                      <Upload className="h-5 w-5" />
                    </div>
                    <span className="text-xs font-semibold text-white">
                      Drop call recording here, or click to browse
                    </span>
                    <span className="mt-1 kn-mono text-[10px] text-slate-400">
                      Supports .mp4, .mp3, .wav, .m4a, .ogg, .webm
                    </span>
                  </div>

                  {voiceFileObj && (
                    <div className="rounded-xl border border-cyan-400/30 bg-cyan-500/[0.06] p-3.5 space-y-2.5">
                      <div className="flex items-center justify-between gap-2.5">
                        <div className="flex items-center gap-2 min-w-0">
                          <FileAudio className="h-4 w-4 text-cyan-300 shrink-0" />
                          <span className="truncate text-xs font-semibold text-white">
                            {voiceFileObj.name}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {voiceResult?.audioDurationSec && (
                            <span className="rounded-md border border-white/10 bg-[#060911]/80 px-1.5 py-0.5 kn-mono text-[10px] text-cyan-200 kn-tabular">
                              {voiceResult.audioDurationSec.toFixed(1)}s
                            </span>
                          )}
                          <span className="rounded-md border border-white/10 bg-[#060911]/80 px-1.5 py-0.5 kn-mono text-[10px] text-slate-300 kn-tabular">
                            {voiceFileObj.size >= 1024 * 1024
                              ? `${(voiceFileObj.size / (1024 * 1024)).toFixed(2)} MB`
                              : `${Math.max(1, Math.round(voiceFileObj.size / 1024))} KB`}
                          </span>
                        </div>
                      </div>

                      {voiceAudioPreviewUrl &&
                        (voiceFileObj.type.startsWith('video/') ||
                        voiceFileObj.name.toLowerCase().endsWith('.mp4') ? (
                          <video
                            controls
                            src={voiceAudioPreviewUrl}
                            className="w-full max-h-48 rounded-lg bg-[#060911] border border-white/10"
                          />
                        ) : (
                          <audio
                            controls
                            src={voiceAudioPreviewUrl}
                            className="w-full h-9"
                          />
                        ))}
                    </div>
                  )}
                </div>
              ) : (
                /* Mode Panel B: Live Call / Mic Capture */
                <div className="rounded-2xl border border-rose-400/25 bg-[#060911]/80 p-4 space-y-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-xs font-semibold text-white">
                        Live Call / Mic Capture
                      </div>
                      <p className="text-[11px] text-slate-400">
                        Speak or hold phone near mic to stream transcript into Call Matter.
                      </p>
                    </div>
                    <div className="inline-flex rounded-lg border border-white/10 bg-slate-950/90 p-0.5">
                      {(
                        [
                          { id: 'en-IN', label: 'EN' },
                          { id: 'te-IN', label: 'TE' },
                          { id: 'hi-IN', label: 'HI' },
                        ] as const
                      ).map((langOpt) => (
                        <button
                          key={langOpt.id}
                          type="button"
                          disabled={voiceListening}
                          onClick={() => setVoiceMicLang(langOpt.id)}
                          className={`rounded-md px-2 py-1 kn-mono text-[10px] font-bold transition cursor-pointer disabled:opacity-50 ${
                            voiceMicLang === langOpt.id
                              ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/40'
                              : 'text-slate-400 hover:text-slate-200 border border-transparent'
                          }`}
                        >
                          {langOpt.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Subtle GPU-Only Audio Level Indicator */}
                  <div className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-white/[0.02] px-3.5 py-2.5">
                    <div className="flex items-center gap-1.5 h-6" aria-hidden="true">
                      {[10, 18, 14, 22, 16, 24, 15, 20, 12, 17, 13, 19].map(
                        (barH, idx) => (
                          <span
                            key={idx}
                            style={{
                              height: `${barH}px`,
                              animationDelay: `${(idx % 4) * 140}ms`,
                            }}
                            className={`w-1 rounded-full transition-colors ${
                              voiceListening
                                ? 'bg-gradient-to-t from-rose-400 to-cyan-300 animate-pulse motion-reduce:animate-none'
                                : 'bg-slate-700 opacity-50'
                            }`}
                          />
                        )
                      )}
                    </div>

                    {voiceListening ? (
                      <button
                        type="button"
                        onClick={stopVoiceMic}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-rose-500 hover:bg-rose-400 px-3.5 py-2 text-xs font-bold text-white cursor-pointer"
                      >
                        <Square className="h-3.5 w-3.5 fill-current" />
                        <span>Stop Listening</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={startVoiceMic}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-rose-500 to-violet-500 hover:from-rose-400 hover:to-violet-400 px-3.5 py-2 text-xs font-bold text-white cursor-pointer"
                      >
                        <Mic className="h-3.5 w-3.5" />
                        <span>Start Listening</span>
                      </button>
                    )}
                  </div>

                  {voiceMicError && (
                    <div className="flex items-start gap-2 rounded-xl border border-amber-400/35 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200 leading-relaxed">
                      <MicOff className="h-3.5 w-3.5 text-amber-300 shrink-0 mt-0.5" />
                      <span>{voiceMicError}</span>
                    </div>
                  )}
                </div>
              )}

              {/* Call Matter Textarea */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-xs font-semibold text-slate-200">
                    Call Matter / Spoken Transcript
                  </label>
                  <span className="kn-mono text-[10px] text-slate-400 kn-tabular">
                    {voiceTranscript.trim()
                      ? `${voiceTranscript.trim().split(/\s+/).length} words`
                      : 'Optional if file uploaded'}
                  </span>
                </div>
                <textarea
                  rows={5}
                  value={voiceTranscript}
                  onChange={(e) => setVoiceTranscript(e.target.value)}
                  placeholder="Paste or speak live call lines in English, Telugu, Hindi, or Teluglish (e.g., CBI arrest threat, KYC link, or internship group invite)..."
                  className="w-full rounded-xl border border-white/[0.12] bg-[#060911]/90 px-3.5 py-2.5 text-sm text-slate-100 leading-relaxed placeholder:text-slate-500 focus:border-cyan-400/70 focus:outline-none"
                />
              </div>

              {/* Crisp Primary CTA */}
              <button
                type="button"
                onClick={() => {
                  stopVoiceMic();
                  void handleRunVoice(
                    voiceFileName || 'Live_Call_Transcript.txt',
                    voiceTranscript,
                    voiceFileObj
                  );
                }}
                disabled={voiceLoading || (!voiceTranscript.trim() && !voiceFileObj)}
                className="kn-press-detent w-full flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-sky-400 hover:from-cyan-300 hover:to-sky-300 disabled:opacity-45 px-4 py-3 text-xs font-bold text-[#060911] cursor-pointer"
              >
                <AudioLines className="h-4 w-4" />
                <span>
                  {voiceLoading
                    ? 'Transcribing Audio & Scoring Authenticity...'
                    : 'Analyze Call'}
                </span>
              </button>
            </div>

            {/* RIGHT PANEL — Verdict & Risk Dashboard */}
            <div
              ref={voiceOutputSpotlight.ref}
              onMouseMove={voiceOutputSpotlight.onMouseMove}
              className="lg:col-span-7 kn-card kn-spotlight-card p-5 space-y-4"
            >
              {voiceLoading ? (
                <div className="py-16 text-center space-y-3">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/35 bg-cyan-500/10">
                    <AudioLines className="h-6 w-6 text-cyan-300 animate-pulse motion-reduce:animate-none" />
                  </div>
                  <p className="text-sm font-semibold text-white">
                    Transcribing call audio &amp; running authenticity ML...
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
                    Extracting mono 16kHz audio, recognizing multilingual speech, and computing Fake vs. Real Call probability.
                  </p>
                </div>
              ) : voiceResult ? (
                <>
                  {/* Clear backend error banner if API request failed */}
                  {voiceResult.backendError && (
                    <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-3.5 py-2.5 text-xs text-rose-200 leading-relaxed">
                      <strong className="text-rose-300">API Error: </strong>
                      {voiceResult.backendError}
                    </div>
                  )}

                  {/* 1. Hero Risk Score Card */}
                  {(() => {
                    const isUnverified =
                      voiceResult.mlVerdict === 'UNABLE_TO_VERIFY' ||
                      voiceResult.verdict === 'UNVERIFIED';
                    const isNeedsContext =
                      voiceResult.mlVerdict === 'NEEDS_CONTEXT' ||
                      voiceResult.verdict === 'NEEDS_CONTEXT';
                    const isFakeCall =
                      voiceResult.mlVerdict === 'FAKE_CALL' ||
                      voiceResult.mlVerdict === 'FAKE_SCAM';
                    const isSuspicious = voiceResult.mlVerdict === 'SUSPICIOUS';
                    const verdictHeadline = isUnverified
                      ? 'UNABLE TO VERIFY'
                      : isNeedsContext
                        ? 'NEEDS CONTEXT'
                        : isFakeCall
                          ? 'FAKE CALL'
                          : isSuspicious
                            ? 'SUSPICIOUS CALL'
                            : 'REAL CALL';
                    const heroTone =
                      voiceResult.verdict === 'CRITICAL SCAM' || isFakeCall
                        ? 'border-rose-500/35 bg-gradient-to-br from-rose-500/[0.08] via-[#0b1222] to-[#060911]'
                        : voiceResult.verdict === 'SUSPICIOUS' || isSuspicious
                          ? 'border-amber-500/35 bg-gradient-to-br from-amber-500/[0.08] via-[#0b1222] to-[#060911]'
                          : voiceResult.verdict === 'SAFE'
                            ? 'border-emerald-500/35 bg-gradient-to-br from-emerald-500/[0.08] via-[#0b1222] to-[#060911]'
                            : 'border-sky-500/35 bg-gradient-to-br from-sky-500/[0.08] via-[#0b1222] to-[#060911]';
                    const voiceDisplay = buildVoiceConfidenceDisplay(
                      voiceResult.mlFakeProbability,
                      voiceResult.modelConfidence,
                      voiceResult.calibrationNote,
                    );
                    const fakeProbPct = voiceDisplay.fakeProbPct;
                    const rawModelScorePct = voiceDisplay.rawModelScorePct;

                    return (
                      <div className={`rounded-2xl border p-4 space-y-3.5 ${heroTone}`}>
                        <div className="flex flex-wrap items-center justify-between gap-4">
                          <div className="flex items-center gap-3.5 min-w-0">
                            <RadialGauge
                              value={voiceResult.riskScore}
                              label="Risk"
                              sublabel="/100"
                              mode="risk"
                              size={88}
                            />
                            <div className="space-y-1 min-w-0">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="kn-mono text-[10px] uppercase tracking-wider text-slate-400">
                                  Call Verdict
                                </span>
                                <SeverityBadge verdict={voiceResult.verdict} size="sm" />
                              </div>
                              <h3 className="font-display text-xl font-extrabold text-white tracking-tight">
                                {verdictHeadline}
                              </h3>
                              <div className="flex flex-wrap items-center gap-1.5">
                                {voiceResult.callCategory && (
                                  <span className="rounded-md border border-white/15 bg-white/[0.05] px-2 py-0.5 text-[11px] font-semibold text-slate-100">
                                    {voiceResult.callCategory}
                                  </span>
                                )}
                                {voiceResult.detectedTrapType && (
                                  <span className="kn-mono text-[10px] text-slate-400">
                                    {voiceResult.detectedTrapType}
                                  </span>
                                )}
                              </div>
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center gap-2.5 sm:text-right">
                            <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                              <div className="kn-mono text-[9px] uppercase text-slate-400">
                                Risk Score
                              </div>
                              <div className="kn-mono text-base font-extrabold text-white kn-tabular">
                                {voiceResult.riskScore}/100
                              </div>
                            </div>
                            {fakeProbPct !== null && (
                              <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                                <div className="kn-mono text-[9px] uppercase text-slate-400">
                                  {voiceDisplay.fakeProbLabel}
                                </div>
                                <div className="kn-mono text-base font-extrabold text-cyan-200 kn-tabular">
                                  {fakeProbPct.toFixed(1)}%
                                </div>
                              </div>
                            )}
                            {rawModelScorePct !== null && (
                              <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                                <div className="kn-mono text-[9px] uppercase text-slate-400">
                                  {voiceDisplay.rawModelLabel}
                                </div>
                                <div className="kn-mono text-base font-extrabold text-slate-100 kn-tabular">
                                  {rawModelScorePct.toFixed(1)}%
                                </div>
                                <div className="kn-mono text-[9px] text-slate-400">
                                  {voiceDisplay.rawModelSubtext}
                                </div>
                              </div>
                            )}
                          </div>
                        </div>

                        {/* ML Fake Probability Bar */}
                        {fakeProbPct !== null && (
                          <div className="space-y-1">
                            <div className="flex items-center justify-between kn-mono text-[10px] text-slate-400">
                              <span>Call Authenticity Meter (Real → Fake Scam)</span>
                              <span className="kn-tabular text-slate-200">
                                {fakeProbPct.toFixed(1)}% Fake Probability • {voiceResult.speakingRateWpm} WPM
                                {voiceResult.claimedAgency &&
                                  voiceResult.claimedAgency !== 'None' &&
                                  voiceResult.claimedAgency !== 'Unverified Caller' &&
                                  ` • Claimed: ${voiceResult.claimedAgency}`}
                              </span>
                            </div>
                            <div className="h-2 w-full rounded-full bg-slate-900/90 border border-white/[0.06] overflow-hidden">
                              <div
                                className={`h-full rounded-full transition-all duration-500 ${
                                  fakeProbPct >= 70
                                    ? 'bg-gradient-to-r from-amber-400 to-rose-500'
                                    : fakeProbPct >= 35
                                      ? 'bg-gradient-to-r from-cyan-400 to-amber-400'
                                      : 'bg-gradient-to-r from-emerald-400 to-cyan-400'
                                }`}
                                style={{
                                  width: `${Math.max(4, Math.min(100, fakeProbPct))}%`,
                                }}
                              />
                            </div>
                          </div>
                        )}

                        {voiceDisplay.calibrationNote && (
                          <div
                            className={`flex items-start gap-2 rounded-xl border px-3 py-2 text-xs leading-relaxed ${
                              voiceDisplay.isOutOfDistributionNote
                                ? 'border-amber-500/35 bg-amber-500/[0.08] text-amber-100'
                                : 'border-cyan-500/25 bg-cyan-500/[0.06] text-slate-200'
                            }`}
                          >
                            <Info
                              className={`w-4 h-4 shrink-0 mt-0.5 ${
                                voiceDisplay.isOutOfDistributionNote
                                  ? 'text-amber-300'
                                  : 'text-cyan-300'
                              }`}
                            />
                            <span>{voiceDisplay.calibrationNote}</span>
                          </div>
                        )}

                        {/* 3-Stage Call Progression Timeline */}
                        {voiceResult.callProgression &&
                          voiceResult.callProgression.length > 0 && (
                            <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-3 space-y-2.5">
                              <div className="flex items-center justify-between gap-2">
                                <span className="kn-mono text-[10px] uppercase tracking-wider text-cyan-300 font-bold">
                                  3-Stage Call Progression Timeline
                                </span>
                                <span className="kn-mono text-[10px] text-slate-400">
                                  Opening → Discussion → Escalation
                                </span>
                              </div>
                              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                                {voiceResult.callProgression.map((step, idx) => {
                                  const isSafe = step.status === 'safe';
                                  const isDanger = step.status === 'danger';
                                  const isUnknown = step.status === 'unknown';
                                  const borderStyle = isSafe
                                    ? 'border-emerald-500/35 bg-emerald-500/[0.06]'
                                    : isDanger
                                      ? 'border-rose-500/40 bg-rose-500/[0.08]'
                                      : isUnknown
                                        ? 'border-sky-500/35 bg-sky-500/[0.06]'
                                        : 'border-amber-500/40 bg-amber-500/[0.08]';
                                  const pillStyle = isSafe
                                    ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/35'
                                    : isDanger
                                      ? 'bg-rose-500/20 text-rose-300 border-rose-500/35'
                                      : isUnknown
                                        ? 'bg-sky-500/20 text-sky-300 border-sky-500/35'
                                        : 'bg-amber-500/20 text-amber-300 border-amber-500/35';
                                  const dotStyle = isSafe
                                    ? 'bg-emerald-400'
                                    : isDanger
                                      ? 'bg-rose-400'
                                      : isUnknown
                                        ? 'bg-sky-400'
                                        : 'bg-amber-400';

                                  return (
                                    <div
                                      key={`${step.stage}-${idx}`}
                                      className={`rounded-xl border p-2.5 space-y-1.5 ${borderStyle}`}
                                    >
                                      <div className="flex items-center justify-between gap-1.5">
                                        <div className="flex items-center gap-1.5 min-w-0">
                                          <span
                                            className={`h-2 w-2 rounded-full shrink-0 ${dotStyle}`}
                                          />
                                          <span className="text-[11px] font-bold text-white truncate">
                                            {idx + 1}. {step.stage}
                                          </span>
                                        </div>
                                        <span
                                          className={`rounded border px-1.5 py-0.5 kn-mono text-[9px] font-bold uppercase shrink-0 ${pillStyle}`}
                                        >
                                          {step.status}
                                        </span>
                                      </div>
                                      <p className="text-[11px] text-slate-300 leading-relaxed">
                                        {step.detail}
                                      </p>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          )}
                      </div>
                    );
                  })()}

                  {/* 2. Live / Final Transcript & Editable Call Matter */}
                  <div className="rounded-2xl border border-white/[0.09] bg-[#060911]/85 p-3.5 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="kn-mono text-[11px] uppercase tracking-wider text-cyan-300 font-bold">
                        Call Matter &amp; Transcript
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        {voiceResult.transcriptionEngine &&
                          voiceResult.transcriptionEngine !== 'none' && (
                            <span className="rounded-md bg-slate-900 border border-white/10 px-2 py-0.5 kn-mono text-[10px] text-slate-300">
                              {voiceResult.transcriptionEngine}
                            </span>
                          )}
                        {voiceResult.detectedLanguage && (
                          <span className="rounded-md bg-slate-900 border border-white/10 px-2 py-0.5 kn-mono text-[10px] text-cyan-200 uppercase">
                            {voiceResult.detectedLanguage}
                          </span>
                        )}
                        <button
                          type="button"
                          disabled={
                            reanalyzingMatter || !editableCallMatter.trim()
                          }
                          onClick={() => void handleReanalyzeCallMatter()}
                          className="kn-press-detent rounded-lg border border-cyan-400/40 bg-cyan-500/15 hover:bg-cyan-500/25 disabled:opacity-45 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 cursor-pointer"
                        >
                          {reanalyzingMatter
                            ? 'Re-Analyzing...'
                            : 'Re-Analyze Matter'}
                        </button>
                      </div>
                    </div>

                    {voiceResult.segments && voiceResult.segments.length > 0 && (
                      <div className="space-y-1.5 max-h-36 overflow-y-auto pr-1">
                        {voiceResult.segments.slice(0, 4).map((seg, idx) => (
                          <div
                            key={idx}
                            className={`rounded-xl border px-3 py-2 text-xs leading-relaxed ${
                              seg.flagged || seg.speaker === 'System Flag'
                                ? 'border-rose-500/35 bg-rose-500/[0.07] text-rose-100'
                                : 'border-white/[0.08] bg-white/[0.03] text-slate-200'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 mb-0.5 kn-mono text-[10px]">
                              <span
                                className={
                                  seg.flagged || seg.speaker === 'System Flag'
                                    ? 'font-bold text-rose-300'
                                    : 'font-semibold text-cyan-300'
                                }
                              >
                                {seg.speaker}
                              </span>
                              <span className="text-slate-400">{seg.timestamp}</span>
                            </div>
                            <p>{seg.text}</p>
                          </div>
                        ))}
                      </div>
                    )}

                    <textarea
                      rows={4}
                      value={editableCallMatter}
                      onChange={(e) => setEditableCallMatter(e.target.value)}
                      placeholder={
                        voiceResult.callMatter ||
                        'No speech matter detected in media — paste or edit call matter here to analyze...'
                      }
                      className="w-full rounded-xl border border-white/[0.1] bg-slate-950/80 px-3 py-2 text-xs sm:text-[13px] text-slate-100 leading-relaxed placeholder:text-slate-500 focus:border-cyan-400/70 focus:outline-none"
                    />
                    {voiceResult.transcriptionNote &&
                      (!voiceResult.speechDetected ||
                        voiceResult.asrStatus === 'gemini-api-key-missing' ||
                        voiceResult.asrStatus === 'gemini-api-error') && (
                        <p className="text-[11px] text-amber-300/90 leading-relaxed">
                          {voiceResult.transcriptionNote}
                        </p>
                      )}
                  </div>

                  {/* 3. Triggered Red Flags / Evidence & Authentic Signals */}
                  {(voiceResult.redFlagKeywords.length > 0 ||
                    (voiceResult.authenticSignals &&
                      voiceResult.authenticSignals.length > 0) ||
                    (voiceResult.whyFake && voiceResult.whyFake.length > 0) ||
                    voiceResult.realityCheck) && (
                    <div className="rounded-2xl border border-white/[0.09] bg-[#060911]/80 p-3.5 space-y-3">
                      {voiceResult.redFlagKeywords.length > 0 && (
                        <div className="space-y-1.5">
                          <div className="kn-mono text-[10px] uppercase tracking-wider text-rose-300 font-bold">
                            Triggered Red-Flag Phrases
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {voiceResult.redFlagKeywords.map((kw, idx) => (
                              <span
                                key={`${kw}-${idx}`}
                                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-0.5 kn-mono text-[11px] text-rose-200"
                              >
                                <AlertTriangle className="h-3 w-3 text-rose-400" />
                                <span>{kw}</span>
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      {voiceResult.mlVerdict === 'REAL_CALL' &&
                      voiceResult.authenticSignals &&
                      voiceResult.authenticSignals.length > 0 ? (
                        <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.06] p-3 space-y-1.5">
                          <div className="kn-mono text-[10px] uppercase tracking-wider text-emerald-300 font-bold">
                            Authentic Signals Detected
                          </div>
                          <ul className="space-y-1 text-xs text-emerald-100 leading-relaxed">
                            {voiceResult.authenticSignals.map((sig, idx) => (
                              <li key={idx} className="flex items-start gap-2">
                                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                <span>{sig}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : (
                        voiceResult.whyFake &&
                        voiceResult.whyFake.length > 0 && (
                          <div className="rounded-xl border border-cyan-500/25 bg-cyan-500/[0.05] p-3 space-y-1.5">
                            <div className="kn-mono text-[10px] uppercase tracking-wider text-cyan-300 font-bold">
                              {voiceResult.mlVerdict === 'REAL_CALL'
                                ? 'Authenticity Reason Breakdown'
                                : 'Why Fake / Risk Reasons'}
                            </div>
                            <ul className="space-y-1 text-xs text-slate-200 leading-relaxed">
                              {voiceResult.whyFake.map((reason, idx) => (
                                <li key={idx} className="flex items-start gap-2">
                                  <ShieldAlert className="h-3.5 w-3.5 text-cyan-400 shrink-0 mt-0.5" />
                                  <span>{reason}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )
                      )}

                      {voiceResult.realityCheck && (
                        <p className="text-xs text-slate-300 leading-relaxed border-t border-white/[0.07] pt-2.5">
                          <strong className="text-white">Reality Check: </strong>
                          {voiceResult.realityCheck}
                        </p>
                      )}
                    </div>
                  )}

                  {/* 4. On-Demand Trap-Check Questions */}
                  {((voiceResult.trapCheckQuestions &&
                    voiceResult.trapCheckQuestions.length > 0) ||
                    (voiceResult.questionsToAsk &&
                      voiceResult.questionsToAsk.length > 0)) && (
                    <div className="space-y-2.5">
                      <button
                        type="button"
                        onClick={() => setShowCallQuestions((v) => !v)}
                        className="kn-press-detent inline-flex items-center gap-2 rounded-xl border border-sky-400/35 bg-sky-500/10 hover:bg-sky-500/20 px-3.5 py-2 text-xs font-semibold text-sky-200 cursor-pointer"
                      >
                        <HelpCircle className="h-3.5 w-3.5 text-sky-300" />
                        <span>
                          {showCallQuestions
                            ? 'Hide Trap-Check Questions'
                            : `Trap-Check Questions to Ask Caller (${
                                voiceResult.trapCheckQuestions?.length ||
                                voiceResult.questionsToAsk?.length ||
                                0
                              })`}
                        </span>
                        {showCallQuestions ? (
                          <ChevronUp className="h-3.5 w-3.5 text-sky-300" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5 text-sky-300" />
                        )}
                      </button>

                      {showCallQuestions && (
                        <div className="rounded-2xl border border-sky-400/25 bg-[#060911]/90 p-3.5 space-y-3">
                          <div className="kn-mono text-[10px] uppercase tracking-wider text-sky-300 font-bold">
                            Questions to Read Aloud on the Call (Safe vs. Scammer Reply)
                          </div>
                          {voiceResult.trapCheckQuestions &&
                          voiceResult.trapCheckQuestions.length > 0 ? (
                            <div className="space-y-2.5">
                              {voiceResult.trapCheckQuestions.map((item, idx) => (
                                <div
                                  key={idx}
                                  className="rounded-xl border border-white/[0.08] bg-slate-900/75 p-3 space-y-2"
                                >
                                  <div className="flex items-start gap-2 text-xs font-semibold text-white leading-relaxed">
                                    <span className="kn-mono text-[11px] font-bold text-sky-400 shrink-0">
                                      Q{idx + 1}.
                                    </span>
                                    <span>{item.question}</span>
                                  </div>
                                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                                    <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/[0.06] px-2.5 py-2 space-y-0.5">
                                      <div className="kn-mono text-[10px] uppercase font-bold text-emerald-300">
                                        Genuine Caller Will Say
                                      </div>
                                      <p className="text-[11px] text-emerald-100/90 leading-relaxed">
                                        {item.safeReply}
                                      </p>
                                    </div>
                                    <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-2 space-y-0.5">
                                      <div className="kn-mono text-[10px] uppercase font-bold text-rose-300">
                                        Scammer Red-Flag Reply
                                      </div>
                                      <p className="text-[11px] text-rose-100/90 leading-relaxed">
                                        {item.scammerReply}
                                      </p>
                                    </div>
                                  </div>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <ul className="space-y-1.5">
                              {(voiceResult.questionsToAsk || []).map((q, idx) => (
                                <li
                                  key={idx}
                                  className="flex items-start gap-2 text-xs text-slate-200 leading-relaxed"
                                >
                                  <span className="kn-mono text-[11px] font-bold text-sky-400 shrink-0">
                                    Q{idx + 1}.
                                  </span>
                                  <span>{q}</span>
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* 5. End-of-Call Guidance & 1930 / Chakshu Next Steps */}
                  {(() => {
                    const cleanActions = (voiceResult.endOfCallActions || [])
                      .map((act) => act.trim())
                      .filter((act) => act.length > 0);
                    const isHighRiskCall =
                      voiceResult.verdict === 'CRITICAL SCAM' ||
                      voiceResult.verdict === 'SUSPICIOUS' ||
                      voiceResult.mlVerdict === 'FAKE_CALL' ||
                      voiceResult.mlVerdict === 'FAKE_SCAM';
                    return cleanActions.length > 0 || isHighRiskCall ? (
                      <div className="rounded-2xl border border-emerald-500/25 bg-emerald-500/[0.05] p-3.5 space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="kn-mono text-[10px] uppercase tracking-wider text-emerald-300 font-bold">
                            End-of-Call Guidance &amp; Next Steps
                          </span>
                          {isHighRiskCall && (
                            <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold text-rose-200">
                              <AlertTriangle className="h-3 w-3 text-rose-300" />
                              Report to 1930 / Chakshu
                            </span>
                          )}
                        </div>
                        {cleanActions.length > 0 && (
                          <ul className="space-y-1.5 text-xs text-emerald-100 leading-relaxed">
                            {cleanActions.map((act, idx) => (
                              <li key={idx} className="flex items-start gap-2">
                                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                <span>{act}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                        {isHighRiskCall && (
                          <div className="rounded-xl border border-rose-400/30 bg-rose-500/[0.08] px-3 py-2 text-[11px] text-rose-100 leading-relaxed">
                            <strong className="text-rose-200">
                              Immediate India Helpline:{' '}
                            </strong>
                            Disconnect immediately if pressured to stay on video or pay. Report financial attempts on{' '}
                            <span className="kn-mono font-bold text-white">1930</span> /{' '}
                            <span className="kn-mono text-cyan-200">cybercrime.gov.in</span>{' '}
                            and report scam caller numbers on Sanchar Saathi{' '}
                            <span className="kn-mono text-cyan-200">Chakshu</span>.
                          </div>
                        )}
                      </div>
                    ) : null;
                  })()}

                  {/* 6. Unified Footer Action Bar + Collapsible Active Learning Retrain */}
                  <div className="pt-2 border-t border-white/[0.08] space-y-3">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        onClick={() => onEscalateToCopilot(voiceResult)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-amber-400 to-rose-400 hover:from-amber-300 hover:to-rose-300 px-3.5 py-2 text-xs font-bold text-[#060911] cursor-pointer"
                      >
                        <MessageSquareWarning className="h-3.5 w-3.5" />
                        <span>Send to Recovery / 1930 Draft</span>
                      </button>

                      <button
                        type="button"
                        disabled={savingVault}
                        onClick={() => void handleSaveVault(voiceResult)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-slate-100 cursor-pointer"
                      >
                        <FileLock2 className="h-3.5 w-3.5 text-emerald-300" />
                        <span>{savingVault ? 'Sealing...' : 'Seal SHA-256'}</span>
                      </button>
                    </div>

                    {savedNotice && (
                      <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                        {savedNotice}
                      </div>
                    )}

                    {/* Active Learning Retrain Drawer */}
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/65 overflow-hidden">
                      <button
                        type="button"
                        onClick={() => setShowVoiceRetrainDrawer((prev) => !prev)}
                        aria-expanded={showVoiceRetrainDrawer}
                        className="w-full flex items-center justify-between gap-2 px-3.5 py-2.5 text-left text-xs font-semibold text-slate-200 hover:bg-white/[0.03] transition-colors cursor-pointer"
                      >
                        <span className="flex items-center gap-2">
                          <BrainCircuit className="h-3.5 w-3.5 text-cyan-300" />
                          <span>Active Learning Retrain</span>
                          {callMlStats && (
                            <span className="kn-mono text-[10px] text-slate-400 kn-tabular">
                              ({callMlStats.total_samples} trained calls)
                            </span>
                          )}
                        </span>
                        {showVoiceRetrainDrawer ? (
                          <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
                        )}
                      </button>

                      {showVoiceRetrainDrawer && (
                        <div className="border-t border-white/[0.08] px-3.5 py-3 space-y-2.5">
                          <div className="flex flex-wrap gap-2">
                            <button
                              type="button"
                              disabled={mlTrainingBusy}
                              onClick={() => void handleTrainCallModel(1)}
                              className="kn-press-detent rounded-xl border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-rose-200 cursor-pointer"
                            >
                              Mark &amp; Train as Fake Call
                            </button>
                            <button
                              type="button"
                              disabled={mlTrainingBusy}
                              onClick={() => void handleTrainCallModel(0)}
                              className="kn-press-detent rounded-xl border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-emerald-200 cursor-pointer"
                            >
                              Mark &amp; Train as Real Call
                            </button>
                          </div>
                          {mlTrainNotice && (
                            <div className="kn-mono text-[11px] text-cyan-200">
                              {mlTrainNotice}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                /* Helpful Compact Empty State */
                <div className="py-14 px-4 text-center space-y-4">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/25 bg-cyan-500/10 text-cyan-300">
                    <PhoneCall className="h-6 w-6" />
                  </div>
                  <div className="space-y-1.5 max-w-md mx-auto">
                    <h3 className="font-display text-sm font-bold text-white">
                      Ready to Verify Incoming or Recorded Calls
                    </h3>
                    <p className="text-xs text-slate-400 leading-relaxed">
                      Upload an <span className="kn-mono text-slate-200">.mp4</span> or audio recording, switch to <span className="text-slate-200 font-medium">Live Call / Mic</span>, or paste spoken call lines to inspect scam intent.
                    </p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 max-w-lg mx-auto text-left pt-1">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-cyan-300">
                        1. Speech &amp; Matter
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Auto-transcribes English, Telugu, Hindi &amp; mixed calls.
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-rose-300">
                        2. Fake Call ML
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Scores Digital Arrest, KYC &amp; group-invite traps.
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-emerald-300">
                        3. Trap Questions
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Gives questions to ask aloud &amp; 1930 exit steps.
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* On-Demand Call Model Training Proof Modal */}
          {showCallTrainingProof && (
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4"
              role="dialog"
              aria-modal="true"
              aria-label="Voice Call Model Training Proof"
            >
              <div className="kn-card w-full max-w-3xl max-h-[85vh] overflow-y-auto border-cyan-500/35 p-5 sm:p-6 space-y-5 shadow-2xl">
                <div className="flex items-start justify-between gap-3 border-b border-white/[0.08] pb-3">
                  <div>
                    <div className="text-[11px] kn-mono uppercase tracking-wider text-cyan-400 font-bold">
                      Model Training Proof • Voice Guard
                    </div>
                    <h3 className="font-display text-base font-bold text-white mt-0.5">
                      Word/Char TF-IDF + Calibrated Logistic Regression
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowCallTrainingProof(false)}
                    className="kn-press-detent rounded-lg border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] p-1.5 text-slate-300 hover:text-white cursor-pointer"
                    aria-label="Close Call Model Training Proof"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                {callMlStats ? (
                  <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 kn-mono kn-tabular text-xs">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Accuracy</div>
                      <div className="font-bold text-emerald-300">
                        {(callMlStats.accuracy * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Precision</div>
                      <div className="font-bold text-cyan-300">
                        {(callMlStats.precision * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Recall</div>
                      <div className="font-bold text-sky-300">
                        {(callMlStats.recall * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">F1 Score</div>
                      <div className="font-bold text-amber-300">
                        {(callMlStats.f1 * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">Total</div>
                      <div className="font-bold text-white">
                        {callMlStats.total_samples}
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 p-2.5">
                      <div className="text-[10px] text-slate-400">User-Trained</div>
                      <div className="font-bold text-indigo-300">
                        {callMlStats.user_trained_samples}
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-amber-300">
                    Start FastAPI backend to load live call training metrics.
                  </p>
                )}

                {callMlStats?.top_learned_features && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 p-3 space-y-1.5">
                      <div className="text-[10px] kn-mono uppercase text-rose-300">
                        Top Learned Fake Call Signals
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {callMlStats.top_learned_features.fake_tokens.map((t) => (
                          <span
                            key={t.token}
                            className="rounded border border-rose-500/35 bg-rose-500/10 px-2 py-0.5 kn-mono text-[10px] text-rose-200"
                          >
                            {t.token} (+{t.weight})
                          </span>
                        ))}
                      </div>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 p-3 space-y-1.5">
                      <div className="text-[10px] kn-mono uppercase text-emerald-300">
                        Top Learned Real Call Signals
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {callMlStats.top_learned_features.real_tokens.map((t) => (
                          <span
                            key={t.token}
                            className="rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 kn-mono text-[10px] text-emerald-200"
                          >
                            {t.token} (-{t.weight})
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {callMlStats?.recent_trained_samples &&
                  callMlStats.recent_trained_samples.length > 0 && (
                    <div className="space-y-2">
                      <div className="text-xs font-bold text-white">
                        Recent Trained Call Samples
                      </div>
                      <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
                        {callMlStats.recent_trained_samples.map((s, idx) => (
                          <div
                            key={`${s.trap_type}-${idx}`}
                            className="rounded-xl border border-white/[0.08] bg-[#060911]/80 px-3 py-2 space-y-1"
                          >
                            <div className="flex items-center justify-between gap-2 text-[10px] kn-mono">
                              <span
                                className={
                                  s.label === 1
                                    ? 'font-bold text-rose-300'
                                    : 'font-bold text-emerald-300'
                                }
                              >
                                {s.label === 1 ? 'FAKE CALL' : 'REAL CALL'} •{' '}
                                {s.trap_type}
                              </span>
                              <span className="text-slate-400">
                                {s.source === 'user_feedback'
                                  ? 'User-Trained'
                                  : 'Dataset Seed'}
                              </span>
                            </div>
                            <p className="text-[11px] text-slate-300 line-clamp-2">
                              {s.text}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB C: VISUAL & QR SHIELD (ISOLATED MODERN FORENSICS & QR WORKSPACE) */}
      {activeTab === 'vision' && (
        <div className="space-y-5">
          {/* Clean Module Header & Capability Strip */}
          <div className="kn-card px-4 py-3.5 sm:px-5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-amber-500/20 via-cyan-500/15 to-violet-500/20 border border-amber-400/35 text-amber-300 shrink-0">
                <QrCode className="h-4.5 w-4.5" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="font-display text-base font-bold text-white tracking-tight">
                    Visual &amp; QR Shield
                  </h2>

                  {visionLoading ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider text-cyan-200">
                      <span className="h-1.5 w-1.5 rounded-full bg-cyan-300 animate-pulse motion-reduce:animate-none" />
                      Scanning
                    </span>
                  ) : visionResult ? (
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider ${
                        visionResult.verdict === 'CRITICAL SCAM'
                          ? 'border-rose-400/40 bg-rose-500/15 text-rose-200'
                          : visionResult.verdict === 'SUSPICIOUS'
                            ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                            : visionResult.verdict === 'SAFE'
                              ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                              : 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          visionResult.verdict === 'CRITICAL SCAM'
                            ? 'bg-rose-400'
                            : visionResult.verdict === 'SUSPICIOUS'
                              ? 'bg-amber-400'
                              : visionResult.verdict === 'SAFE'
                                ? 'bg-emerald-400'
                                : 'bg-sky-400'
                        }`}
                      />
                      Forensics Complete
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-white/[0.04] px-2.5 py-0.5 kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                      <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
                      Idle
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Scam Posters, Screenshot OCR, ELA Integrity &amp; UPI QR Verification
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden md:inline-flex items-center gap-1.5 rounded-xl border border-white/[0.09] bg-[#060911]/70 px-3 py-1.5 kn-mono text-[11px] text-slate-300">
                <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                <span>QR Payload Audit • ELA Tamper Check • OCR Text Scan</span>
              </span>

              {urlMatterStats && (
                <span className="rounded-xl border border-cyan-400/30 bg-cyan-500/10 px-3 py-1.5 kn-mono text-[11px] font-semibold text-cyan-200 kn-tabular">
                  {(urlMatterStats.accuracy * 100).toFixed(1)}% Acc •{' '}
                  {urlMatterStats.total_samples} Samples
                </span>
              )}
            </div>
          </div>

          {/* Responsive Two-Column Desktop Layout */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* LEFT PANEL — Image / QR Input Stage */}
            <div
              ref={visionInputSpotlight.ref}
              onMouseMove={visionInputSpotlight.onMouseMove}
              onPaste={handleVisionPaste}
              className="lg:col-span-5 kn-card kn-spotlight-card p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-xs font-semibold text-slate-200">
                    Image / QR Input Stage
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    Drop, browse, or paste (Ctrl+V) screenshot or QR
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => visionFileInputRef.current?.click()}
                    className="kn-press-detent inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.04] hover:border-cyan-400/50 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 cursor-pointer"
                  >
                    <Upload className="h-3 w-3 text-cyan-300" />
                    <span>{uploadedFileObj ? 'Replace' : 'Choose Image'}</span>
                  </button>
                  {(uploadedFileObj || visionResult) && (
                    <button
                      type="button"
                      onClick={clearVisionInput}
                      className="kn-press-detent inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#060911]/80 hover:text-white px-2.5 py-1.5 text-[11px] text-slate-300 cursor-pointer"
                    >
                      <RotateCcw className="h-3 w-3" />
                      <span>Reset</span>
                    </button>
                  )}
                </div>
                <input
                  ref={visionFileInputRef}
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
                  onChange={handleVisionFileUpload}
                  className="sr-only"
                />
              </div>

              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleVisionDrop}
                onClick={() => visionFileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    visionFileInputRef.current?.click();
                  }
                }}
                className="group flex flex-col items-center justify-center rounded-2xl border border-dashed border-cyan-400/30 bg-[#060911]/75 hover:border-cyan-300/60 hover:bg-cyan-500/[0.04] px-4 py-6 text-center cursor-pointer transition-colors"
              >
                <div className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300 mb-2.5 group-hover:scale-105 transition-transform">
                  <Camera className="h-5 w-5" />
                </div>
                <span className="text-xs font-semibold text-white">
                  Drop `.png`, `.jpg`, `.jpeg`, or `.webp` image, or click to select
                </span>
                <span className="mt-1 kn-mono text-[10px] text-slate-400">
                  Deterministic OpenCV QR + ELA Check + RapidOCR + URL-Matter ML
                </span>
              </div>

              {uploadedFileObj && (
                <div className="rounded-2xl border border-cyan-400/30 bg-cyan-500/[0.05] p-3.5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="truncate font-semibold text-white min-w-0 flex-1">
                      {uploadedFileObj.name}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {(visionResult?.imageForensics?.dimensions ||
                        visionImgDimensions) && (
                        <span className="rounded-md border border-white/10 bg-[#060911]/85 px-1.5 py-0.5 kn-mono text-[10px] text-cyan-200 kn-tabular">
                          {(
                            visionResult?.imageForensics?.dimensions ||
                            visionImgDimensions
                          )?.width}
                          ×
                          {(
                            visionResult?.imageForensics?.dimensions ||
                            visionImgDimensions
                          )?.height}
                          px
                        </span>
                      )}
                      <span className="rounded-md border border-white/10 bg-[#060911]/85 px-1.5 py-0.5 kn-mono text-[10px] text-slate-300 kn-tabular">
                        {uploadedFileObj.size >= 1024 * 1024
                          ? `${(uploadedFileObj.size / (1024 * 1024)).toFixed(2)} MB`
                          : `${Math.max(1, Math.round(uploadedFileObj.size / 1024))} KB`}
                      </span>
                    </div>
                  </div>

                  {uploadedImgUrl && (
                    <div className="relative rounded-xl overflow-hidden bg-[#060911] border border-white/10 flex items-center justify-center p-2">
                      <img
                        src={uploadedImgUrl}
                        alt="Uploaded screenshot or QR preview"
                        onLoad={(e) => {
                          const img = e.currentTarget;
                          if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                            setVisionImgDimensions({
                              width: img.naturalWidth,
                              height: img.naturalHeight,
                            });
                          }
                        }}
                        className="max-h-60 w-auto object-contain rounded"
                      />
                      <button
                        type="button"
                        onClick={() => setShowVisionFullImage(true)}
                        className="kn-press-detent absolute bottom-2 right-2 inline-flex items-center gap-1 rounded-lg border border-white/20 bg-slate-950/85 hover:bg-slate-900 px-2.5 py-1 kn-mono text-[10px] font-semibold text-slate-100 cursor-pointer"
                      >
                        <Maximize2 className="h-3 w-3 text-cyan-300" />
                        <span>Full Preview</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              <button
                type="button"
                onClick={() => void handleRunVision()}
                disabled={visionLoading || !uploadedFileObj}
                className="kn-press-detent w-full flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 to-sky-400 hover:from-cyan-300 hover:to-sky-300 disabled:opacity-45 px-4 py-3 text-xs font-bold text-[#060911] cursor-pointer"
              >
                <ScanSearch className="h-4 w-4" />
                <span>
                  {visionLoading
                    ? 'Decoding QR & Inspecting Forensics...'
                    : 'Analyze Visual / QR'}
                </span>
              </button>
            </div>

            {/* RIGHT PANEL — Forensics & Verdict Dashboard */}
            <div
              ref={visionOutputSpotlight.ref}
              onMouseMove={visionOutputSpotlight.onMouseMove}
              className="lg:col-span-7 kn-card kn-spotlight-card p-5 space-y-4"
            >
              {visionLoading ? (
                <div className="py-16 text-center space-y-3">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/35 bg-cyan-500/10">
                    <QrCode className="h-6 w-6 text-cyan-300 animate-pulse motion-reduce:animate-none" />
                  </div>
                  <p className="text-sm font-semibold text-white">
                    Decoding QR payloads &amp; inspecting visual forensics...
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Running deterministic OpenCV QR decode, ELA tamper check, bounded OCR, and URL-Matter scoring.
                  </p>
                </div>
              ) : visionResult ? (
                <>
                  {visionResult.backendError && (
                    <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-3.5 py-2.5 text-xs text-rose-200 leading-relaxed">
                      <strong className="text-rose-300">API Error: </strong>
                      {visionResult.backendError}
                    </div>
                  )}

                  {/* 1. Hero Verdict Card */}
                  {(() => {
                    const heroTone =
                      visionResult.verdict === 'CRITICAL SCAM'
                        ? 'border-rose-500/35 bg-gradient-to-br from-rose-500/[0.08] via-[#0b1222] to-[#060911]'
                        : visionResult.verdict === 'SUSPICIOUS'
                          ? 'border-amber-500/35 bg-gradient-to-br from-amber-500/[0.08] via-[#0b1222] to-[#060911]'
                          : visionResult.verdict === 'SAFE'
                            ? 'border-emerald-500/35 bg-gradient-to-br from-emerald-500/[0.08] via-[#0b1222] to-[#060911]'
                            : 'border-sky-500/35 bg-gradient-to-br from-sky-500/[0.08] via-[#0b1222] to-[#060911]';
                    const headlineVerdict =
                      visionResult.verdict === 'NEEDS_CONTEXT' ||
                      visionResult.mlVerdict === 'LOW_CONFIDENCE'
                        ? 'NEEDS_CONTEXT / LOW_CONFIDENCE'
                        : visionResult.verdict;
                    const oneLineSummary =
                      visionResult.summary ||
                      visionResult.verdictExplanation?.why_selected ||
                      visionResult.reasons?.[0] ||
                      'Visual and QR inspection completed.';
                    const dedupReasons = Array.from(
                      new Set(
                        (visionResult.reasons || [])
                          .map((r) => r.trim())
                          .filter(Boolean)
                      )
                    );

                    return (
                      <div className={`rounded-2xl border p-4 space-y-3.5 ${heroTone}`}>
                        <div className="flex flex-wrap items-center justify-between gap-4">
                          <div className="flex items-center gap-3.5 min-w-0">
                            <RadialGauge
                              value={visionResult.riskScore}
                              label="Risk"
                              sublabel="/100"
                              mode="risk"
                              size={88}
                            />
                            <div className="space-y-1 min-w-0">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="kn-mono text-[10px] uppercase tracking-wider text-slate-400">
                                  Forensic Verdict
                                </span>
                                <SeverityBadge verdict={visionResult.verdict} size="sm" />
                              </div>
                              <h3 className="font-display text-lg sm:text-xl font-extrabold text-white tracking-tight break-words">
                                {headlineVerdict}
                              </h3>
                              {visionResult.detectedTrapType && (
                                <div className="inline-block rounded-md border border-amber-400/30 bg-amber-500/10 px-2 py-0.5 kn-mono text-[10px] text-amber-200">
                                  {visionResult.detectedTrapType}
                                </div>
                              )}
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center gap-2.5 sm:text-right">
                            <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                              <div className="kn-mono text-[9px] uppercase text-slate-400">
                                Risk Score
                              </div>
                              <div className="kn-mono text-base font-extrabold text-white kn-tabular">
                                {visionResult.riskScore}/100
                              </div>
                            </div>
                            {visionResult.confidence !== undefined && (
                              <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                                <div className="kn-mono text-[9px] uppercase text-slate-400">
                                  Confidence
                                </div>
                                <div className="kn-mono text-base font-extrabold text-cyan-200 kn-tabular">
                                  {(visionResult.confidence * 100).toFixed(0)}%
                                </div>
                              </div>
                            )}
                            {visionResult.scamProbability !== undefined && (
                              <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 px-3 py-2">
                                <div className="kn-mono text-[9px] uppercase text-slate-400">
                                  ML Scam Prob
                                </div>
                                <div className="kn-mono text-base font-extrabold text-slate-100 kn-tabular">
                                  {(visionResult.scamProbability * 100).toFixed(1)}%
                                </div>
                              </div>
                            )}
                          </div>
                        </div>

                        <p className="text-xs text-slate-200 leading-relaxed border-t border-white/[0.08] pt-2.5">
                          {oneLineSummary}
                        </p>

                        {dedupReasons.length > 0 && (
                          <div className="rounded-xl border border-cyan-500/20 bg-cyan-500/[0.05] p-3 space-y-1.5">
                            <div className="kn-mono text-[10px] uppercase tracking-wider text-cyan-300 font-bold">
                              Key Evidence Reasons
                            </div>
                            <ul className="space-y-1 text-xs text-slate-200 leading-relaxed">
                              {dedupReasons.map((reason, idx) => (
                                <li key={idx} className="flex items-start gap-2">
                                  <ShieldAlert className="h-3.5 w-3.5 text-cyan-400 shrink-0 mt-0.5" />
                                  <span>{reason}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {/* Expandable Full Evidence Audit (Preserved verbatim) */}
                        {(visionResult.verdictExplanation ||
                          visionResult.qrEvidence ||
                          visionResult.ocrEvidence ||
                          visionResult.imageForensics) && (
                          <div className="rounded-xl border border-white/[0.08] bg-[#060911]/80 overflow-hidden">
                            <button
                              type="button"
                              onClick={() =>
                                setShowVisualEvidenceBreakdown((prev) => !prev)
                              }
                              className="w-full flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-white/[0.03] transition cursor-pointer"
                            >
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="kn-mono text-[11px] uppercase tracking-wider font-bold text-cyan-300">
                                  Evidence Breakdown
                                </span>
                                {visionResult.ocrStatus && (
                                  <span
                                    className={`rounded border px-1.5 py-0.5 kn-mono text-[10px] ${
                                      visionResult.ocrStatus === 'SUCCESS'
                                        ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                                        : 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                                    }`}
                                  >
                                    OCR: {visionResult.ocrStatus}
                                  </span>
                                )}
                                {visionResult.qrEvidence && (
                                  <span className="rounded border border-white/10 bg-slate-900 px-1.5 py-0.5 kn-mono text-[10px] text-slate-300">
                                    QR: {visionResult.qrEvidence.qr_detection_status} (
                                    {visionResult.qrEvidence.decoded_count ??
                                      visionResult.qrEvidence.qr_count}
                                    /
                                    {visionResult.qrEvidence.total_detected_count ??
                                      visionResult.qrEvidence.qr_count}
                                    )
                                  </span>
                                )}
                                {visionResult.imageForensics?.sha256_hash && (
                                  <span className="rounded border border-white/10 bg-slate-900 px-1.5 py-0.5 kn-mono text-[10px] text-slate-400">
                                    SHA-256: {visionResult.imageForensics.sha256_hash.slice(0, 10)}…
                                  </span>
                                )}
                              </div>
                              <span className="inline-flex items-center gap-1 kn-mono text-[11px] text-cyan-200">
                                {showVisualEvidenceBreakdown ? (
                                  <>
                                    <span>Hide</span>
                                    <ChevronUp className="h-3.5 w-3.5" />
                                  </>
                                ) : (
                                  <>
                                    <span>Inspect Audit</span>
                                    <ChevronDown className="h-3.5 w-3.5" />
                                  </>
                                )}
                              </span>
                            </button>

                            {showVisualEvidenceBreakdown && (
                              <div className="border-t border-white/[0.08] p-3.5 space-y-3 text-xs">
                                {/* ML Classification vs Verification Result */}
                                {(visionResult.mlClassification ||
                                  visionResult.verificationResult) && (
                                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                                    {visionResult.mlClassification && (
                                      <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 p-2.5 space-y-1 text-[11px]">
                                        <div className="text-[10px] kn-mono uppercase text-cyan-300 font-bold">
                                          ML Classification
                                        </div>
                                        <div className="kn-mono text-white font-semibold">
                                          {visionResult.mlClassification.ml_verdict} (Scam Prob:{' '}
                                          {(
                                            visionResult.mlClassification
                                              .scam_probability * 100
                                          ).toFixed(1)}
                                          %)
                                        </div>
                                        {visionResult.mlClassification.model_version && (
                                          <div className="text-[10px] text-cyan-200/80 kn-mono">
                                            Model: {visionResult.mlClassification.model_version}
                                            {visionResult.mlClassification.updated_model_used
                                              ? ' • active'
                                              : ''}
                                          </div>
                                        )}
                                        {visionResult.mlClassification
                                          .training_sample_similarity !== null && (
                                          <div className="text-[10px] text-amber-200 kn-mono">
                                            Training Match:{' '}
                                            {
                                              visionResult.mlClassification
                                                .training_sample_label
                                            }{' '}
                                            •{' '}
                                            {(
                                              visionResult.mlClassification
                                                .training_sample_similarity * 100
                                            ).toFixed(1)}
                                            % similarity (not authenticity proof)
                                          </div>
                                        )}
                                      </div>
                                    )}
                                    {visionResult.verificationResult && (
                                      <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 p-2.5 space-y-1 text-[11px]">
                                        <div className="text-[10px] kn-mono uppercase text-indigo-300 font-bold">
                                          Verification Result
                                        </div>
                                        <div className="kn-mono text-white font-semibold">
                                          {visionResult.verificationResult
                                            .official_source_verified
                                            ? 'OFFICIAL SOURCE VERIFIED'
                                            : 'UNVERIFIED SOURCE'}{' '}
                                          •{' '}
                                          {
                                            visionResult.verificationResult
                                              .claim_support_status
                                          }
                                        </div>
                                        {visionResult.verificationResult.limitation && (
                                          <div className="text-[10px] text-amber-200">
                                            {visionResult.verificationResult.limitation}
                                          </div>
                                        )}
                                      </div>
                                    )}
                                  </div>
                                )}

                                {/* Verdict Rationale & Missing Information */}
                                {visionResult.verdictExplanation && (
                                  <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 p-2.5 space-y-1.5">
                                    <div className="text-[10px] kn-mono uppercase text-cyan-300 font-bold">
                                      Why Verdict Was Assigned
                                    </div>
                                    <p className="text-[11px] text-slate-200 leading-relaxed">
                                      {visionResult.verdictExplanation.why_selected}
                                    </p>
                                    {visionResult.verdictExplanation.missing_information
                                      .length > 0 && (
                                      <div className="pt-1 border-t border-white/[0.08] space-y-1">
                                        <div className="text-[10px] kn-mono uppercase text-amber-300">
                                          Verification Limitations / Missing Information
                                        </div>
                                        <ul className="space-y-0.5 text-[11px] text-amber-200/90">
                                          {visionResult.verdictExplanation.missing_information.map(
                                            (m, idx) => (
                                              <li key={idx}>• {m}</li>
                                            )
                                          )}
                                        </ul>
                                      </div>
                                    )}
                                  </div>
                                )}

                                {/* Structured Evidence Matrix */}
                                {visionResult.evidenceItems &&
                                  visionResult.evidenceItems.length > 0 && (
                                    <div className="space-y-1.5">
                                      <div className="text-[10px] kn-mono uppercase text-slate-400 font-bold">
                                        Structured Signal Matrix
                                      </div>
                                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                                        {visionResult.evidenceItems.map((ev, idx) => (
                                          <div
                                            key={idx}
                                            className="rounded-lg border border-white/[0.08] bg-slate-900/60 p-2 space-y-1"
                                          >
                                            <div className="flex items-center justify-between gap-2">
                                              <span className="text-[11px] font-semibold text-white">
                                                {ev.indicator}
                                              </span>
                                              <span
                                                className={`rounded px-1.5 py-0.5 kn-mono text-[9px] font-bold ${
                                                  ev.status === 'DETECTED'
                                                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/35'
                                                    : ev.status === 'UNKNOWN'
                                                      ? 'bg-amber-500/15 text-amber-300 border border-amber-500/35'
                                                      : 'bg-slate-800 text-slate-400 border border-slate-700'
                                                }`}
                                              >
                                                {ev.status}
                                              </span>
                                            </div>
                                            <p className="text-[10px] text-slate-300 break-words">
                                              {ev.evidence}
                                            </p>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}

                                {/* URL Analysis Evidence */}
                                {visionResult.urlEvidence &&
                                  visionResult.urlEvidence.length > 0 && (
                                    <div className="space-y-1.5">
                                      <div className="text-[10px] kn-mono uppercase text-slate-400 font-bold">
                                        URL Analysis Evidence ({visionResult.urlEvidence.length})
                                      </div>
                                      {visionResult.urlEvidence.map((ue, idx) => (
                                        <div
                                          key={idx}
                                          className="rounded-lg border border-white/[0.08] bg-slate-900/60 p-2.5 space-y-1 text-[11px]"
                                        >
                                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                                            <span className="kn-mono text-cyan-200 break-all">
                                              {ue.exact_url}
                                            </span>
                                            <span className="kn-mono text-[10px] text-slate-300">
                                              {ue.url_classification} • {ue.https_status} •{' '}
                                              {ue.ownership_reputation_verified
                                                ? 'Official Verified'
                                                : 'Ownership Unverified'}
                                            </span>
                                          </div>
                                          <div className="text-[10px] text-slate-400 kn-mono">
                                            Host: {ue.hostname || 'n/a'} • Domain:{' '}
                                            {ue.registered_domain || 'n/a'} • Category:{' '}
                                            {ue.domain_category || 'UNVERIFIED'}
                                            {ue.platform_owner
                                              ? ` • Platform: ${ue.platform_owner}`
                                              : ''}{' '}
                                            • Redirect: {ue.redirect_status}
                                          </div>
                                          <p className="text-[11px] text-slate-300">
                                            {ue.verification_note}
                                          </p>
                                        </div>
                                      ))}
                                    </div>
                                  )}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* 2. Decoded QR / Payload Inspector */}
                  <div className="rounded-2xl border border-white/[0.09] bg-[#060911]/85 p-3.5 space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="kn-mono text-[11px] uppercase tracking-wider text-amber-300 font-bold">
                        Decoded QR / Payload Inspector
                      </span>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {visionResult.upiVpa &&
                          visionResult.upiVpa !== 'None detected' &&
                          visionResult.upiVpa !== 'Unavailable' && (
                            <span className="rounded-md bg-amber-500/15 border border-amber-400/30 px-2 py-0.5 kn-mono text-[10px] text-amber-200">
                              UPI: {visionResult.upiVpa}
                            </span>
                          )}
                        <span className="rounded-md border border-white/10 bg-slate-900 px-2 py-0.5 kn-mono text-[10px] text-slate-300 kn-tabular">
                          {visionResult.qrCodes.length > 0
                            ? `${visionResult.qrCodes.length} decoded${
                                visionResult.qrEvidence?.total_detected_count !== undefined
                                  ? ` / ${visionResult.qrEvidence.total_detected_count} detected`
                                  : ''
                              }`
                            : '0 QR payloads'}
                        </span>
                      </div>
                    </div>

                    {visionResult.qrCodes.length > 0 ? (
                      <div className="space-y-2.5">
                        {visionResult.qrCodes.map((qr, idx) => {
                          const upiFields = parseUpiQrParams(qr.payload);
                          const uniqueQrFlags = Array.from(
                            new Set(
                              (qr.risk_flags || [])
                                .map((f) => f.trim())
                                .filter(Boolean)
                            )
                          );
                          return (
                            <div
                              key={idx}
                              className="rounded-xl border border-amber-500/30 bg-amber-500/[0.05] p-3 space-y-2"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="rounded bg-slate-900 border border-amber-400/35 px-1.5 py-0.5 kn-mono text-[10px] uppercase text-amber-300 font-bold">
                                    QR #{idx + 1} • {qr.payload_type || qr.type}
                                  </span>
                                  {qr.hostname && (
                                    <span className="rounded bg-slate-900 border border-white/10 px-1.5 py-0.5 kn-mono text-[10px] text-cyan-200">
                                      {qr.hostname}
                                    </span>
                                  )}
                                  {qr.https_status &&
                                    qr.https_status !== 'NOT_APPLICABLE' && (
                                      <span className="rounded bg-slate-900 border border-white/10 px-1.5 py-0.5 kn-mono text-[10px] text-slate-300">
                                        {qr.https_status}
                                      </span>
                                    )}
                                  {qr.platform_owner && (
                                    <span className="rounded bg-slate-900 border border-cyan-500/35 px-1.5 py-0.5 kn-mono text-[10px] text-cyan-200">
                                      {qr.platform_owner}
                                    </span>
                                  )}
                                  {qr.domain_reputation &&
                                    qr.domain_reputation !== 'NOT_APPLICABLE' && (
                                      <span className="rounded bg-slate-900 border border-white/10 px-1.5 py-0.5 kn-mono text-[10px] text-slate-300">
                                        {qr.domain_reputation}
                                      </span>
                                    )}
                                </div>
                                {uniqueQrFlags.length > 0 && (
                                  <span className="kn-mono text-[10px] font-bold text-rose-300">
                                    {uniqueQrFlags.length} risk flag(s)
                                  </span>
                                )}
                              </div>

                              {upiFields &&
                                (upiFields.pa ||
                                  upiFields.pn ||
                                  upiFields.am ||
                                  upiFields.tn) && (
                                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px]">
                                    {upiFields.pa && (
                                      <div className="rounded-lg border border-white/[0.08] bg-[#060911]/75 px-2.5 py-1.5">
                                        <span className="text-slate-400 kn-mono text-[10px]">
                                          UPI ID (pa):{' '}
                                        </span>
                                        <span className="kn-mono font-semibold text-amber-200 break-all">
                                          {upiFields.pa}
                                        </span>
                                      </div>
                                    )}
                                    {upiFields.pn && (
                                      <div className="rounded-lg border border-white/[0.08] bg-[#060911]/75 px-2.5 py-1.5">
                                        <span className="text-slate-400 kn-mono text-[10px]">
                                          Payee (pn):{' '}
                                        </span>
                                        <span className="font-semibold text-white">
                                          {upiFields.pn}
                                        </span>
                                      </div>
                                    )}
                                    {upiFields.am && (
                                      <div className="rounded-lg border border-white/[0.08] bg-[#060911]/75 px-2.5 py-1.5">
                                        <span className="text-slate-400 kn-mono text-[10px]">
                                          Amount (am):{' '}
                                        </span>
                                        <span className="kn-mono font-semibold text-rose-200">
                                          INR {upiFields.am}
                                        </span>
                                      </div>
                                    )}
                                    {upiFields.tn && (
                                      <div className="rounded-lg border border-white/[0.08] bg-[#060911]/75 px-2.5 py-1.5">
                                        <span className="text-slate-400 kn-mono text-[10px]">
                                          Note (tn):{' '}
                                        </span>
                                        <span className="text-slate-200">
                                          {upiFields.tn}
                                        </span>
                                      </div>
                                    )}
                                  </div>
                                )}

                              <div className="rounded-lg border border-white/[0.06] bg-[#060911]/85 px-2.5 py-2 kn-mono text-[11px] text-amber-100 break-all">
                                {qr.payload}
                              </div>

                              {uniqueQrFlags.length > 0 && (
                                <ul className="text-[11px] text-rose-200 space-y-0.5">
                                  {uniqueQrFlags.map((flag, fIdx) => (
                                    <li key={fIdx} className="flex items-start gap-1.5">
                                      <AlertTriangle className="h-3 w-3 text-rose-400 shrink-0 mt-0.5" />
                                      <span>{flag}</span>
                                    </li>
                                  ))}
                                </ul>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="rounded-xl border border-white/[0.07] bg-slate-950/60 px-3 py-2.5 text-xs text-slate-400">
                        <span className="font-semibold text-slate-200">
                          No QR payload detected.
                        </span>{' '}
                        {visionResult.qrEvidence?.verification_note ||
                          'No readable QR code was decoded from this image.'}
                      </div>
                    )}
                  </div>

                  {/* 3. Visual & ELA Forensics */}
                  {(() => {
                    const forensicFlags = Array.from(
                      new Set(
                        [
                          ...(visionResult.imageForensics?.manipulation_indicators || []),
                          ...(visionResult.ocrEvidence?.suspicious_phrases || []),
                        ]
                          .map((s) => s.trim())
                          .filter(Boolean)
                      )
                    );
                    const forensics = visionResult.imageForensics;
                    return (
                      <div className="rounded-2xl border border-white/[0.09] bg-[#060911]/85 p-3.5 space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="kn-mono text-[11px] uppercase tracking-wider text-indigo-300 font-bold">
                            Visual &amp; ELA Forensics
                          </span>
                          {forensics?.image_integrity_status && (
                            <span className="rounded-md border border-indigo-400/30 bg-indigo-500/10 px-2 py-0.5 kn-mono text-[10px] text-indigo-200">
                              {forensics.image_integrity_status}
                            </span>
                          )}
                        </div>

                        {forensics ? (
                          <div className="space-y-2.5 text-xs">
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 kn-mono kn-tabular text-[11px]">
                              <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 px-2.5 py-2">
                                <div className="text-[9px] uppercase text-slate-400">
                                  ELA Status
                                </div>
                                <div className="font-semibold text-white mt-0.5 truncate">
                                  {forensics.ela_status}
                                </div>
                              </div>
                              <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 px-2.5 py-2">
                                <div className="text-[9px] uppercase text-slate-400">
                                  ELA Anomaly
                                </div>
                                <div className="font-semibold text-cyan-200 mt-0.5">
                                  {forensics.ela_anomaly_score !== null
                                    ? `${forensics.ela_anomaly_score}/100`
                                    : 'N/A'}
                                </div>
                              </div>
                              <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 px-2.5 py-2">
                                <div className="text-[9px] uppercase text-slate-400">
                                  Hotspots
                                </div>
                                <div className="font-semibold text-slate-100 mt-0.5">
                                  {forensics.ela_hotspot_count}
                                </div>
                              </div>
                              <div className="rounded-lg border border-white/[0.08] bg-slate-900/70 px-2.5 py-2">
                                <div className="text-[9px] uppercase text-slate-400">
                                  QR Visual
                                </div>
                                <div className="font-semibold text-slate-100 mt-0.5 truncate">
                                  {forensics.qr_visual_detection}
                                </div>
                              </div>
                            </div>

                            {forensics.forensic_note && (
                              <p className="text-[11px] text-slate-300 leading-relaxed">
                                {forensics.forensic_note}
                              </p>
                            )}

                            {forensicFlags.length > 0 && (
                              <div className="flex flex-wrap gap-1.5">
                                {forensicFlags.map((flag) => (
                                  <span
                                    key={flag}
                                    className="inline-flex items-center gap-1 rounded-lg border border-amber-400/35 bg-amber-500/10 px-2 py-0.5 kn-mono text-[10px] text-amber-200"
                                  >
                                    <AlertTriangle className="h-3 w-3 text-amber-300" />
                                    <span>{flag}</span>
                                  </span>
                                ))}
                              </div>
                            )}

                            {forensics.sha256_hash && (
                              <div className="kn-mono text-[10px] text-slate-400 break-all">
                                SHA-256 Digest: {forensics.sha256_hash}
                              </div>
                            )}
                          </div>
                        ) : (
                          <p className="text-xs text-slate-400">
                            ELA telemetry unavailable for this scan (ensure FastAPI OpenCV forensics backend is reachable).
                          </p>
                        )}
                      </div>
                    );
                  })()}

                  {/* 4. Extracted OCR Text (Collapsible Monospace Block) */}
                  <div className="rounded-2xl border border-white/[0.09] bg-[#060911]/85 overflow-hidden">
                    <button
                      type="button"
                      onClick={() => setShowVisionOcrText((prev) => !prev)}
                      className="w-full flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-left hover:bg-white/[0.03] transition cursor-pointer"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="kn-mono text-[11px] uppercase tracking-wider text-cyan-300 font-bold">
                          Extracted OCR Text
                        </span>
                        {visionResult.ocrStatus && (
                          <span
                            className={`rounded border px-1.5 py-0.5 kn-mono text-[10px] ${
                              visionResult.ocrStatus === 'SUCCESS'
                                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                                : 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                            }`}
                          >
                            {visionResult.ocrStatus}
                          </span>
                        )}
                        <span className="kn-mono text-[10px] text-slate-400 kn-tabular">
                          {editableVisualText.trim()
                            ? `${editableVisualText.trim().length} chars`
                            : 'Empty'}
                        </span>
                      </div>
                      <span className="inline-flex items-center gap-1 kn-mono text-[11px] text-cyan-200">
                        {showVisionOcrText ? (
                          <>
                            <span>Collapse</span>
                            <ChevronUp className="h-3.5 w-3.5" />
                          </>
                        ) : (
                          <>
                            <span>Expand</span>
                            <ChevronDown className="h-3.5 w-3.5" />
                          </>
                        )}
                      </span>
                    </button>

                    {showVisionOcrText && (
                      <div className="border-t border-white/[0.08] p-3.5 space-y-2">
                        <textarea
                          rows={4}
                          value={editableVisualText}
                          onChange={(e) => setEditableVisualText(e.target.value)}
                          placeholder="No OCR text detected — optionally paste post/screenshot text here before training..."
                          className="w-full rounded-xl border border-white/[0.1] bg-slate-950/90 px-3 py-2 kn-mono text-xs text-slate-100 leading-relaxed placeholder:text-slate-500 focus:border-cyan-400/70 focus:outline-none"
                        />
                        {visionResult.ocrNote && (
                          <p className="text-[11px] kn-mono text-slate-400">
                            {visionResult.ocrNote}
                          </p>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 5. Company / Institution Claim Check (RAG KB) */}
                  {visionResult.companyCheck?.matched && (
                    <div className="rounded-2xl border border-indigo-400/25 bg-indigo-500/[0.05] p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="kn-mono text-[11px] uppercase tracking-wider text-indigo-300 font-bold">
                          Company / Institution Claim Check
                        </span>
                        <div className="flex flex-wrap items-center gap-1.5">
                          {visionResult.companyCheck.claim_support_status &&
                            visionResult.companyCheck.claim_support_status !==
                              'NOT_APPLICABLE' && (
                              <span
                                className={`rounded-full border px-2 py-0.5 kn-mono text-[10px] font-bold ${
                                  visionResult.companyCheck.claim_support_status ===
                                  'SUPPORTS'
                                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                                    : visionResult.companyCheck.claim_support_status ===
                                        'CONTRADICTS'
                                      ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                                      : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                                }`}
                              >
                                {visionResult.companyCheck.claim_support_status}
                              </span>
                            )}
                          <span
                            className={`rounded-full border px-2 py-0.5 kn-mono text-[10px] font-bold ${
                              visionResult.companyCheck.link_alignment === 'VERIFIED_OFFICIAL'
                                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                                : visionResult.companyCheck.link_alignment === 'MISMATCH'
                                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                                  : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                            }`}
                          >
                            {visionResult.companyCheck.link_alignment}
                          </span>
                        </div>
                      </div>

                      {visionResult.companyCheck.claim_checked && (
                        <div className="text-[11px] text-slate-300">
                          <span className="text-slate-400">Claim Checked: </span>
                          <span className="font-medium text-white">
                            {visionResult.companyCheck.claim_checked}
                          </span>
                          {visionResult.companyCheck.source_document && (
                            <div className="mt-0.5 kn-mono text-[10px] text-slate-400">
                              Source: {visionResult.companyCheck.source_document}
                              {visionResult.companyCheck.source_freshness
                                ? ` • Updated: ${visionResult.companyCheck.source_freshness}`
                                : ''}
                            </div>
                          )}
                        </div>
                      )}

                      {(visionResult.companyCheck.matched_companies.length > 0 ||
                        (visionResult.companyCheck.extracted_institutions
                          ?.length ?? 0) > 0) && (
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                          <span className="text-slate-400">Claimed Entity:</span>
                          {[
                            ...visionResult.companyCheck.matched_companies,
                            ...(visionResult.companyCheck
                              .extracted_institutions || []),
                          ].map((c) => (
                            <span
                              key={c}
                              className="rounded bg-slate-900 border border-indigo-400/30 px-2 py-0.5 font-semibold text-indigo-200"
                            >
                              {c}
                            </span>
                          ))}
                          {visionResult.companyCheck.institutional_context_types?.map(
                            (ctx) => (
                              <span
                                key={ctx}
                                className="rounded bg-slate-900 border border-amber-400/30 px-1.5 py-0.5 kn-mono text-[10px] text-amber-200"
                              >
                                {ctx}
                              </span>
                            )
                          )}
                          {visionResult.companyCheck.official_domains.slice(0, 3).map((d) => (
                            <span
                              key={d}
                              className="rounded bg-slate-900 border border-white/10 px-1.5 py-0.5 kn-mono text-[10px] text-cyan-200"
                            >
                              {d}
                            </span>
                          ))}
                        </div>
                      )}

                      {visionResult.companyCheck.retrieved_notes.length > 0 && (
                        <ul className="space-y-1 text-xs text-slate-200 leading-relaxed">
                          {visionResult.companyCheck.retrieved_notes.map((n, idx) => (
                            <li key={idx}>• {n}</li>
                          ))}
                        </ul>
                      )}

                      {visionResult.companyCheck.check_steps.length > 0 && (
                        <div className="pt-1 border-t border-indigo-400/15 space-y-1">
                          <div className="text-[10px] kn-mono uppercase text-slate-400">
                            Verification Steps
                          </div>
                          <ul className="space-y-0.5 text-[11px] text-slate-300">
                            {visionResult.companyCheck.check_steps.map((s, idx) => (
                              <li key={idx}>✓ {s}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}

                  {/* 6. Recommended Next Steps (Conditional 1930 / Chakshu Highlight) */}
                  {(() => {
                    const dos =
                      visionResult.verdictExplanation?.recommended_actions?.dos?.length
                        ? visionResult.verdictExplanation.recommended_actions.dos
                        : visionResult.dos || [];
                    const donts =
                      visionResult.verdictExplanation?.recommended_actions?.donts?.length
                        ? visionResult.verdictExplanation.recommended_actions.donts
                        : visionResult.donts || [];
                    const hasPaymentOrQrTrap =
                      (visionResult.upiVpa &&
                        visionResult.upiVpa !== 'None detected' &&
                        visionResult.upiVpa !== 'Unavailable') ||
                      visionResult.qrCodes.some(
                        (q) =>
                          q.type === 'upi' ||
                          q.payload_type === 'payment_uri' ||
                          q.risk_flags.length > 0
                      ) ||
                      /qr|upi|payment|fee/i.test(
                        visionResult.detectedTrapType || ''
                      );
                    const isHighRiskOrPayment =
                      visionResult.verdict === 'CRITICAL SCAM' ||
                      visionResult.verdict === 'SUSPICIOUS' ||
                      visionResult.mlVerdict === 'SCAM_TRAP' ||
                      hasPaymentOrQrTrap;

                    if (
                      dos.length === 0 &&
                      donts.length === 0 &&
                      !isHighRiskOrPayment
                    ) {
                      return null;
                    }

                    return (
                      <div className="rounded-2xl border border-emerald-500/25 bg-emerald-500/[0.04] p-3.5 space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="kn-mono text-[10px] uppercase tracking-wider text-emerald-300 font-bold">
                            Recommended Next Steps
                          </span>
                          {isHighRiskOrPayment && (
                            <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold text-rose-200">
                              <AlertTriangle className="h-3 w-3 text-rose-300" />
                              Report to 1930 / Chakshu
                            </span>
                          )}
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                          {dos.length > 0 && (
                            <div className="rounded-xl border border-emerald-500/20 bg-[#060911]/70 p-2.5 space-y-1">
                              <div className="kn-mono text-[10px] uppercase text-emerald-300 font-bold">
                                Recommended Actions
                              </div>
                              <ul className="space-y-1 text-emerald-100/90 leading-relaxed">
                                {dos.map((d, idx) => (
                                  <li key={idx} className="flex items-start gap-1.5">
                                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                    <span>{d}</span>
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {donts.length > 0 && (
                            <div className="rounded-xl border border-rose-500/25 bg-[#060911]/70 p-2.5 space-y-1">
                              <div className="kn-mono text-[10px] uppercase text-rose-300 font-bold">
                                Avoid Doing This
                              </div>
                              <ul className="space-y-1 text-rose-100/90 leading-relaxed">
                                {donts.map((d, idx) => (
                                  <li key={idx} className="flex items-start gap-1.5">
                                    <AlertTriangle className="h-3.5 w-3.5 text-rose-400 shrink-0 mt-0.5" />
                                    <span>{d}</span>
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>

                        {isHighRiskOrPayment && (
                          <div className="rounded-xl border border-rose-400/30 bg-rose-500/[0.08] px-3 py-2 text-[11px] text-rose-100 leading-relaxed">
                            <strong className="text-rose-200">
                              Payment / High-Risk Escalation:{' '}
                            </strong>
                            Never scan an unverified QR or enter your UPI PIN to receive money. If money was debited or coerced, report immediately on{' '}
                            <span className="kn-mono font-bold text-white">1930</span> /{' '}
                            <span className="kn-mono text-cyan-200">cybercrime.gov.in</span>{' '}
                            and report scam numbers/links on Sanchar Saathi{' '}
                            <span className="kn-mono text-cyan-200">Chakshu</span>.
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* 7. Footer Actions & Active Learning Retrain */}
                  <div className="pt-2 border-t border-white/[0.08] space-y-3">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        onClick={() => onEscalateToCopilot(visionResult)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-amber-400 to-rose-400 hover:from-amber-300 hover:to-rose-300 px-3.5 py-2 text-xs font-bold text-[#060911] cursor-pointer"
                      >
                        <MessageSquareWarning className="h-3.5 w-3.5" />
                        <span>Send to Recovery / 1930 Draft</span>
                      </button>

                      <button
                        type="button"
                        disabled={savingVault}
                        onClick={() => void handleSaveVault(visionResult)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-slate-100 cursor-pointer"
                      >
                        <FileLock2 className="h-3.5 w-3.5 text-emerald-300" />
                        <span>{savingVault ? 'Sealing...' : 'Seal SHA-256'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => onChangeTab('fusion')}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-cyan-500/35 bg-cyan-500/10 hover:bg-cyan-500/20 px-3 py-2 text-xs font-semibold text-cyan-200 cursor-pointer"
                      >
                        <Layers className="h-3.5 w-3.5" />
                        <span>Open Risk Fusion</span>
                      </button>
                    </div>

                    {savedNotice && (
                      <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                        {savedNotice}
                      </div>
                    )}

                    {/* Collapsible Active Learning Retrain Controls */}
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/65 overflow-hidden">
                      <button
                        type="button"
                        onClick={() => setShowVisionRetrainDrawer((prev) => !prev)}
                        aria-expanded={showVisionRetrainDrawer}
                        className="w-full flex items-center justify-between gap-2 px-3.5 py-2.5 text-left text-xs font-semibold text-slate-200 hover:bg-white/[0.03] transition-colors cursor-pointer"
                      >
                        <span className="flex items-center gap-2">
                          <BrainCircuit className="h-3.5 w-3.5 text-cyan-300" />
                          <span>Active Learning Retrain</span>
                          {urlMatterStats && (
                            <span className="kn-mono text-[10px] text-slate-400 kn-tabular">
                              ({urlMatterStats.total_samples} trained samples)
                            </span>
                          )}
                        </span>
                        {showVisionRetrainDrawer ? (
                          <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
                        ) : (
                          <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
                        )}
                      </button>

                      {showVisionRetrainDrawer && (
                        <div className="border-t border-white/[0.08] px-3.5 py-3 space-y-2.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              type="button"
                              disabled={visionTrainBusy}
                              onClick={() => void handleTrainVisualMatter(1)}
                              className="kn-press-detent rounded-xl border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-rose-200 cursor-pointer"
                            >
                              {visionTrainBusy ? 'Retraining...' : 'Mark & Train as Scam'}
                            </button>
                            <button
                              type="button"
                              disabled={visionTrainBusy}
                              onClick={() => void handleTrainVisualMatter(0)}
                              className="kn-press-detent rounded-xl border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 disabled:opacity-50 px-3.5 py-2 text-xs font-bold text-emerald-200 cursor-pointer"
                            >
                              {visionTrainBusy ? 'Retraining...' : 'Mark & Train as Safe'}
                            </button>
                          </div>

                          {visionTrainError && (
                            <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-[11px] kn-mono text-rose-200 leading-relaxed">
                              <strong className="text-rose-300">Retrain Failed: </strong>
                              {visionTrainError}
                            </div>
                          )}

                          {visionTrainNotice && (
                            <div className="space-y-1.5">
                              <div className="text-[11px] kn-mono text-cyan-200">
                                {visionTrainNotice}
                              </div>
                              {visionTrainingStatus && (
                                <div className="flex flex-wrap gap-1.5 text-[10px] kn-mono">
                                  <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                                    ✓ Feedback received &amp; saved (
                                    {visionTrainingStatus.unique_samples} unique)
                                  </span>
                                  <span className="rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 text-emerald-300">
                                    ✓ Model retrained
                                  </span>
                                  <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 text-cyan-200">
                                    ✓ Version: {visionTrainingStatus.model_version}
                                  </span>
                                  <span className="rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 text-cyan-200">
                                    ✓ Updated model used in re-scan
                                  </span>
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                /* Helpful Compact Empty State */
                <div className="py-14 px-4 text-center space-y-4">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-amber-400/25 bg-amber-500/10 text-amber-300">
                    <QrCode className="h-6 w-6" />
                  </div>
                  <div className="space-y-1.5 max-w-md mx-auto">
                    <h3 className="font-display text-sm font-bold text-white">
                      Ready to Inspect Screenshots, Posters &amp; QR Codes
                    </h3>
                    <p className="text-xs text-slate-400 leading-relaxed">
                      Upload or paste a WhatsApp/Telegram screenshot, internship poster, or UPI QR image and click <strong className="text-slate-200">Analyze Visual / QR</strong>.
                    </p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 max-w-lg mx-auto text-left pt-1">
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-amber-300">
                        1. QR Payload Audit
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Decodes multi-QR UPI handles, amounts &amp; hidden links.
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-indigo-300">
                        2. ELA &amp; Integrity
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Checks Error Level Analysis anomalies &amp; SHA-256 hash.
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-[#060911]/70 p-2.5">
                      <div className="kn-mono text-[10px] font-bold text-cyan-300">
                        3. OCR &amp; Claims
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Extracts poster text &amp; checks institution/company KB.
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Unclipped Full Image Preview Overlay */}
          {showVisionFullImage && uploadedImgUrl && (
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 backdrop-blur-sm p-4"
              role="dialog"
              aria-modal="true"
              aria-label="Uploaded Visual Preview"
              onClick={() => setShowVisionFullImage(false)}
            >
              <div
                className="kn-card max-w-4xl w-full p-4 space-y-3 border-cyan-500/35"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="flex items-center justify-between gap-3 border-b border-white/[0.08] pb-2.5">
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-white truncate">
                      {uploadedFileObj?.name || 'Uploaded Visual'}
                    </div>
                    {(visionResult?.imageForensics?.dimensions ||
                      visionImgDimensions) && (
                      <div className="kn-mono text-[10px] text-slate-400 kn-tabular">
                        {(
                          visionResult?.imageForensics?.dimensions ||
                          visionImgDimensions
                        )?.width}
                        ×
                        {(
                          visionResult?.imageForensics?.dimensions ||
                          visionImgDimensions
                        )?.height}{' '}
                        px
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowVisionFullImage(false)}
                    className="kn-press-detent rounded-lg border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] p-1.5 text-slate-200 cursor-pointer"
                    aria-label="Close full image preview"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
                <div className="rounded-xl bg-[#060911] border border-white/10 p-2 flex items-center justify-center">
                  <img
                    src={uploadedImgUrl}
                    alt="Full unclipped uploaded visual"
                    className="max-h-[78vh] w-auto max-w-full object-contain rounded"
                  />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB D: UNIFIED RISK FUSION OUTPUT */}
      {activeTab === 'fusion' && (
        <div className="space-y-5">
          {latestFusion ? (
            (() => {
              const verdict = latestFusion.verdict;
              const isCritical = verdict === 'CRITICAL SCAM';
              const isSuspicious = verdict === 'SUSPICIOUS';
              const isHighRisk = isCritical || isSuspicious;
              const isSafe = verdict === 'SAFE';

              const heroTone = isCritical
                ? 'border-rose-500/35 bg-gradient-to-br from-rose-500/[0.09] via-[#0b1222] to-[#060911]'
                : isSuspicious
                  ? 'border-amber-500/35 bg-gradient-to-br from-amber-500/[0.09] via-[#0b1222] to-[#060911]'
                  : isSafe
                    ? 'border-emerald-500/35 bg-gradient-to-br from-emerald-500/[0.09] via-[#0b1222] to-[#060911]'
                    : 'border-sky-500/35 bg-gradient-to-br from-sky-500/[0.09] via-[#0b1222] to-[#060911]';

              const plainTakeaway = isCritical
                ? 'High scam risk detected — do not pay money, scan payment QRs, or share OTP/UPI PIN details.'
                : isSuspicious
                  ? 'Warning signs detected — pause and verify independently through an official app or website before acting.'
                  : isSafe
                    ? 'No scam triggers or risky links appeared in this check, though keeping OTPs and PINs private is always essential.'
                    : 'Not enough verified proof yet — confirm who sent this and check the official domain or organization directly.';

              const collectNonEmpty = (items: Array<string | undefined | null>) =>
                Array.from(
                  new Set(
                    items
                      .map((item) => (item || '').trim())
                      .filter((item) => item.length > 0)
                  )
                );

              const combinedReasons = collectNonEmpty([
                ...(nlpResult?.detectedEvidence || []),
                ...(nlpResult?.explanations || []),
                ...(nlpResult?.generalRiskIndicators || []),
                nlpResult?.realityCheck,
                ...(voiceResult?.whyFake || []),
                ...(voiceResult?.authenticSignals || []),
                ...(voiceResult?.explanations || []),
                voiceResult?.realityCheck,
                ...(visionResult?.reasons || []),
                visionResult?.summary,
                latestFusion.summary,
              ]).slice(0, 7);

              const cleanDos = collectNonEmpty(latestFusion.dos || []);
              const cleanDonts = collectNonEmpty(latestFusion.donts || []);

              const handleCopyFusionSummary = () => {
                const lines = [
                  `KavachNet Risk Fusion Summary`,
                  `Verdict: ${latestFusion.verdict} (${latestFusion.riskScore}/100)`,
                  `Source Shield: ${latestFusion.modality}`,
                  `Takeaway: ${plainTakeaway}`,
                  combinedReasons.length > 0
                    ? `Key Findings:\n- ${combinedReasons.join('\n- ')}`
                    : '',
                  cleanDos.length > 0
                    ? `Recommended Steps:\n- ${cleanDos.join('\n- ')}`
                    : '',
                ]
                  .filter(Boolean)
                  .join('\n\n');
                if (typeof navigator !== 'undefined' && navigator.clipboard) {
                  void navigator.clipboard.writeText(lines);
                  setFusionCopied(true);
                  setTimeout(() => setFusionCopied(false), 2000);
                }
              };

              const modalityCards: Array<{
                id: 'nlp' | 'voice' | 'vision';
                title: string;
                icon: React.ComponentType<{ className?: string }>;
                accent: string;
                scanned: boolean;
                score?: number;
                verdict?: typeof latestFusion.verdict;
                summary: string;
                emptyHint: string;
              }> = [
                {
                  id: 'nlp',
                  title: 'NLP & URL Shield',
                  icon: Link2,
                  accent: 'text-cyan-300 border-cyan-400/30 bg-cyan-500/10',
                  scanned: Boolean(nlpResult),
                  score: nlpResult?.riskScore,
                  verdict: nlpResult?.verdict,
                  summary:
                    nlpResult?.plainSummary ||
                    nlpResult?.summary ||
                    'Message and URL inspection completed.',
                  emptyHint: 'No SMS, email, or link checked yet.',
                },
                {
                  id: 'voice',
                  title: 'Voice Guard',
                  icon: Mic,
                  accent: 'text-rose-300 border-rose-400/30 bg-rose-500/10',
                  scanned: Boolean(voiceResult),
                  score: voiceResult?.riskScore,
                  verdict: voiceResult?.verdict,
                  summary:
                    voiceResult?.callCategory ||
                    voiceResult?.summary ||
                    'Call recording or speech transcript checked.',
                  emptyHint: 'No call recording or live speech checked yet.',
                },
                {
                  id: 'vision',
                  title: 'Visual & QR Shield',
                  icon: QrCode,
                  accent: 'text-amber-300 border-amber-400/30 bg-amber-500/10',
                  scanned: Boolean(visionResult),
                  score: visionResult?.riskScore,
                  verdict: visionResult?.verdict,
                  summary:
                    visionResult?.summary ||
                    'Screenshot OCR, ELA, and QR inspection completed.',
                  emptyHint: 'No poster, screenshot, or QR image scanned yet.',
                },
              ];

              return (
                <>
                  {/* 1. Hero User-First Verdict Card */}
                  <div
                    ref={fusionHeroSpotlight.ref}
                    onMouseMove={fusionHeroSpotlight.onMouseMove}
                    className={`kn-card kn-spotlight-card border p-5 sm:p-6 ${heroTone}`}
                  >
                    <div className="flex flex-col md:flex-row md:items-center justify-between gap-5">
                      <div className="flex flex-col sm:flex-row sm:items-center gap-4 sm:gap-5 min-w-0">
                        <div className="shrink-0 self-start sm:self-center">
                          <RadialGauge
                            value={latestFusion.riskScore}
                            label="Fusion Score"
                            sublabel="/100"
                            mode="risk"
                            size={118}
                          />
                        </div>

                        <div className="space-y-2 min-w-0">
                          <div className="flex flex-wrap items-center gap-2.5">
                            <span className="kn-mono text-[10px] uppercase tracking-wider text-slate-400">
                              Unified Assessment • {latestFusion.modality}
                            </span>
                            <SeverityBadge verdict={latestFusion.verdict} size="lg" />
                          </div>

                          <div className="flex flex-wrap items-baseline gap-3">
                            <h2 className="font-display text-xl sm:text-2xl font-extrabold text-white tracking-tight">
                              Final Fusion Score:{' '}
                              <span className="kn-mono kn-tabular">
                                {latestFusion.riskScore}/100
                              </span>
                            </h2>
                          </div>

                          <p className="text-sm font-medium text-slate-100 leading-relaxed max-w-2xl">
                            {plainTakeaway}
                          </p>
                          <p className="text-xs text-slate-400 leading-relaxed max-w-2xl">
                            {latestFusion.summary}
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* 2. 3-Column Modality Summary Strip */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
                    {modalityCards.map((card) => {
                      const Icon = card.icon;
                      return (
                        <div
                          key={card.id}
                          className="kn-card p-4 flex flex-col justify-between gap-3 border border-white/[0.09]"
                        >
                          <div className="space-y-2.5">
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex items-center gap-2 min-w-0">
                                <span
                                  className={`flex h-7 w-7 items-center justify-center rounded-lg border shrink-0 ${card.accent}`}
                                >
                                  <Icon className="h-3.5 w-3.5" />
                                </span>
                                <span className="text-xs font-bold text-white truncate">
                                  {card.title}
                                </span>
                              </div>

                              {card.scanned && card.verdict ? (
                                <SeverityBadge verdict={card.verdict} size="sm" />
                              ) : (
                                <span className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 kn-mono text-[10px] text-slate-400 shrink-0">
                                  Not scanned yet
                                </span>
                              )}
                            </div>

                            {card.scanned && card.score !== undefined ? (
                              <>
                                <div className="flex items-baseline justify-between gap-2">
                                  <span className="kn-mono text-[10px] uppercase text-slate-400">
                                    Shield Risk Score
                                  </span>
                                  <span className="kn-mono text-base font-extrabold text-white kn-tabular">
                                    {card.score}/100
                                  </span>
                                </div>
                                <p className="text-xs text-slate-300 leading-relaxed line-clamp-2">
                                  {card.summary}
                                </p>
                              </>
                            ) : (
                              <p className="text-xs text-slate-400 leading-relaxed">
                                {card.emptyHint}
                              </p>
                            )}
                          </div>

                          <button
                            type="button"
                            onClick={() => onChangeTab(card.id)}
                            className="kn-press-detent w-full rounded-xl border border-white/10 bg-white/[0.03] hover:bg-white/[0.08] px-3 py-1.5 text-[11px] font-semibold text-slate-200 cursor-pointer text-center"
                          >
                            {card.scanned ? 'Review Scan' : 'Open Shield'}
                          </button>
                        </div>
                      );
                    })}
                  </div>

                  {/* 3. Scannable "Why?" & "What To Do Next" Section */}
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
                    {/* Left: Why it was flagged / cleared */}
                    <div className="lg:col-span-6 kn-card p-5 space-y-3">
                      <div className="flex items-center gap-2">
                        {isHighRisk ? (
                          <AlertTriangle className="h-4 w-4 text-amber-300 shrink-0" />
                        ) : (
                          <ShieldCheck className="h-4 w-4 text-cyan-300 shrink-0" />
                        )}
                        <h3 className="font-display text-sm font-bold text-white">
                          {isHighRisk
                            ? 'Why This Was Flagged'
                            : isSafe
                              ? 'Why This Appears Safe'
                              : 'Why Verification Is Needed'}
                        </h3>
                      </div>

                      {combinedReasons.length > 0 ? (
                        <ul className="space-y-2 text-xs text-slate-200 leading-relaxed">
                          {combinedReasons.map((reason, idx) => (
                            <li
                              key={`${idx}-${reason.slice(0, 24)}`}
                              className="flex items-start gap-2.5 rounded-xl border border-white/[0.06] bg-[#060911]/70 px-3 py-2"
                            >
                              <span
                                className={`h-1.5 w-1.5 rounded-full shrink-0 mt-1.5 ${
                                  isCritical
                                    ? 'bg-rose-400'
                                    : isSuspicious
                                      ? 'bg-amber-400'
                                      : isSafe
                                        ? 'bg-emerald-400'
                                        : 'bg-sky-400'
                                }`}
                              />
                              <span>{reason}</span>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-xs text-slate-400">
                          No detailed evidence strings were returned for this scan.
                        </p>
                      )}
                    </div>

                    {/* Right: Verdict-Tailored What To Do Next */}
                    <div className="lg:col-span-6 kn-card p-5 space-y-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="font-display text-sm font-bold text-white">
                          What To Do Next
                        </h3>
                        {isHighRisk ? (
                          <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold text-rose-200">
                            <AlertTriangle className="h-3 w-3 text-rose-300" />
                            Act Cautiously
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/35 bg-emerald-500/10 px-2.5 py-0.5 kn-mono text-[10px] font-semibold text-emerald-200">
                            Verification Checklist
                          </span>
                        )}
                      </div>

                      {isHighRisk ? (
                        <>
                          <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-100 leading-relaxed">
                            <strong className="text-rose-200">
                              Stop before paying or sharing credentials:{' '}
                            </strong>
                            Do not send money, scan unknown payment QR codes, install apps, or share OTPs/UPI PINs.
                          </div>

                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                            {cleanDos.length > 0 && (
                              <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.05] p-3 space-y-1.5">
                                <div className="kn-mono text-[10px] font-bold uppercase text-emerald-300">
                                  Safe Actions
                                </div>
                                <ul className="space-y-1.5 text-slate-200">
                                  {cleanDos.map((item, idx) => (
                                    <li key={idx} className="flex items-start gap-2">
                                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                      <span>{item}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}

                            {cleanDonts.length > 0 && (
                              <div className="rounded-xl border border-rose-500/30 bg-rose-500/[0.05] p-3 space-y-1.5">
                                <div className="kn-mono text-[10px] font-bold uppercase text-rose-300">
                                  Do Not Do This
                                </div>
                                <ul className="space-y-1.5 text-slate-200">
                                  {cleanDonts.map((item, idx) => (
                                    <li key={idx} className="flex items-start gap-2">
                                      <ShieldAlert className="h-3.5 w-3.5 text-rose-400 shrink-0 mt-0.5" />
                                      <span>{item}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>

                          <div className="rounded-xl border border-amber-400/35 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-100 leading-relaxed space-y-1">
                            <div className="kn-mono text-[10px] font-bold uppercase text-amber-300">
                              Official India Cybercrime Reporting
                            </div>
                            <p>
                              If money was lost or demanded, immediately call{' '}
                              <strong className="kn-mono text-white">1930</strong> or file a complaint at{' '}
                              <span className="kn-mono text-cyan-200">cybercrime.gov.in</span>, and report suspicious numbers/links on{' '}
                              <span className="kn-mono text-cyan-200">Chakshu (sancharsaathi.gov.in)</span>.
                            </p>
                          </div>
                        </>
                      ) : (
                        <div className="space-y-2.5 text-xs">
                          <div className="rounded-xl border border-white/[0.08] bg-[#060911]/75 p-3 space-y-2">
                            <div className="kn-mono text-[10px] font-bold uppercase text-cyan-300">
                              Calm Verification Steps
                            </div>
                            <ul className="space-y-1.5 text-slate-200">
                              {(cleanDos.length > 0
                                ? cleanDos
                                : [
                                    'Open the organization or bank app directly rather than relying solely on forwarded links.',
                                    'Confirm any fee, registration, or account request through an official verified channel.',
                                  ]
                              ).map((item, idx) => (
                                <li key={idx} className="flex items-start gap-2">
                                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                  <span>{item}</span>
                                </li>
                              ))}
                            </ul>
                          </div>

                          {cleanDonts.length > 0 && (
                            <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 space-y-1.5">
                              <div className="kn-mono text-[10px] font-bold uppercase text-slate-300">
                                Good Safety Habits
                              </div>
                              <ul className="space-y-1 text-slate-300">
                                {cleanDonts.map((item, idx) => (
                                  <li key={idx} className="flex items-start gap-2">
                                    <ShieldCheck className="h-3.5 w-3.5 text-cyan-400 shrink-0 mt-0.5" />
                                    <span>{item}</span>
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 4. Clean Footer Action Bar */}
                  <div className="kn-card px-5 py-4 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        onClick={() => onEscalateToCopilot(latestFusion)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-amber-400 to-rose-400 hover:from-amber-300 hover:to-rose-300 px-4 py-2.5 text-xs font-bold text-[#060911] cursor-pointer"
                      >
                        <MessageSquareWarning className="h-3.5 w-3.5" />
                        <span>Send to Recovery / 1930 Draft</span>
                      </button>

                      <button
                        type="button"
                        disabled={savingVault}
                        onClick={() => void handleSaveVault(latestFusion)}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] hover:bg-white/[0.09] disabled:opacity-50 px-4 py-2.5 text-xs font-semibold text-slate-100 cursor-pointer"
                      >
                        <FileLock2 className="h-3.5 w-3.5 text-emerald-300" />
                        <span>
                          {savingVault ? 'Generating SHA-256...' : 'Seal SHA-256'}
                        </span>
                      </button>

                      <button
                        type="button"
                        onClick={handleCopyFusionSummary}
                        className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-cyan-400/30 bg-cyan-500/10 hover:bg-cyan-500/20 px-3.5 py-2.5 text-xs font-semibold text-cyan-200 cursor-pointer"
                      >
                        <Layers className="h-3.5 w-3.5" />
                        <span>{fusionCopied ? 'Summary Copied' : 'Copy Summary'}</span>
                      </button>
                    </div>

                    {savedNotice && (
                      <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs text-emerald-200">
                        {savedNotice}
                      </div>
                    )}
                  </div>
                </>
              );
            })()
          ) : (
            <div className="kn-card p-8 text-center space-y-5">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                <Layers className="h-6 w-6" />
              </div>
              <div className="space-y-1.5 max-w-md mx-auto">
                <h2 className="font-display text-base font-bold text-white">
                  No Scans Run Yet
                </h2>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Run a check in NLP &amp; URL Shield, Voice Guard, or Visual &amp; QR Shield to see your unified risk assessment and clear next steps here.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 max-w-2xl mx-auto text-left">
                <button
                  type="button"
                  onClick={() => onChangeTab('nlp')}
                  className="kn-press-detent rounded-xl border border-white/[0.08] bg-[#060911]/75 hover:border-cyan-400/40 p-3 text-left cursor-pointer"
                >
                  <div className="flex items-center gap-2 text-xs font-bold text-cyan-300">
                    <Link2 className="h-3.5 w-3.5" />
                    <span>NLP &amp; URL Shield</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Scan SMS, job offers, WhatsApp forwards &amp; URLs.
                  </p>
                </button>
                <button
                  type="button"
                  onClick={() => onChangeTab('voice')}
                  className="kn-press-detent rounded-xl border border-white/[0.08] bg-[#060911]/75 hover:border-rose-400/40 p-3 text-left cursor-pointer"
                >
                  <div className="flex items-center gap-2 text-xs font-bold text-rose-300">
                    <Mic className="h-3.5 w-3.5" />
                    <span>Voice Guard</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Check call recordings &amp; live speech for traps.
                  </p>
                </button>
                <button
                  type="button"
                  onClick={() => onChangeTab('vision')}
                  className="kn-press-detent rounded-xl border border-white/[0.08] bg-[#060911]/75 hover:border-amber-400/40 p-3 text-left cursor-pointer"
                >
                  <div className="flex items-center gap-2 text-xs font-bold text-amber-300">
                    <QrCode className="h-3.5 w-3.5" />
                    <span>Visual &amp; QR Shield</span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Inspect payment QRs, posters &amp; screenshots.
                  </p>
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
