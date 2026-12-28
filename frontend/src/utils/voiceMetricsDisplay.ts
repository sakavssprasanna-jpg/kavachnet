export interface VoiceConfidenceDisplay {
  fakeProbPct: number | null;
  rawModelScorePct: number | null;
  fakeProbLabel: string;
  rawModelLabel: string;
  rawModelSubtext: string;
  calibrationNote: string | null;
  isOutOfDistributionNote: boolean;
}

export function formatVoicePct(value?: number | null): number | null {
  if (value === undefined || value === null || Number.isNaN(value)) {
    return null;
  }
  return Math.round(value * 1000) / 10;
}

export function buildVoiceConfidenceDisplay(
  mlFakeProbability?: number | null,
  modelConfidence?: number | null,
  calibrationNote?: string | null,
): VoiceConfidenceDisplay {
  const cleanNote = (calibrationNote || '').trim() || null;
  const isOutOfDistributionNote = Boolean(
    cleanNote && /out-of-distribution|non-latin/i.test(cleanNote),
  );

  return {
    fakeProbPct: formatVoicePct(mlFakeProbability),
    rawModelScorePct: formatVoicePct(modelConfidence),
    fakeProbLabel: 'Calibrated Fake Prob',
    rawModelLabel: 'Raw Model Score',
    rawModelSubtext: isOutOfDistributionNote
      ? 'Uncalibrated TF-IDF (OOD)'
      : 'Uncalibrated TF-IDF',
    calibrationNote: cleanNote,
    isOutOfDistributionNote,
  };
}
