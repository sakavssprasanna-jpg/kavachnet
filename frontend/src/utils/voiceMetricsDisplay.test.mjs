import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { buildVoiceConfidenceDisplay } from './voiceMetricsDisplay.ts';

describe('buildVoiceConfidenceDisplay', () => {
  it('displays Raw Model Score 91.9% for 0.9187 and Calibrated Fake Prob 16% for 0.16 with OOD note', () => {
    const note =
      'Protective safety-warning context verified; raw TF-IDF model_confidence reflects out-of-distribution non-Latin script rather than calibrated scam confidence.';
    const res = buildVoiceConfidenceDisplay(0.16, 0.9187, note);

    assert.equal(res.fakeProbLabel, 'Calibrated Fake Prob');
    assert.equal(res.fakeProbPct, 16);
    assert.equal(res.rawModelLabel, 'Raw Model Score');
    assert.equal(res.rawModelScorePct, 91.9);
    assert.equal(res.rawModelSubtext, 'Uncalibrated TF-IDF (OOD)');
    assert.equal(res.calibrationNote, note);
    assert.equal(res.isOutOfDistributionNote, true);
  });

  it('omits calibrationNote when null, undefined, or blank', () => {
    const resNull = buildVoiceConfidenceDisplay(0.16, 0.8145, null);
    assert.equal(resNull.calibrationNote, null);
    assert.equal(resNull.isOutOfDistributionNote, false);
    assert.equal(resNull.rawModelSubtext, 'Uncalibrated TF-IDF');

    const resBlank = buildVoiceConfidenceDisplay(0.16, 0.8145, '   ');
    assert.equal(resBlank.calibrationNote, null);
  });

  it('handles null probabilities cleanly without NaN', () => {
    const res = buildVoiceConfidenceDisplay(null, null, null);
    assert.equal(res.fakeProbPct, null);
    assert.equal(res.rawModelScorePct, null);
  });
});
