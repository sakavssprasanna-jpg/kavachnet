import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Camera,
  ExternalLink,
  Eye,
  FileLock2,
  Layers,
  LifeBuoy,
  Link2,
  Mic,
  PhoneCall,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { SeverityBadge } from '../components/SeverityBadge';
import { fetchCallMlStats, fetchUrlMatterStats } from '../services/api';
import type {
  CallMlMetrics,
  EvidenceRecord,
  ScannerTab,
  ShieldEngine,
  UrlMatterMetrics,
} from '../types/kavach';

interface DashboardViewProps {
  safetyScore: number;
  engines: ShieldEngine[];
  recentEvidence: EvidenceRecord[];
  onOpenAssistant: () => void;
  onLaunchScanner: (tab: ScannerTab) => void;
  onInspectRecord: (record: EvidenceRecord) => void;
}

/** Zero-re-render rAF-throttled CSS pointer coordinate tracker for spotlight cards. */
function useSpotlightTracker<T extends HTMLElement>() {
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

export const DashboardView: React.FC<DashboardViewProps> = ({
  safetyScore,
  engines,
  recentEvidence,
  onOpenAssistant,
  onLaunchScanner,
  onInspectRecord,
}) => {
  const heroSpotlight = useSpotlightTracker<HTMLElement>();
  const [urlMatterStats, setUrlMatterStats] = useState<UrlMatterMetrics | null>(
    null
  );
  const [callMlStats, setCallMlStats] = useState<CallMlMetrics | null>(null);

  useEffect(() => {
    let active = true;
    void Promise.all([fetchUrlMatterStats(), fetchCallMlStats()]).then(
      ([urlStats, callStats]) => {
        if (!active) return;
        if (urlStats) setUrlMatterStats(urlStats);
        if (callStats) setCallMlStats(callStats);
      }
    );
    return () => {
      active = false;
    };
  }, []);

  const totalScans = recentEvidence.length;
  const highRiskDetections = recentEvidence.filter(
    (item) =>
      item.verdict === 'CRITICAL SCAM' || item.verdict === 'SUSPICIOUS'
  ).length;
  const latestScan = recentEvidence[0] || null;
  const liveTrainedSamples =
    (urlMatterStats?.total_samples ?? 0) + (callMlStats?.total_samples ?? 0);
  const hasLiveMlCounts = Boolean(urlMatterStats || callMlStats);

  const getModalityPillClass = (modality: EvidenceRecord['sourceModality']) => {
    if (modality === 'Voice Guard') {
      return 'border-violet-400/30 bg-violet-500/10 text-violet-200';
    }
    if (modality === 'Visual & QR Shield') {
      return 'border-amber-400/30 bg-amber-500/10 text-amber-200';
    }
    if (modality === 'Live Co-Pilot') {
      return 'border-rose-400/30 bg-rose-500/10 text-rose-200';
    }
    return 'border-cyan-400/30 bg-cyan-500/10 text-cyan-200';
  };

  const shieldStatusRows: Array<{
    id: ScannerTab;
    name: string;
    icon: React.ComponentType<{ className?: string }>;
    accent: string;
    meta: string;
    readyText: string;
  }> = [
    {
      id: 'nlp',
      name: 'NLP & URL',
      icon: Link2,
      accent: 'text-emerald-300 border-emerald-400/30 bg-emerald-500/10',
      meta: urlMatterStats
        ? `${(urlMatterStats.accuracy * 100).toFixed(1)}% Acc • ${urlMatterStats.total_samples} samples`
        : engines.find((e) => e.id === 'nlp')?.subtitle || 'Text & URL classifier',
      readyText: 'Active',
    },
    {
      id: 'voice',
      name: 'Voice Guard',
      icon: Mic,
      accent: 'text-violet-300 border-violet-400/30 bg-violet-500/10',
      meta: callMlStats
        ? `${(callMlStats.accuracy * 100).toFixed(1)}% Acc • ${callMlStats.total_samples} calls`
        : engines.find((e) => e.id === 'voice')?.subtitle || 'Multilingual call ML',
      readyText: 'Active',
    },
    {
      id: 'vision',
      name: 'Visual & QR',
      icon: Camera,
      accent: 'text-amber-300 border-amber-400/30 bg-amber-500/10',
      meta:
        engines.find((e) => e.id === 'vision')?.subtitle ||
        'QR audit, OCR & ELA check',
      readyText: 'Active',
    },
    {
      id: 'fusion',
      name: 'Risk Fusion',
      icon: Layers,
      accent: 'text-cyan-300 border-cyan-400/30 bg-cyan-500/10',
      meta: `Multi-shield scoring • Baseline ${safetyScore}/100`,
      readyText: 'Ready',
    },
  ];

  return (
    <div className="space-y-5">
      {/* 1. Executive Hero Header */}
      <section
        ref={heroSpotlight.ref}
        onMouseMove={heroSpotlight.onMouseMove}
        className="kn-card kn-prism-frame kn-spotlight-card overflow-hidden px-5 py-5 sm:px-6 sm:py-6"
      >
        <div
          className="kn-prismatic-top-line absolute inset-x-0 top-0 h-[2px] pointer-events-none"
          aria-hidden="true"
        />

        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-2 min-w-0">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="font-display text-xl sm:text-2xl font-extrabold tracking-tight text-white">
                KavachNet Command Center
              </h1>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 kn-mono text-[10px] font-bold uppercase tracking-wider text-emerald-200">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                <span>Shield Engine Ready</span>
              </span>
            </div>
            <p className="text-xs sm:text-sm text-slate-300">
              Real-time multi-modal threat monitoring &amp; incident response
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => onLaunchScanner('nlp')}
              className="kn-press-detent inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-400 via-sky-400 to-indigo-400 hover:from-cyan-300 hover:to-indigo-300 px-4 py-2.5 text-xs font-bold text-[#060911] cursor-pointer"
            >
              <ScanSearch className="h-3.5 w-3.5" />
              <span>New Threat Scan</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={() => onOpenAssistant()}
              className="kn-press-detent inline-flex items-center gap-2 rounded-xl border border-rose-400/35 bg-rose-500/15 hover:bg-rose-500/25 px-4 py-2.5 text-xs font-semibold text-rose-100 cursor-pointer"
            >
              <LifeBuoy className="h-3.5 w-3.5 text-rose-300" />
              <span>Open Recovery (1930)</span>
            </button>
          </div>
        </div>
      </section>

      {/* 2. 4-Column KPI Metric Strip (2x2 on tablet/mobile) */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div className="kn-card p-4 space-y-1.5 border border-white/[0.09]">
          <div className="flex items-center justify-between gap-2">
            <span className="kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Total Scans
            </span>
            <Activity className="h-3.5 w-3.5 text-cyan-300 shrink-0" />
          </div>
          <div className="kn-mono text-2xl font-extrabold text-white kn-tabular">
            {totalScans}
          </div>
          <p className="text-[11px] text-slate-400 truncate">
            {totalScans > 0 ? 'Logged threat inspections' : 'No scans yet'}
          </p>
        </div>

        <div className="kn-card p-4 space-y-1.5 border border-white/[0.09]">
          <div className="flex items-center justify-between gap-2">
            <span className="kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              High-Risk Detections
            </span>
            <ShieldAlert className="h-3.5 w-3.5 text-rose-300 shrink-0" />
          </div>
          <div className="kn-mono text-2xl font-extrabold text-rose-300 kn-tabular">
            {highRiskDetections}
          </div>
          <p className="text-[11px] text-slate-400 truncate">
            {highRiskDetections > 0
              ? 'CRITICAL / SUSPICIOUS alerts'
              : 'Zero high-risk alerts'}
          </p>
        </div>

        <div className="kn-card p-4 space-y-1.5 border border-white/[0.09]">
          <div className="flex items-center justify-between gap-2">
            <span className="kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Latest Fusion Score
            </span>
            {latestScan ? (
              <SeverityBadge verdict={latestScan.verdict} size="sm" />
            ) : (
              <Layers className="h-3.5 w-3.5 text-slate-400 shrink-0" />
            )}
          </div>
          <div className="kn-mono text-2xl font-extrabold text-white kn-tabular">
            {latestScan ? `${latestScan.riskScore}/100` : 'No scans yet'}
          </div>
          <p className="text-[11px] text-slate-400 truncate">
            {latestScan ? latestScan.sourceModality : 'Run a shield scan'}
          </p>
        </div>

        <div className="kn-card p-4 space-y-1.5 border border-white/[0.09]">
          <div className="flex items-center justify-between gap-2">
            <span className="kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Evidence / Trained
            </span>
            <FileLock2 className="h-3.5 w-3.5 text-emerald-300 shrink-0" />
          </div>
          <div className="kn-mono text-2xl font-extrabold text-emerald-300 kn-tabular">
            {hasLiveMlCounts ? liveTrainedSamples : totalScans}
          </div>
          <p className="text-[11px] text-slate-400 truncate">
            {hasLiveMlCounts
              ? `${totalScans} SHA-256 sealed • ${liveTrainedSamples} ML samples`
              : `${totalScans} SHA-256 sealed`}
          </p>
        </div>
      </section>

      {/* 3. Main Two-Column Content Grid (~65% / ~35%) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* Left Card — Recent Threat Activity */}
        <section className="lg:col-span-8 kn-card overflow-hidden border border-white/[0.09]">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 border-b border-white/[0.08]">
            <div className="flex items-center gap-2.5">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/30 bg-cyan-500/10">
                <ShieldCheck className="h-3.5 w-3.5 text-cyan-300" />
              </span>
              <div>
                <h2 className="font-display text-sm font-bold text-white">
                  Recent Threat Activity
                </h2>
                <p className="text-[11px] text-slate-400">
                  Latest sealed multi-modal scans and 1930 escalation records
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onLaunchScanner('fusion')}
              className="kn-press-detent inline-flex items-center gap-1 text-xs font-semibold text-cyan-300 hover:text-white cursor-pointer"
            >
              <span>View Risk Fusion</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {recentEvidence.length > 0 ? (
            <div className="divide-y divide-white/[0.06]">
              {/* Column Header (Desktop) */}
              <div className="hidden md:grid md:grid-cols-12 gap-3 px-5 py-2.5 bg-[#060911]/60 kn-mono text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                <div className="col-span-3">Modality</div>
                <div className="col-span-5">Input Preview</div>
                <div className="col-span-1 text-right">Score</div>
                <div className="col-span-2">Verdict</div>
                <div className="col-span-1 text-right">View</div>
              </div>

              {recentEvidence.slice(0, 6).map((item) => (
                <div
                  key={item.id}
                  className="px-5 py-3.5 grid grid-cols-1 md:grid-cols-12 gap-3 items-center hover:bg-white/[0.02] transition-colors"
                >
                  <div className="md:col-span-3 flex flex-wrap items-center gap-1.5 min-w-0">
                    <span
                      className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold truncate ${getModalityPillClass(
                        item.sourceModality
                      )}`}
                    >
                      {item.sourceModality}
                    </span>
                    <span className="kn-mono text-[10px] text-slate-500 truncate">
                      {item.id}
                    </span>
                  </div>

                  <div className="md:col-span-5 min-w-0">
                    <div className="text-xs font-semibold text-white truncate">
                      {item.threatCategory}
                    </div>
                    <p className="text-[11px] text-slate-400 truncate mt-0.5">
                      {item.summary}
                    </p>
                  </div>

                  <div className="md:col-span-1 flex items-center justify-between md:justify-end gap-2">
                    <span className="md:hidden text-[10px] kn-mono uppercase text-slate-500">
                      Score
                    </span>
                    <span className="kn-mono text-xs font-bold text-white kn-tabular">
                      {item.riskScore}/100
                    </span>
                  </div>

                  <div className="md:col-span-2 flex items-center gap-1.5">
                    <SeverityBadge verdict={item.verdict} size="sm" />
                  </div>

                  <div className="md:col-span-1 flex md:justify-end">
                    <button
                      type="button"
                      onClick={() => onInspectRecord(item)}
                      className="kn-press-detent inline-flex items-center gap-1 rounded-lg border border-white/15 bg-white/[0.04] hover:border-cyan-400/45 hover:bg-white/[0.08] px-2.5 py-1 text-[11px] font-semibold text-slate-200 cursor-pointer"
                    >
                      <Eye className="h-3 w-3 text-cyan-300" />
                      <span className="md:hidden">Inspect</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-12 px-5 text-center space-y-3">
              <ScanSearch className="h-8 w-8 text-cyan-400/50 mx-auto" />
              <div className="space-y-1">
                <p className="text-xs font-semibold text-white">No scans yet</p>
                <p className="text-[11px] text-slate-400">
                  Run a scan in NLP &amp; URL, Voice Guard, or Visual &amp; QR Shield to log activity here.
                </p>
              </div>
              <button
                type="button"
                onClick={() => onLaunchScanner('nlp')}
                className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl bg-cyan-500/15 border border-cyan-400/35 hover:bg-cyan-500/25 px-3.5 py-1.5 text-xs font-semibold text-cyan-200 cursor-pointer"
              >
                <ScanSearch className="h-3.5 w-3.5" />
                <span>Start First Scan</span>
              </button>
            </div>
          )}
        </section>

        {/* Right Column — Shield Engine Status & Emergency Access */}
        <aside className="lg:col-span-4 space-y-4">
          {/* Shield Engine Status */}
          <section className="kn-card p-4 sm:p-5 space-y-3 border border-white/[0.09]">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-sm font-bold text-white">
                Shield Engine Status
              </h2>
              <span className="kn-mono text-[10px] text-emerald-300">
                4 / 4 Online
              </span>
            </div>

            <div className="space-y-2">
              {shieldStatusRows.map((shield) => {
                const Icon = shield.icon;
                return (
                  <button
                    key={shield.id}
                    type="button"
                    onClick={() => onLaunchScanner(shield.id)}
                    className="kn-press-detent w-full flex items-center justify-between gap-2.5 rounded-xl border border-white/[0.08] bg-[#060911]/75 hover:border-white/20 px-3 py-2.5 text-left cursor-pointer"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className={`flex h-7 w-7 items-center justify-center rounded-lg border shrink-0 ${shield.accent}`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                      </span>
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-white truncate">
                          {shield.name}
                        </div>
                        <div className="kn-mono text-[10px] text-slate-400 truncate">
                          {shield.meta}
                        </div>
                      </div>
                    </div>

                    <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2 py-0.5 kn-mono text-[10px] font-semibold text-emerald-200 shrink-0">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                      <span>{shield.readyText}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Compact Emergency Access Card */}
          <section className="kn-card p-4 sm:p-5 space-y-3 border border-rose-500/30 bg-gradient-to-br from-rose-500/[0.07] via-[#0b1222] to-[#060911]">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-rose-300 shrink-0" />
                <h2 className="font-display text-sm font-bold text-white">
                  Emergency Cyber Access
                </h2>
              </div>
              <span className="kn-mono text-[10px] font-bold text-rose-200">
                India 24×7
              </span>
            </div>

            <p className="text-[11px] text-slate-300 leading-relaxed">
              Lost money via UPI, QR, or fake call? Report immediately to preserve the fraud trail.
            </p>

            <div className="grid grid-cols-1 gap-2">
              <a
                href="tel:1930"
                className="kn-press-detent flex items-center justify-between gap-2 rounded-xl border border-rose-400/40 bg-rose-500/15 hover:bg-rose-500/25 px-3 py-2 text-xs font-bold text-rose-100"
              >
                <span className="inline-flex items-center gap-2">
                  <PhoneCall className="h-3.5 w-3.5 text-rose-300" />
                  <span>Helpline 1930</span>
                </span>
                <span className="kn-mono text-[10px] text-rose-200">Call</span>
              </a>

              <a
                href="https://cybercrime.gov.in"
                target="_blank"
                rel="noopener noreferrer"
                className="kn-press-detent flex items-center justify-between gap-2 rounded-xl border border-cyan-400/30 bg-cyan-500/10 hover:bg-cyan-500/20 px-3 py-2 text-xs font-semibold text-cyan-100"
              >
                <span>cybercrime.gov.in (NCRP)</span>
                <ExternalLink className="h-3 w-3 text-cyan-300" />
              </a>

              <a
                href="https://sancharsaathi.gov.in"
                target="_blank"
                rel="noopener noreferrer"
                className="kn-press-detent flex items-center justify-between gap-2 rounded-xl border border-emerald-400/30 bg-emerald-500/10 hover:bg-emerald-500/20 px-3 py-2 text-xs font-semibold text-emerald-100"
              >
                <span>Chakshu (sancharsaathi.gov.in)</span>
                <ExternalLink className="h-3 w-3 text-emerald-300" />
              </a>
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
};
