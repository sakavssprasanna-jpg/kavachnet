import React, { useEffect, useRef, useState } from 'react';
import {
  AlertOctagon,
  Camera,
  Layers,
  LayoutDashboard,
  LifeBuoy,
  Link2,
  Menu,
  Mic,
  ShieldCheck,
  Users,
  X,
} from 'lucide-react';
import type { NavView, ScannerTab } from '../types/kavach';

interface LayoutShellProps {
  activeView: NavView;
  scannerTab?: ScannerTab;
  onSelectView: (view: NavView) => void;
  onLaunchScanner?: (tab: ScannerTab) => void;
  onOpenEmergencySos: () => void;
  children: React.ReactNode;
}

interface NavItemConfig {
  id: string;
  label: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
  isActive: boolean;
  onClick: () => void;
}

interface NavGroupConfig {
  title: string;
  items: NavItemConfig[];
}

export const LayoutShell: React.FC<LayoutShellProps> = ({
  activeView,
  scannerTab = 'nlp',
  onSelectView,
  onLaunchScanner,
  onOpenEmergencySos,
  children,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const railRef = useRef<HTMLElement>(null);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  const handleRailMouseMove = (e: React.MouseEvent<HTMLElement>) => {
    const el = railRef.current;
    if (!el) return;
    const clientX = e.clientX;
    const clientY = e.clientY;
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const node = railRef.current;
      if (!node) return;
      const rect = node.getBoundingClientRect();
      node.style.setProperty('--mx', `${clientX - rect.left}px`);
      node.style.setProperty('--my', `${clientY - rect.top}px`);
    });
  };

  const navigateScanner = (tab: ScannerTab) => {
    if (onLaunchScanner) {
      onLaunchScanner(tab);
    } else {
      onSelectView('scanner');
    }
    setMobileMenuOpen(false);
  };

  const navigateView = (view: NavView) => {
    onSelectView(view);
    setMobileMenuOpen(false);
  };

  const navGroups: NavGroupConfig[] = [
    {
      title: 'Overview',
      items: [
        {
          id: 'dashboard',
          label: 'Dashboard',
          subtitle: 'System status & alerts',
          icon: LayoutDashboard,
          isActive: activeView === 'dashboard',
          onClick: () => navigateView('dashboard'),
        },
      ],
    },
    {
      title: 'Threat Shields',
      items: [
        {
          id: 'nlp',
          label: 'NLP & URL Shield',
          subtitle: 'Messages, links & phishing',
          icon: Link2,
          isActive: activeView === 'scanner' && scannerTab === 'nlp',
          onClick: () => navigateScanner('nlp'),
        },
        {
          id: 'voice',
          label: 'Voice Guard',
          subtitle: 'Call audio & live mic',
          icon: Mic,
          isActive: activeView === 'scanner' && scannerTab === 'voice',
          onClick: () => navigateScanner('voice'),
        },
        {
          id: 'vision',
          label: 'Visual & QR Shield',
          subtitle: 'QR audit, OCR & ELA check',
          icon: Camera,
          isActive: activeView === 'scanner' && scannerTab === 'vision',
          onClick: () => navigateScanner('vision'),
        },
        {
          id: 'fusion',
          label: 'Risk Fusion',
          subtitle: 'Unified multi-shield score',
          icon: Layers,
          isActive: activeView === 'scanner' && scannerTab === 'fusion',
          onClick: () => navigateScanner('fusion'),
        },
      ],
    },
    {
      title: 'Response',
      items: [
        {
          id: 'assistant',
          label: 'Recovery',
          subtitle: '1930 case & assistant',
          icon: LifeBuoy,
          isActive: activeView === 'assistant',
          onClick: () => navigateView('assistant'),
        },
        {
          id: 'contacts',
          label: 'Trusted Contacts',
          subtitle: 'SOS guardians & helplines',
          icon: Users,
          isActive: activeView === 'contacts',
          onClick: () => navigateView('contacts'),
        },
      ],
    },
  ];

  const renderSidebarContent = (showCloseButton = false) => (
    <>
      {/* Brand Header */}
      <div className="px-4 py-4 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
        <button
          type="button"
          onClick={() => navigateView('dashboard')}
          className="kn-press-detent flex items-center gap-2.5 text-left group cursor-pointer focus:outline-none min-w-0"
        >
          <div className="relative flex h-9 w-9 items-center justify-center rounded-xl border border-violet-400/40 bg-gradient-to-br from-cyan-500/25 via-violet-500/25 to-fuchsia-500/20 text-cyan-200 shadow-sm shrink-0">
            <span
              className="kn-radar-ring absolute inset-0 rounded-xl border border-violet-400/55 pointer-events-none"
              aria-hidden="true"
            />
            <ShieldCheck className="h-4 w-4 relative z-10 text-cyan-300" />
          </div>
          <div className="leading-tight min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="font-display text-[15px] font-extrabold tracking-tight text-white">
                Kavach
                <span className="kn-headline-gradient">Net</span>
              </span>
              <span className="inline-flex items-center rounded border border-violet-400/30 bg-violet-500/10 px-1.5 py-0.5 kn-mono text-[9px] font-semibold text-violet-200">
                IN
              </span>
            </div>
            <p className="text-[10px] font-medium text-slate-400 tracking-wide truncate">
              AI Cyber Defense
            </p>
          </div>
        </button>

        {showCloseButton && (
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation drawer"
            className="kn-press-detent rounded-lg border border-white/15 bg-white/[0.05] hover:bg-white/[0.1] p-1.5 text-slate-300 hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Grouped Vertical Navigation Links */}
      <nav
        aria-label="Primary Sidebar Navigation"
        className="flex-1 overflow-y-auto px-3 py-4 space-y-5"
      >
        {navGroups.map((group) => (
          <div key={group.title} className="space-y-1.5">
            <div className="px-2.5 kn-mono text-[10px] font-bold uppercase tracking-wider text-slate-500">
              {group.title}
            </div>
            <div className="space-y-1">
              {group.items.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={item.onClick}
                    aria-current={item.isActive ? 'page' : undefined}
                    className={`kn-press-detent relative w-full flex items-center gap-2.5 rounded-xl px-3 py-2 text-left transition cursor-pointer overflow-hidden ${
                      item.isActive
                        ? 'bg-white/[0.08] border border-cyan-400/30 text-white shadow-sm'
                        : 'border border-transparent text-slate-300 hover:text-white hover:bg-white/[0.04]'
                    }`}
                  >
                    {item.isActive && (
                      <span
                        className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-gradient-to-b from-cyan-400 via-violet-400 to-fuchsia-400"
                        aria-hidden="true"
                      />
                    )}
                    <div
                      className={`flex h-7 w-7 items-center justify-center rounded-lg border shrink-0 ${
                        item.isActive
                          ? 'border-cyan-400/40 bg-cyan-500/15 text-cyan-200'
                          : 'border-white/[0.08] bg-white/[0.03] text-slate-400'
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1.5">
                        <span
                          className={`text-xs truncate ${
                            item.isActive ? 'font-bold text-white' : 'font-medium'
                          }`}
                        >
                          {item.label}
                        </span>
                        {item.isActive && (
                          <span
                            className="h-1.5 w-1.5 rounded-full bg-cyan-300 shrink-0"
                            aria-hidden="true"
                          />
                        )}
                      </div>
                      <p className="text-[10px] text-slate-400 truncate mt-0.5">
                        {item.subtitle}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Emergency Section */}
      <div className="px-3 py-3.5 border-t border-white/[0.08] space-y-2.5 shrink-0 bg-[#060911]/70">
        <div className="px-1 kn-mono text-[10px] font-bold uppercase tracking-wider text-rose-300/80">
          Emergency
        </div>
        <button
          type="button"
          onClick={() => {
            setMobileMenuOpen(false);
            onOpenEmergencySos();
          }}
          className="kn-press-detent w-full flex items-center justify-center gap-2 rounded-xl border border-rose-400/45 bg-gradient-to-r from-[#dc2626] via-[#e11d48] to-[#ec4899] hover:from-rose-500 hover:to-pink-500 px-3.5 py-2.5 text-xs font-bold text-white cursor-pointer kn-tabular"
        >
          <span className="h-1.5 w-1.5 rounded-full bg-white shrink-0" />
          <AlertOctagon className="h-3.5 w-3.5 text-white shrink-0" />
          <span>SOS 1930 Helpline</span>
        </button>
        <div className="flex items-center justify-center gap-1.5 kn-mono text-[10px] text-slate-400">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shrink-0" />
          <span>Shield Engine Ready</span>
        </div>
      </div>
    </>
  );

  return (
    <div className="relative min-h-screen bg-[#060911] text-slate-100 flex flex-col lg:flex-row">
      {/* Static GPU-promoted aurora mesh, micro-grid & subtle noise grain */}
      <div className="kn-aurora-bg" aria-hidden="true" />
      <div className="kn-micro-grid" aria-hidden="true" />
      <div className="kn-noise-layer" aria-hidden="true" />

      {/* Desktop Left Vertical Sidebar Rail (~236px sticky full height) */}
      <aside
        ref={railRef}
        onMouseMove={handleRailMouseMove}
        className="hidden lg:flex lg:flex-col w-[236px] shrink-0 sticky top-0 h-screen border-r border-white/[0.09] bg-[#080d19]/95 kn-spotlight-card z-30"
      >
        {renderSidebarContent(false)}
      </aside>

      {/* Mobile Compact Header Bar (< lg) */}
      <header className="lg:hidden sticky top-0 z-40 h-14 px-4 border-b border-white/[0.09] bg-[#080d19]/95 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={() => setMobileMenuOpen(true)}
            aria-expanded={mobileMenuOpen}
            aria-label="Open navigation menu"
            className="kn-press-detent inline-flex items-center justify-center rounded-xl border border-white/15 bg-white/[0.05] hover:bg-white/[0.1] p-2 text-slate-200 hover:text-white cursor-pointer"
          >
            <Menu className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={() => navigateView('dashboard')}
            className="flex items-center gap-2 text-left min-w-0 cursor-pointer"
          >
            <ShieldCheck className="h-4 w-4 text-cyan-300 shrink-0" />
            <span className="font-display text-sm font-extrabold text-white truncate">
              Kavach<span className="kn-headline-gradient">Net</span>
            </span>
          </button>
        </div>

        <button
          type="button"
          onClick={onOpenEmergencySos}
          className="kn-press-detent inline-flex items-center gap-1.5 rounded-xl border border-rose-400/45 bg-gradient-to-r from-[#dc2626] via-[#e11d48] to-[#ec4899] px-3 py-1.5 text-xs font-bold text-white cursor-pointer shrink-0 kn-tabular"
        >
          <AlertOctagon className="h-3.5 w-3.5 text-white" />
          <span>SOS 1930</span>
        </button>
      </header>

      {/* Mobile Slide-Over Sidebar Drawer (< lg) */}
      {mobileMenuOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div
            className="fixed inset-0 bg-slate-950/75 backdrop-blur-sm"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-[264px] max-w-[82vw] h-full bg-[#080d19] border-r border-white/[0.1] flex flex-col shadow-2xl">
            {renderSidebarContent(true)}
          </aside>
        </div>
      )}

      {/* Active View Content */}
      <main className="relative z-10 flex-1 min-w-0 flex flex-col">
        <div className="w-full max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-5 sm:py-7 flex-1">
          {children}
        </div>
      </main>
    </div>
  );
};
