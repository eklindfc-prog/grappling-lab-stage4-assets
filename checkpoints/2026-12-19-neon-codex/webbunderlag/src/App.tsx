import { useEffect, useState, useCallback } from 'react';
import type {
  CandidateId,
  ClipId,
  LabDataResponse,
  Male1591VariantId,
} from './lib/types';
import { Viewport3D, type DatasetMode } from './components/Viewport3D';
import { QualityGatesView } from './components/QualityGatesView';
import { ContactAnalysisView } from './components/ContactAnalysisView';
import { RenderSheetsView } from './components/RenderSheetsView';

type AppView = 'viewport' | 'gates' | 'contact' | 'renders';

export function App() {
  const [view, setView] = useState<AppView>('viewport');
  const [labData, setLabData] = useState<LabDataResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Shared 3D inspection state
  const [datasetMode, setDatasetMode] = useState<DatasetMode>('v6');
  const [candidateId, setCandidateId] = useState<CandidateId>('exp_j10');
  const [clipId, setClipId] = useState<ClipId>('4626');
  const [maleVariantId, setMaleVariantId] = useState<Male1591VariantId>('pareto_blue');
  const [frame, setFrame] = useState<number>(19);
  const [resetSignal, setResetSignal] = useState<number>(0);

  const fetchLabData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetch('/api/lab-data');
      if (!response.ok) {
        throw new Error(`Server returned status ${response.status}`);
      }
      const data = (await response.json()) as LabDataResponse;
      setLabData(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch lab reports.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchLabData();
  }, [fetchLabData]);

  const handleJumpToFrame = useCallback(
    (targetClip: ClipId, targetFrame: number, targetCandidate: CandidateId = 'exp_j10') => {
      setDatasetMode('v6');
      setCandidateId(targetCandidate);
      setClipId(targetClip);
      setFrame(targetFrame);
      setView('viewport');
    },
    [],
  );

  const handleInspectCandidate = useCallback((targetCandidate: CandidateId) => {
    setDatasetMode('v6');
    setCandidateId(targetCandidate);
    setView('viewport');
  }, []);

  return (
    <div className="flex h-full min-h-screen flex-col bg-[#0e1116] text-[#f3f5f8]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-2 sm:gap-6 border-b border-white/10 bg-[#12161e] px-2.5 sm:px-6">
        {/* Zone 1: Single-line wordmark */}
        <button
          type="button"
          onClick={() => setView('viewport')}
          aria-label="Grappling Lab 3D"
          className="inline-flex min-h-[44px] min-w-[44px] items-center rounded-md px-1 text-sm sm:text-base font-semibold tracking-tight text-[#f3f5f8] hover:text-white transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#3b82f6] focus-visible:outline-offset-2"
        >
          <span className="sm:hidden">Grappling Lab</span>
          <span className="hidden sm:inline">Grappling Lab 3D</span>
        </button>

        {/* Zone 2: 4 concise single-line navigation links */}
        <nav
          aria-label="Primary workspace views"
          className="flex items-center gap-0.5 sm:gap-4 text-xs sm:text-sm font-medium"
        >
          {(
            [
              ['viewport', '3D Viewport', '3D'],
              ['gates', 'Quality Gates', 'Gates'],
              ['contact', 'Contact Analysis', 'Contact'],
              ['renders', 'Render Sheets', 'Sheets'],
            ] as Array<[AppView, string, string]>
          ).map(([id, label, shortLabel]) => (
            <button
              key={id}
              type="button"
              onClick={() => setView(id)}
              aria-label={label}
              aria-current={view === id ? 'page' : undefined}
              className={`relative inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-md px-1.5 sm:px-2 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#3b82f6] focus-visible:outline-offset-2 ${
                view === id
                  ? 'text-[#f3f5f8] after:absolute after:inset-x-1 after:-bottom-[6px] after:h-[2px] after:bg-[#3b82f6]'
                  : 'text-[#9ba5b4] hover:text-[#f3f5f8]'
              }`}
            >
              <span className="sm:hidden">{shortLabel}</span>
              <span className="hidden sm:inline">{label}</span>
            </button>
          ))}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="hidden sm:flex items-center shrink-0">
          {view === 'viewport' ? (
            <button
              type="button"
              onClick={() => setResetSignal((n) => n + 1)}
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg bg-[#2563eb] px-3.5 text-xs font-medium text-white hover:bg-[#1d4ed8] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#3b82f6] focus-visible:outline-offset-2"
            >
              Reset Camera
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setView('viewport')}
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg bg-[#2563eb] px-3.5 text-xs font-medium text-white hover:bg-[#1d4ed8] transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#3b82f6] focus-visible:outline-offset-2"
            >
              Open 3D Viewport
            </button>
          )}
        </div>
      </header>

      {/* Main Content */}
      {loading && (
        <main className="flex flex-1 items-center justify-center p-8">
          <div className="text-sm text-[#9ba5b4]">Loading Stage 4 lab datasets...</div>
        </main>
      )}

      {!loading && error && (
        <main className="flex flex-1 items-center justify-center p-8">
          <div className="max-w-md rounded-xl border border-rose-500/30 bg-[#161b22] p-6 text-center space-y-3">
            <h1 className="text-base font-semibold text-[#f3f5f8]">Failed to load lab data</h1>
            <p className="text-sm text-[#9ba5b4]">{error}</p>
            <button
              type="button"
              onClick={() => void fetchLabData()}
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-lg bg-[#2563eb] px-4 text-xs font-medium text-white hover:bg-[#1d4ed8] transition-colors focus-visible:outline-2 focus-visible:outline-[#3b82f6] focus-visible:outline-offset-2"
            >
              Retry
            </button>
          </div>
        </main>
      )}

      {!loading && !error && labData && (
        <>
          {view === 'viewport' && (
            <Viewport3D
              labData={labData}
              datasetMode={datasetMode}
              onDatasetModeChange={setDatasetMode}
              candidateId={candidateId}
              onCandidateChange={setCandidateId}
              clipId={clipId}
              onClipChange={setClipId}
              maleVariantId={maleVariantId}
              onMaleVariantChange={setMaleVariantId}
              frame={frame}
              onFrameChange={setFrame}
              resetSignal={resetSignal}
            />
          )}

          {view === 'gates' && (
            <QualityGatesView labData={labData} onInspectCandidate={handleInspectCandidate} />
          )}

          {view === 'contact' && (
            <ContactAnalysisView
              labData={labData}
              initialClip={clipId}
              onJumpToFrame={handleJumpToFrame}
            />
          )}

          {view === 'renders' && <RenderSheetsView labData={labData} />}
        </>
      )}
    </div>
  );
}

export default App;
