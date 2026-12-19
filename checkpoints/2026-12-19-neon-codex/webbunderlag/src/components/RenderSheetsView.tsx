import { useEffect, useState } from 'react';
import { Maximize2, X } from 'lucide-react';
import type { LabDataResponse, RenderSheetEntry } from '../lib/types';
import { formatBytesMiB } from '../lib/labMetrics';

interface RenderSheetsViewProps {
  labData: LabDataResponse;
}

type RenderCategory = 'All' | RenderSheetEntry['category'];

export function RenderSheetsView({ labData }: RenderSheetsViewProps) {
  const [category, setCategory] = useState<RenderCategory>('All');
  const [lightbox, setLightbox] = useState<RenderSheetEntry | null>(null);
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightbox]);

  const sheets =
    category === 'All'
      ? labData.renderSheets
      : labData.renderSheets.filter((s) => s.category === category);

  return (
    <main className="flex-1 overflow-y-auto bg-[#0e1116]">
      <div className="mx-auto max-w-[1200px] px-6 py-8 space-y-8">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div className="space-y-1.5">
            <h1 className="text-2xl font-semibold tracking-tight text-[#f3f5f8] text-balance">
              Blender Review Render Sheets
            </h1>
            <p className="text-sm text-[#9ba5b4] max-w-2xl">
              Multi-angle offline renders generated from Blender 5.3.1 comparing V6 seam weights,
              kit materials, contact morphs, and Male1591 Pareto contact proxies.
            </p>
          </div>

          <div
            className="inline-flex items-center rounded-lg bg-[#161b22] p-1 border border-white/10"
            role="group"
            aria-label="Filter render sheets"
          >
            {(['All', 'V6 Comparison', 'Male1591 Review', 'Contact Close-up'] as RenderCategory[]).map(
              (cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategory(cat)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    category === cat
                      ? 'bg-[#2563eb] text-white'
                      : 'text-[#9ba5b4] hover:text-white'
                  }`}
                >
                  {cat}
                </button>
              ),
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {sheets.map((sheet) => (
            <article
              key={sheet.id}
              className="group overflow-hidden rounded-xl border border-white/10 bg-[#161b22] flex flex-col"
            >
              <button
                type="button"
                onClick={() => setLightbox(sheet)}
                aria-label={`Inspect ${sheet.title} full size`}
                className="relative aspect-[16/10] w-full overflow-hidden bg-[#11151d] p-2.5 text-left focus-visible:outline-2 focus-visible:outline-[#3b82f6]"
              >
                {failedImages[sheet.id] ? (
                  <div className="flex h-full w-full flex-col items-center justify-center gap-1 bg-[#121720] p-6 text-center">
                    <div className="text-sm font-medium text-[#cbd5e1]">{sheet.title}</div>
                    <div className="text-xs text-[#8a94a6]">Render image unavailable</div>
                  </div>
                ) : (
                  <img
                    src={sheet.url}
                    alt={sheet.title}
                    referrerPolicy="no-referrer"
                    onError={() =>
                      setFailedImages((prev) => ({
                        ...prev,
                        [sheet.id]: true,
                      }))
                    }
                    className="h-full w-full object-contain transition-transform duration-200 ease-out group-hover:scale-[1.015]"
                  />
                )}
                <span className="absolute right-3 top-3 inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-[#0e1116]/85 text-[#cbd5e1] opacity-85 group-hover:opacity-100 transition-opacity">
                  <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                </span>
              </button>

              <div className="p-5 space-y-1.5">
                <div className="flex items-center gap-2 text-xs text-[#8a94a6]">
                  <span>{sheet.category}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{formatBytesMiB(sheet.bytes)}</span>
                </div>
                <h2 className="text-base font-semibold text-[#f3f5f8]">{sheet.title}</h2>
                <p className="text-xs leading-relaxed text-[#9ba5b4]">{sheet.subtitle}</p>
              </div>
            </article>
          ))}
        </div>
      </div>

      {/* Full-Resolution Lightbox */}
      {lightbox && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.title}
          className="fixed inset-0 z-50 flex flex-col bg-[#090b0f]/95 p-4 sm:p-6"
        >
          <div className="flex items-center justify-between gap-4 pb-3 border-b border-white/10">
            <div className="min-w-0">
              <div className="text-sm font-semibold text-[#f3f5f8] truncate">{lightbox.title}</div>
              <div className="text-xs text-[#9ba5b4] truncate">{lightbox.subtitle}</div>
            </div>
            <button
              type="button"
              onClick={() => setLightbox(null)}
              aria-label="Close render preview"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-white/15 bg-[#161b22] text-[#f3f5f8] hover:border-white/30 transition-colors shrink-0"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <div className="flex-1 flex items-center justify-center overflow-auto pt-4">
            <img
              src={lightbox.url}
              alt={lightbox.title}
              referrerPolicy="no-referrer"
              className="max-h-full max-w-full object-contain rounded-lg"
            />
          </div>
        </div>
      )}
    </main>
  );
}
