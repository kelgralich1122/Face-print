"use client";

import { useState, useCallback, useRef } from "react";
import UploadPanel from "@/components/UploadPanel";
import PipelinePanel from "@/components/PipelinePanel";
import ResultsGrid from "@/components/ResultsGrid";
import XAIPanel from "@/components/XAIPanel";
import FilterPanel from "@/components/FilterPanel";
import StatsBar from "@/components/StatsBar";
import type { AnalysisResponse, FilterState } from "@/lib/types";

const DEFAULT_FILTERS: FilterState = {
  gender: "all",
  category: "all",
  region: "global",
  top_k: 20,
  min_similarity: 0,
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [filters, setFilters] = useState<FilterState>(DEFAULT_FILTERS);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<"overall" | "face" | "body">("overall");
  const abortRef = useRef<AbortController | null>(null);

  const handleFileSelect = useCallback((f: File) => {
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }, []);

  const handleClear = useCallback(() => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  }, []);

  const runAnalysis = useCallback(async () => {
    if (!file) return;
    setIsAnalyzing(true);
    setError(null);
    setResult(null);

    abortRef.current = new AbortController();

    const formData = new FormData();
    formData.append("file", file);

    const params = new URLSearchParams({
      top_k: String(filters.top_k),
      gender_filter: filters.gender,
      category_filter: filters.category,
      region_filter: filters.region,
      min_similarity: String(filters.min_similarity),
    });

    try {
      const res = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL}/api/analyze?${params}`,
        { method: "POST", body: formData, signal: abortRef.current.signal }
      );

      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || `Server error: ${res.status}`);
      }

      const data: AnalysisResponse = await res.json();
      setResult(data);
    } catch (e: unknown) {
      if (e instanceof Error && e.name !== "AbortError") {
        setError(e.message);
      }
    } finally {
      setIsAnalyzing(false);
    }
  }, [file, filters]);

  const sortedMatches = result
    ? [...result.matches].sort((a, b) => {
        if (sortBy === "face") return b.face_score - a.face_score;
        if (sortBy === "body") return b.body_score - a.body_score;
        return b.similarity_score - a.similarity_score;
      })
    : [];

  return (
    <div className="min-h-screen bg-[#0a0a0f] text-white flex flex-col">
      {/* Header */}
      <header className="flex items-center justify-between px-7 py-4 border-b border-white/[0.07] bg-[#0a0a0f] sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-[#7c6af7] rounded-lg flex items-center justify-center text-base font-bold">◈</div>
          <div>
            <div className="text-[15px] font-semibold tracking-tight">FacePrint</div>
            <div className="text-[11px] text-white/40">Celebrity Lookalike Engine</div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[11px] px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 font-medium">● Live</span>
          <span className="text-[11px] px-2.5 py-1 rounded-full border border-white/10 text-white/40 bg-white/[0.04]">100K+ Figures</span>
          <span className="text-[11px] px-2.5 py-1 rounded-full border border-white/10 text-white/40 bg-white/[0.04]">v2.4.1</span>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Left Panel */}
        <aside className="w-[340px] min-w-[340px] border-r border-white/[0.07] bg-[#111118] flex flex-col overflow-y-auto">
          <UploadPanel
            file={file}
            previewUrl={previewUrl}
            onFileSelect={handleFileSelect}
            onClear={handleClear}
          />
          <PipelinePanel isAnalyzing={isAnalyzing} result={result} />
          <FilterPanel filters={filters} onChange={setFilters} />
          <div className="p-5">
            <button
              onClick={runAnalysis}
              disabled={!file || isAnalyzing}
              className={`w-full py-3.5 rounded-xl font-semibold text-sm transition-all
                ${!file || isAnalyzing
                  ? "bg-white/[0.06] text-white/30 cursor-not-allowed border border-white/10"
                  : "bg-[#7c6af7] text-white hover:opacity-90 hover:-translate-y-px active:scale-[0.99]"
                }`}
            >
              {isAnalyzing ? "Analyzing…" : "Analyze photo"}
            </button>
          </div>
        </aside>

        {/* Main */}
        <main className="flex-1 overflow-y-auto">
          {error && (
            <div className="m-6 p-4 rounded-xl bg-red-500/10 border border-red-500/20 text-red-400 text-sm">
              ⚠ {error}
            </div>
          )}

          {!result && !isAnalyzing && (
            <div className="flex flex-col items-center justify-center h-full text-center p-10">
              <div className="text-5xl mb-5 opacity-20">◈</div>
              <div className="text-[15px] font-medium text-white/50 mb-2">Upload a photo to get started</div>
              <div className="text-sm text-white/30 max-w-[280px]">
                FacePrint runs a 9-stage AI pipeline to find your closest celebrity matches.
              </div>
              <div className="flex flex-wrap gap-2 mt-7 justify-center">
                {["ArcFace", "MediaPipe", "OpenCLIP", "YOLOv11", "FAISS"].map(t => (
                  <span key={t} className="text-[11px] px-2.5 py-1 rounded-full border border-white/10 text-white/30 bg-white/[0.03]">{t}</span>
                ))}
              </div>
            </div>
          )}

          {result && (
            <>
              <div className="sticky top-0 z-10 bg-[#111118]/95 backdrop-blur border-b border-white/[0.07] px-6 py-4 flex items-center justify-between">
                <div>
                  <div className="text-[15px] font-semibold">Top {result.matches.length} Matches</div>
                  <div className="text-[12px] text-white/30 mt-0.5">
                    {result.vectors_searched.toLocaleString()} vectors searched · {result.analysis_time_ms}ms
                  </div>
                </div>
                <select
                  value={sortBy}
                  onChange={e => setSortBy(e.target.value as typeof sortBy)}
                  className="bg-[#16161f] border border-white/10 text-white/60 rounded-lg px-3 py-1.5 text-xs"
                >
                  <option value="overall">Sort: Overall</option>
                  <option value="face">Sort: Face score</option>
                  <option value="body">Sort: Body score</option>
                </select>
              </div>

              <StatsBar result={result} />
              <ResultsGrid matches={sortedMatches} />
              <XAIPanel result={result} />
            </>
          )}
        </main>
      </div>
    </div>
  );
}
