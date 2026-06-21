"use client";
import { useEffect, useState } from "react";
import type { AnalysisResponse, PipelineTiming } from "@/lib/types";

const STEPS = [
  { name: "Person detection (YOLOv11)", key: "person_detection_ms" },
  { name: "Face detection & alignment", key: "face_detection_ms" },
  { name: "Facial embedding (ArcFace)", key: "face_embedding_ms" },
  { name: "Body landmarks (MediaPipe)", key: "body_landmark_ms" },
  { name: "Full-image embed (CLIP)", key: "clip_embedding_ms" },
  { name: "Feature vector assembly", key: "feature_assembly_ms" },
  { name: "FAISS vector search", key: "vector_search_ms" },
  { name: "Weighted scoring", key: "scoring_ms" },
  { name: "Result generation", key: null },
];

interface Props { isAnalyzing: boolean; result: AnalysisResponse | null; }

export default function PipelinePanel({ isAnalyzing, result }: Props) {
  const [activeStep, setActiveStep] = useState(-1);

  useEffect(() => {
    if (!isAnalyzing) { setActiveStep(-1); return; }
    let i = 0;
    const tick = () => {
      setActiveStep(i);
      i++;
      if (i < STEPS.length) setTimeout(tick, 200 + Math.random() * 250);
    };
    tick();
  }, [isAnalyzing]);

  if (!isAnalyzing && !result) return null;

  const timing = result?.timing;
  const progress = result ? 100 : ((activeStep + 1) / STEPS.length) * 90;

  return (
    <div className="p-5 border-b border-white/[0.07]">
      <div className="text-[11px] font-semibold uppercase tracking-widest text-white/25 mb-3">AI pipeline</div>
      <div className="space-y-0">
        {STEPS.map((step, i) => {
          const done = result != null || i < activeStep;
          const active = !result && i === activeStep;
          const tkey = step.key as keyof PipelineTiming;
          const ms = timing && tkey ? (timing[tkey] as number) : null;
          return (
            <div key={i} className="flex items-center gap-2.5 py-1.5 border-b border-white/[0.04] last:border-0">
              <div className={`w-5 h-5 rounded-full flex items-center justify-center text-[9px] font-bold flex-shrink-0
                ${done ? "bg-emerald-500/15 text-emerald-400" : active ? "bg-[#7c6af7]/15 text-[#7c6af7]" : "bg-white/[0.04] text-white/20"}`}>
                {done ? "✓" : i + 1}
              </div>
              <span className={`text-[11px] flex-1 ${done ? "text-white/70" : active ? "text-white/50" : "text-white/20"}`}>
                {step.name}
              </span>
              {ms != null && <span className="text-[10px] text-white/25">{ms.toFixed(0)}ms</span>}
              {active && <span className="text-[10px] text-[#7c6af7] animate-pulse">…</span>}
            </div>
          );
        })}
      </div>
      <div className="mt-3 h-0.5 bg-white/[0.06] rounded-full overflow-hidden">
        <div className="h-full bg-[#7c6af7] rounded-full transition-all duration-300" style={{ width: `${progress}%` }} />
      </div>
    </div>
  );
}
