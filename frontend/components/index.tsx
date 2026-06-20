"use client";
import type { FilterState, AnalysisResponse } from "@/lib/types";

// ── FilterPanel ───────────────────────────────────────────────────────────────

interface FilterProps { filters: FilterState; onChange: (f: FilterState) => void; }

function Chip({ label, active, onClick }: { label: string; active: boolean; onClick: () => void }) {
  return (
    <button onClick={onClick}
      className={`text-[11px] font-medium px-2.5 py-1 rounded-full border transition-all
        ${active ? "border-[#7c6af7]/50 text-[#7c6af7] bg-[#7c6af7]/10" : "border-white/10 text-white/35 bg-white/[0.03] hover:border-white/20"}`}>
      {label}
    </button>
  );
}

export function FilterPanel({ filters, onChange }: FilterProps) {
  const set = (k: keyof FilterState, v: string | number) =>
    onChange({ ...filters, [k]: v });

  return (
    <div className="p-5 border-b border-white/[0.07]">
      <div className="text-[11px] font-semibold uppercase tracking-widest text-white/25 mb-4">Filters</div>

      <div className="mb-4">
        <div className="text-[11px] text-white/25 mb-2">Gender</div>
        <div className="flex flex-wrap gap-1.5">
          {["all","female","male","non-binary"].map(v => (
            <Chip key={v} label={v === "all" ? "All" : v.charAt(0).toUpperCase() + v.slice(1)}
              active={filters.gender === v} onClick={() => set("gender", v)} />
          ))}
        </div>
      </div>

      <div className="mb-4">
        <div className="text-[11px] text-white/25 mb-2">Category</div>
        <div className="flex flex-wrap gap-1.5">
          {["all","actor","athlete","model","musician","influencer"].map(v => (
            <Chip key={v} label={v === "all" ? "All" : v.charAt(0).toUpperCase() + v.slice(1)}
              active={filters.category === v} onClick={() => set("category", v)} />
          ))}
        </div>
      </div>

      <div className="mb-4">
        <div className="text-[11px] text-white/25 mb-2">Region</div>
        <div className="flex flex-wrap gap-1.5">
          {[
            ["global","Global"],["north_america","N. America"],["europe","Europe"],
            ["asia","Asia"],["africa","Africa"],["latin_america","Latin America"],
          ].map(([v, label]) => (
            <Chip key={v} label={label} active={filters.region === v} onClick={() => set("region", v)} />
          ))}
        </div>
      </div>

      <div>
        <div className="flex justify-between mb-1.5">
          <span className="text-[11px] text-white/25">Results</span>
          <span className="text-[11px] text-white/40">{filters.top_k}</span>
        </div>
        <input type="range" min={5} max={100} step={5} value={filters.top_k}
          onChange={e => set("top_k", Number(e.target.value))}
          className="w-full accent-[#7c6af7]" />
      </div>
    </div>
  );
}

// ── StatsBar ──────────────────────────────────────────────────────────────────

export function StatsBar({ result }: { result: AnalysisResponse }) {
  const topScore = result.matches[0]?.similarity_score ?? 0;
  const avgScore = result.matches.length
    ? result.matches.reduce((a, m) => a + m.similarity_score, 0) / result.matches.length
    : 0;

  return (
    <div className="grid grid-cols-4 gap-3 px-6 py-4 border-b border-white/[0.07]">
      {[
        { label: "Top match", val: `${topScore.toFixed(1)}%`, color: "#7c6af7" },
        { label: "Avg similarity", val: `${avgScore.toFixed(1)}%`, color: "white" },
        { label: "Figures searched", val: "100K+", color: "#2dd4a0" },
        { label: "Pipeline", val: `${result.analysis_time_ms}ms`, color: "white" },
      ].map(s => (
        <div key={s.label} className="bg-white/[0.03] rounded-xl px-3 py-2.5 border border-white/[0.05]">
          <div className="text-[10px] text-white/25 uppercase tracking-wider mb-1">{s.label}</div>
          <div className="text-[16px] font-semibold" style={{ color: s.color }}>{s.val}</div>
        </div>
      ))}
    </div>
  );
}

// ── XAIPanel ──────────────────────────────────────────────────────────────────

function FeatureBar({ label, val, color }: { label: string; val: number; color: string }) {
  return (
    <div className="flex items-center gap-3 mb-2">
      <span className="text-[11px] text-white/40 w-44 flex-shrink-0">{label}</span>
      <div className="flex-1 h-1 bg-white/[0.06] rounded-full overflow-hidden">
        <div className="h-full rounded-full" style={{ width: `${Math.min(val, 100)}%`, background: color }} />
      </div>
      <span className="text-[11px] text-white/30 w-9 text-right">{val.toFixed(0)}%</span>
    </div>
  );
}

export function XAIPanel({ result }: { result: AnalysisResponse }) {
  const top = result.matches[0];
  if (!top) return null;

  const initials = top.name.split(" ").map(w => w[0]).join("").slice(0, 2);

  return (
    <div className="px-6 pb-8">
      {/* Feature breakdown */}
      <div className="bg-[#111118] border border-white/[0.07] rounded-2xl p-5 mb-4">
        <div className="text-[11px] font-semibold uppercase tracking-widest text-white/25 mb-4">
          Explainable AI — Feature analysis
        </div>
        {Object.entries(top.face_features).map(([k, v]) => (
          <FeatureBar key={k} label={k.replace(/_/g," ")} val={v} color="#7c6af7" />
        ))}
        {Object.entries(top.body_features).map(([k, v]) => (
          <FeatureBar key={k} label={k.replace(/_/g," ")} val={v} color="#2dd4a0" />
        ))}
        <FeatureBar label="hair similarity" val={top.hair_score} color="#f06b5a" />
        <FeatureBar label="style similarity" val={top.style_score} color="#e8b84b" />
      </div>

      {/* Side-by-side compare */}
      <div className="bg-[#111118] border border-white/[0.07] rounded-2xl p-5">
        <div className="text-[11px] font-semibold uppercase tracking-widest text-white/25 mb-4">
          Side-by-side comparison — #1 match
        </div>
        <div className="grid grid-cols-2 gap-4">
          {[
            { label: "You", name: "Uploaded photo", sub: "Reference image", icon: "🧑", color: "#888" },
            { label: `Best match · ${top.similarity_score.toFixed(1)}%`, name: top.name, sub: `${top.category} · ${top.nationality}`, icon: initials, color: "#7c6af7" },
          ].map((c, i) => (
            <div key={i} className="border border-white/[0.07] rounded-xl overflow-hidden">
              <div className="h-28 flex items-center justify-center text-3xl font-bold"
                style={{ background: `${c.color}15`, color: c.color }}>
                {c.icon}
              </div>
              <div className="p-3">
                <div className="text-[10px] text-white/25 uppercase tracking-wider mb-0.5">{c.label}</div>
                <div className="text-[13px] font-semibold">{c.name}</div>
                <div className="text-[11px] text-white/40">{c.sub}</div>
              </div>
            </div>
          ))}
        </div>

        {/* Detection info */}
        <div className="mt-4 pt-4 border-t border-white/[0.06] grid grid-cols-2 gap-3">
          <div>
            <div className="text-[10px] text-white/25 uppercase tracking-wider mb-1">Face detection</div>
            <div className="text-[12px]">
              {result.face.detected ? (
                <span className="text-emerald-400">✓ Detected · Quality {result.face.quality_score.toFixed(0)}%</span>
              ) : (
                <span className="text-orange-400">Not detected</span>
              )}
            </div>
            {result.face.age_estimate && <div className="text-[11px] text-white/30 mt-0.5">Est. age: {result.face.age_estimate}</div>}
          </div>
          <div>
            <div className="text-[10px] text-white/25 uppercase tracking-wider mb-1">Body detection</div>
            <div className="text-[12px]">
              {result.body.detected ? (
                <span className="text-emerald-400">✓ Detected · {result.body.body_type}</span>
              ) : (
                <span className="text-white/30">No body detected</span>
              )}
            </div>
            {result.body_measurements?.waist_hip_ratio && (
              <div className="text-[11px] text-white/30 mt-0.5">W/H ratio: {result.body_measurements.waist_hip_ratio.toFixed(2)}</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
