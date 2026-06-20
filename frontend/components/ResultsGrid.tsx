"use client";
import type { CelebrityMatch } from "@/lib/types";

const ACCENT_COLORS = [
  "#7c6af7","#2dd4a0","#e8b84b","#f06b5a","#818cf8",
  "#38bdf8","#fb923c","#a78bfa","#34d399","#fbbf24",
];

function ScoreRing({ score, color }: { score: number; color: string }) {
  const r = 20, circ = 2 * Math.PI * r;
  const dash = (score / 100) * circ;
  return (
    <div className="relative w-12 h-12">
      <svg width="48" height="48" viewBox="0 0 48 48" style={{ transform: "rotate(-90deg)" }}>
        <circle cx="24" cy="24" r={r} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="3" />
        <circle cx="24" cy="24" r={r} fill="none" stroke={color} strokeWidth="3"
          strokeDasharray={`${dash.toFixed(1)} ${circ.toFixed(1)}`} strokeLinecap="round" />
      </svg>
      <div className="absolute inset-0 flex items-center justify-center text-[10px] font-bold text-white">
        {score.toFixed(0)}<span className="text-[7px]">%</span>
      </div>
    </div>
  );
}

function RankBadge({ rank }: { rank: number }) {
  const cls =
    rank === 1 ? "bg-amber-400/90 text-amber-900" :
    rank === 2 ? "bg-slate-400/80 text-slate-900" :
    rank === 3 ? "bg-amber-700/80 text-amber-100" :
    "bg-black/50 text-white/50 border border-white/10";
  return (
    <div className={`absolute top-3 left-3 w-7 h-7 rounded-full text-[11px] font-bold flex items-center justify-center z-10 ${cls}`}>
      {rank}
    </div>
  );
}

export default function ResultsGrid({ matches }: { matches: CelebrityMatch[] }) {
  return (
    <div className="p-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
      {matches.map((match, i) => {
        const color = ACCENT_COLORS[i % ACCENT_COLORS.length];
        const initials = match.name.split(" ").map(w => w[0]).join("").slice(0, 2);
        return (
          <div
            key={match.celeb_id}
            className={`rounded-2xl border bg-[#111118] overflow-hidden transition-all hover:-translate-y-0.5 hover:border-white/20 cursor-pointer relative
              ${i === 0 ? "border-[#7c6af7]/30" : "border-white/[0.07]"}`}
          >
            <RankBadge rank={match.rank} />
            {/* Image area */}
            <div className="h-40 flex items-center justify-center relative" style={{ background: `${color}11` }}>
              <div className="w-20 h-20 rounded-full flex items-center justify-center text-2xl font-bold tracking-tight"
                style={{ background: `${color}22`, color }}>
                {initials}
              </div>
              <div className="absolute top-3 right-3">
                <ScoreRing score={match.similarity_score} color={color} />
              </div>
            </div>

            {/* Body */}
            <div className="p-4">
              <div className="text-[14px] font-semibold mb-0.5">{match.name}</div>
              <div className="text-[11px] text-white/40 mb-3 capitalize">{match.category} · {match.nationality}</div>

              {/* 4-score grid */}
              <div className="grid grid-cols-2 gap-1.5 mb-3">
                {[
                  { label: "Face", val: match.face_score, color: "#7c6af7" },
                  { label: "Body", val: match.body_score, color: "#2dd4a0" },
                  { label: "Appearance", val: match.appearance_score, color: "#e8b84b" },
                  { label: "Hair", val: match.hair_score, color: "#f06b5a" },
                ].map(s => (
                  <div key={s.label} className="bg-white/[0.04] rounded-lg p-2">
                    <div className="text-[10px] text-white/30 uppercase tracking-wider mb-0.5">{s.label}</div>
                    <div className="text-[14px] font-semibold" style={{ color: s.color }}>{s.val.toFixed(1)}%</div>
                  </div>
                ))}
              </div>

              {/* Reasons */}
              <div className="flex flex-wrap gap-1">
                {match.reasons.slice(0, 3).map((r, j) => (
                  <span key={j} className="text-[10px] px-2 py-0.5 rounded-full bg-white/[0.05] text-white/40 border border-white/[0.06]">
                    {r}
                  </span>
                ))}
              </div>

              {match.known_for && (
                <div className="mt-2 text-[11px] text-white/25 truncate">{match.known_for}</div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
