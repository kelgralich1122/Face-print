// UploadPanel.tsx
"use client";
import { useRef } from "react";

interface Props {
  file: File | null;
  previewUrl: string | null;
  onFileSelect: (f: File) => void;
  onClear: () => void;
}

export default function UploadPanel({ file, previewUrl, onFileSelect, onClear }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f?.type.startsWith("image/")) onFileSelect(f);
  };

  return (
    <div className="p-5 border-b border-white/[0.07]">
      <div className="text-[11px] font-semibold uppercase tracking-widest text-white/25 mb-3">Upload photo</div>

      {!file ? (
        <div
          onDragOver={e => e.preventDefault()}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className="border-2 border-dashed border-white/10 rounded-xl p-7 text-center cursor-pointer hover:border-[#7c6af7]/50 hover:bg-[#7c6af7]/5 transition-all"
        >
          <input ref={inputRef} type="file" accept="image/*" className="hidden"
            onChange={e => { const f = e.target.files?.[0]; if (f) onFileSelect(f); }} />
          <div className="text-3xl mb-2 opacity-50">📷</div>
          <div className="text-[13px] font-medium mb-1">Drop a photo here</div>
          <div className="text-[12px] text-white/30">PNG, JPG, WEBP · Max 10 MB</div>
        </div>
      ) : (
        <div className="rounded-xl overflow-hidden border border-white/10 relative">
          {previewUrl && <img src={previewUrl} alt="Preview" className="w-full h-48 object-cover" />}
          <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/80 p-3 flex justify-between items-end">
            <span className="text-[11px] text-white/70 truncate max-w-[180px]">{file.name}</span>
            <button onClick={onClear} className="text-[11px] text-white/50 bg-white/10 rounded-md px-2 py-1 hover:bg-white/20">✕ Remove</button>
          </div>
        </div>
      )}
    </div>
  );
}
