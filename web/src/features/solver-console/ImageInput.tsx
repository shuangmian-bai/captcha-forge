import { useRef, useState } from "react";

export type ImageRefValue = { b64: string } | { url: string } | null;

interface Props {
  name: string;
  label: string;
  required: boolean;
  description: string;
  value: ImageRefValue;
  onChange: (value: ImageRefValue) => void;
}

type Mode = "file" | "url" | "base64";

const MODES: Array<{ id: Mode; label: string }> = [
  { id: "file", label: "文件" },
  { id: "url", label: "URL" },
  { id: "base64", label: "Base64" },
];

/**
 * 单张输入图：三种通道任选其一——
 *  - 文件：选择本地图片 → data URI → {b64}
 *  - URL：直接填 http/https 地址 → {url}（后端需开启 CAPTCHA_ALLOW_URL_FETCH）
 *  - Base64：粘贴裸串或 data URI → {b64}
 * 三种通道最终都归一成后端 ImageRef 的引用形状，识别链路完全一致。
 */
export function ImageInput({ name, label, required, description, value, onChange }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<Mode>("file");

  const previewSrc = value ? ("b64" in value ? value.b64 : value.url) : null;

  function switchMode(next: Mode) {
    setMode(next);
    onChange(null);
  }

  function handleFile(file: File | undefined) {
    if (!file) {
      onChange(null);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => onChange({ b64: String(reader.result) });
    reader.readAsDataURL(file);
  }

  return (
    <div className="image-input">
      <div className="image-input__head">
        <strong>{label}</strong>
        <code>{name}</code>
        <span className={required ? "tag tag--required" : "tag"}>{required ? "必填" : "可选"}</span>
      </div>
      <p className="hint">{description}</p>

      <div className="image-input__modes">
        {MODES.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`button button--ghost ${mode === item.id ? "button--active" : ""}`}
            onClick={() => switchMode(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="image-input__body">
        {mode === "file" ? (
          <label className="button button--ghost">
            选择图片
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(event) => handleFile(event.target.files?.[0])}
            />
          </label>
        ) : mode === "url" ? (
          <input
            type="url"
            className="input"
            placeholder="https://example.com/captcha.png"
            value={value && "url" in value ? value.url : ""}
            onChange={(event) => onChange(event.target.value ? { url: event.target.value } : null)}
          />
        ) : (
          <textarea
            className="input"
            rows={3}
            placeholder="粘贴 base64 或 data:image/png;base64,..."
            value={value && "b64" in value ? value.b64 : ""}
            onChange={(event) => onChange(event.target.value ? { b64: event.target.value } : null)}
          />
        )}

        {previewSrc ? (
          <>
            <img className="image-input__preview" src={previewSrc} alt={`${label} 预览`} />
            <button type="button" className="button button--ghost" onClick={() => onChange(null)}>
              清除
            </button>
          </>
        ) : (
          <span className="hint">未选择</span>
        )}
      </div>
    </div>
  );
}
