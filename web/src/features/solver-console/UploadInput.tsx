import { useRef } from "react";

interface Props {
  name: string;
  label: string;
  required: boolean;
  description: string;
  file: File | null;
  onChange: (file: File | null) => void;
}

/** 单张输入图的文件直传通道：选择本地文件后直接走 multipart 上传，不做 base64 转换。 */
export function UploadInput({ name, label, required, description, file, onChange }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div className="image-input">
      <div className="image-input__head">
        <strong>{label}</strong>
        <code>{name}</code>
        <span className={required ? "tag tag--required" : "tag"}>{required ? "必填" : "可选"}</span>
      </div>
      <p className="hint">{description}</p>
      <div className="image-input__body">
        <label className="button button--ghost">
          选择文件
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(event) => onChange(event.target.files?.[0] ?? null)}
          />
        </label>
        {file ? (
          <>
            <span className="hint">{file.name}（{Math.max(1, Math.round(file.size / 1024))} KB）</span>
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
