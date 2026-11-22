import { useMemo, useState } from "react";
import { api } from "../../api/client";
import type { CaptchaType, SolveResponse, SolveResult } from "../../api/types";
import { ImageInput, type ImageRefValue } from "./ImageInput";
import { ResultList } from "./ResultList";
import { UploadInput } from "./UploadInput";

interface Props {
  types: CaptchaType[];
  onError: (message: string) => void;
}

/** 识别主面板：选类型 → 传图（引用通道：文件/URL/Base64；文件直传：multipart）→ 跑全部方案 → 看排序结果 → 采用并反馈。 */
export function SolverConsole({ types, onError }: Props) {
  const [typeId, setTypeId] = useState<string>(types[0]?.id ?? "");
  const [channel, setChannel] = useState<"ref" | "upload">("ref");
  const [images, setImages] = useState<Record<string, ImageRefValue>>({});
  const [files, setFiles] = useState<Record<string, File | null>>({});
  const [topK, setTopK] = useState(3);
  const [expect, setExpect] = useState(1);
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<SolveResponse | null>(null);
  const [adoptedKey, setAdoptedKey] = useState<string | null>(null);

  const currentType = useMemo(() => types.find((item) => item.id === typeId), [types, typeId]);

  function selectType(next: string) {
    setTypeId(next);
    setImages({});
    setFiles({});
    setResponse(null);
    setAdoptedKey(null);
  }

  function switchChannel(next: "ref" | "upload") {
    setChannel(next);
    setImages({});
    setFiles({});
    setResponse(null);
    setAdoptedKey(null);
  }

  async function run() {
    if (!currentType) {
      onError("请先选择验证码类型");
      return;
    }
    setLoading(true);
    try {
      if (channel === "upload") {
        const form = new FormData();
        form.append("type", typeId);
        form.append("top_k", String(topK));
        form.append("expect", String(expect));
        for (const spec of currentType.inputs) {
          const file = files[spec.name];
          if (!file) {
            if (spec.required) {
              onError(`缺少必填输入文件：${spec.name}`);
              setLoading(false);
              return;
            }
            continue;
          }
          form.append(spec.name, file, file.name);
        }
        const result = await api.solveUpload(form);
        setResponse(result);
        setAdoptedKey(null);
        return;
      }
      const payloadImages: Record<string, { b64: string } | { url: string }> = {};
      for (const spec of currentType.inputs) {
        const value = images[spec.name];
        if (value) {
          payloadImages[spec.name] = value;
        } else if (spec.required) {
          onError(`缺少必填输入：${spec.name}`);
          setLoading(false);
          return;
        }
      }
      const result = await api.solve({ type: typeId, images: payloadImages, top_k: topK, expect });
      setResponse(result);
      setAdoptedKey(null);
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    } finally {
      setLoading(false);
    }
  }

  async function adopt(result: SolveResult) {
    const key = JSON.stringify(result.payload);
    setAdoptedKey(key);
    try {
      await api.feedback({
        type: typeId,
        chosen: result.payload,
        solvers: result.methods.map((method) => `${method.solver}@${method.variant}`),
        comment: "控制台采纳",
      });
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    }
  }

  return (
    <section className="panel">
      <header className="panel__head">
        <h2>识别</h2>
        <select value={typeId} onChange={(event) => selectType(event.target.value)}>
          {types.map((item) => (
            <option key={item.id} value={item.id}>
              {item.name}（{item.id}）
            </option>
          ))}
        </select>
      </header>

      {currentType ? (
        <>
          <p className="hint">{currentType.description}</p>
          <p className="hint">
            输出：<code>{currentType.output}</code>
          </p>
          <div className="channel-switch">
            <button
              type="button"
              className={`button button--ghost ${channel === "ref" ? "button--active" : ""}`}
              onClick={() => switchChannel("ref")}
            >
              引用通道（文件 / URL / Base64）
            </button>
            <button
              type="button"
              className={`button button--ghost ${channel === "upload" ? "button--active" : ""}`}
              onClick={() => switchChannel("upload")}
            >
              文件直传（multipart）
            </button>
          </div>
          <div className="image-grid">
            {channel === "ref"
              ? currentType.inputs.map((spec) => (
                  <ImageInput
                    key={spec.name}
                    name={spec.name}
                    label={spec.name}
                    required={spec.required}
                    description={spec.description}
                    value={images[spec.name] ?? null}
                    onChange={(value) => setImages((prev) => ({ ...prev, [spec.name]: value }))}
                  />
                ))
              : currentType.inputs.map((spec) => (
                  <UploadInput
                    key={spec.name}
                    name={spec.name}
                    label={spec.name}
                    required={spec.required}
                    description={spec.description}
                    file={files[spec.name] ?? null}
                    onChange={(file) => setFiles((prev) => ({ ...prev, [spec.name]: file }))}
                  />
                ))}
          </div>
          <div className="controls">
            <label>
              返回条数
              <input
                type="number"
                min={1}
                max={10}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              />
            </label>
            <label>
              期望点数（点选类）
              <input
                type="number"
                min={1}
                max={6}
                value={expect}
                onChange={(event) => setExpect(Number(event.target.value))}
              />
            </label>
            <button type="button" className="button button--primary" disabled={loading} onClick={run}>
              {loading ? "识别中..." : "开始识别"}
            </button>
          </div>
          {response ? <ResultList response={response} onAdopt={adopt} adoptedKey={adoptedKey} /> : null}
        </>
      ) : (
        <p className="empty">目录为空：检查插件目录与后端是否正常。</p>
      )}
    </section>
  );
}
