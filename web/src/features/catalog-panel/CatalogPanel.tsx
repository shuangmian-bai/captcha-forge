import { useState } from "react";
import { api } from "../../api/client";
import type { CaptchaType, DatasetInfo } from "../../api/types";
import { StatusTag } from "../../shared/components/StatusTag";
import { TrainForm } from "./TrainForm";

interface Props {
  types: CaptchaType[];
  datasets: DatasetInfo[];
  sources: string[];
  onReload: () => void;
  onError: (message: string) => void;
}

/** 目录面板：类型 → 方案（含变体）→ 子模状态；可重载插件、可提交训练。 */
export function CatalogPanel({ types, datasets, sources, onReload, onError }: Props) {
  const [busy, setBusy] = useState(false);

  async function reload() {
    setBusy(true);
    try {
      await api.reloadCatalog();
      onReload();
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <header className="panel__head">
        <h2>目录</h2>
        <button type="button" className="button button--ghost" disabled={busy} onClick={reload}>
          {busy ? "重载中..." : "重载插件"}
        </button>
      </header>
      <p className="hint">
        来源：{sources.length ? sources.join("、") : "无"}
      </p>

      {types.map((type) => (
        <div key={type.id} className="type-block">
          <h3>
            {type.name} <code>{type.id}</code>
          </h3>
          <p className="hint">{type.how}</p>
          <table>
            <thead>
              <tr>
                <th>方案</th>
                <th>变体</th>
                <th>先验</th>
                <th>状态</th>
                <th>整串/单字</th>
              </tr>
            </thead>
            <tbody>
              {type.solvers.map((solver) => {
                const metrics = solver.model.metrics ?? {};
                return (
                  <tr key={`${solver.id}@${solver.variant}`}>
                    <td>
                      <code>{solver.id}</code>
                    </td>
                    <td>
                      <code>{solver.variant}</code>
                    </td>
                    <td>{solver.prior.toFixed(2)}</td>
                    <td>
                      <StatusTag ok={solver.available}>{solver.available ? "可用" : "缺子模"}</StatusTag>
                    </td>
                    <td>
                      {metrics.string_accuracy != null
                        ? `${(metrics.string_accuracy * 100).toFixed(1)}% / ${(
                            (metrics.char_accuracy ?? 0) * 100
                          ).toFixed(1)}%`
                        : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ))}

      <TrainForm types={types} datasets={datasets} onError={onError} onTrained={onReload} />
    </section>
  );
}
