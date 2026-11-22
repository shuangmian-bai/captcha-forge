import { useEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { CaptchaType, DatasetInfo, TaskRecord } from "../../api/types";

interface Props {
  types: CaptchaType[];
  datasets: DatasetInfo[];
  onError: (message: string) => void;
  onTrained: () => void;
}

/** 训练表单：选类型/方案/变体/数据集 → 提交后台任务 → 轮询进度。 */
export function TrainForm({ types, datasets, onError, onTrained }: Props) {
  const [typeId, setTypeId] = useState("");
  const [solverId, setSolverId] = useState("");
  const [variant, setVariant] = useState("");
  const [dataset, setDataset] = useState("");
  const [task, setTask] = useState<TaskRecord | null>(null);

  const trainableSolvers = useMemo(() => {
    const type = types.find((item) => item.id === typeId);
    const seen = new Map<string, CaptchaType["solvers"][number]>();
    for (const solver of type?.solvers ?? []) {
      if (solver.trainable && !seen.has(solver.id)) {
        seen.set(solver.id, solver);
      }
    }
    return [...seen.values()];
  }, [types, typeId]);

  const variants = useMemo(
    () => (types.find((item) => item.id === typeId)?.solvers ?? []).filter((item) => item.id === solverId),
    [types, typeId, solverId],
  );

  useEffect(() => {
    setSolverId(trainableSolvers[0]?.id ?? "");
    setVariant("");
  }, [typeId, trainableSolvers]);

  useEffect(() => {
    if (!task || task.status === "succeeded" || task.status === "failed") {
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const result = await api.task(task.id);
        setTask(result.task);
        if (result.task.status === "succeeded") {
          onTrained();
        }
      } catch (error) {
        onError(error instanceof Error ? error.message : String(error));
        window.clearInterval(timer);
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [task, onError, onTrained]);

  async function submit() {
    if (!typeId || !solverId || !dataset) {
      onError("类型、方案、数据集都要选");
      return;
    }
    try {
      const result = await api.train({
        type: typeId,
        solver: solverId.split(".")[1] ?? solverId,
        variant: variant || null,
        dataset,
        activate: true,
      });
      setTask(result.task);
    } catch (error) {
      onError(error instanceof Error ? error.message : String(error));
    }
  }

  return (
    <div className="train-form">
      <h3>训练子模</h3>
      <p className="hint">
        每个预处理变体单独训练一份子模；变体留空则把该方案声明的所有变体都训一遍。
      </p>
      <div className="train-form__grid">
        <select value={typeId} onChange={(event) => setTypeId(event.target.value)}>
          <option value="">选择类型</option>
          {types.map((item) => (
            <option key={item.id} value={item.id}>
              {item.name}
            </option>
          ))}
        </select>
        <select value={solverId} onChange={(event) => setSolverId(event.target.value)}>
          <option value="">选择方案</option>
          {trainableSolvers.map((item) => (
            <option key={item.id} value={item.id}>
              {item.id} — {item.label}
            </option>
          ))}
        </select>
        <select value={variant} onChange={(event) => setVariant(event.target.value)}>
          <option value="">全部变体</option>
          {variants.map((item) => (
            <option key={item.variant} value={item.variant}>
              {item.variant}
            </option>
          ))}
        </select>
        <select value={dataset} onChange={(event) => setDataset(event.target.value)}>
          <option value="">选择数据集</option>
          {datasets.map((item) => (
            <option key={item.name} value={item.name}>
              {item.name}（{item.count} 条）
            </option>
          ))}
        </select>
        <button type="button" className="button button--primary" onClick={submit}>
          开始训练
        </button>
      </div>
      {task ? (
        <div className="task">
          <div className="task__line">
            <code>{task.id}</code>
            <span>{task.status}</span>
            <span>{task.progress}%</span>
            {task.elapsed_ms ? <span>{task.elapsed_ms} ms</span> : null}
          </div>
          {task.error ? <p className="error">失败：{task.error}</p> : null}
          <div className="task__bar">
            <div className="task__bar-fill" style={{ width: `${task.progress}%` }} />
          </div>
        </div>
      ) : null}
    </div>
  );
}
