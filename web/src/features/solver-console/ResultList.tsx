import type { SolveResponse, SolveResult } from "../../api/types";
import { ScoreBar } from "../../shared/components/ScoreBar";

interface Props {
  response: SolveResponse;
  onAdopt: (result: SolveResult) => void;
  adoptedKey: string | null;
}

function payloadKey(result: SolveResult): string {
  return JSON.stringify(result.payload);
}

/** 排序结果：默认按累计可信度降序，每条都能看到"是哪些方式得出的"。 */
export function ResultList({ response, onAdopt, adoptedKey }: Props) {
  if (response.results.length === 0) {
    return (
      <div className="empty">
        <p>没有任何方案给出结果。</p>
        <ul>
          {response.diagnostics.skipped.map((item) => (
            <li key={item.solver}>
              <code>{item.solver}</code> 跳过：{item.reason}
            </li>
          ))}
          {response.diagnostics.failed.map((item) => (
            <li key={item.solver}>
              <code>{item.solver}</code> 失败：{item.error}
            </li>
          ))}
        </ul>
      </div>
    );
  }

  return (
    <div className="results">
      {response.results.map((result, index) => {
        const key = payloadKey(result);
        return (
          <article key={key} className={`result ${adoptedKey === key ? "result--adopted" : ""}`}>
            <header className="result__head">
              <span className="result__rank">#{index + 1}</span>
              <code className="result__payload">{JSON.stringify(result.payload)}</code>
              <span className="result__votes">{result.votes} 个方式命中</span>
              <button type="button" className="button" onClick={() => onAdopt(result)}>
                {adoptedKey === key ? "已采用" : "采用这条"}
              </button>
            </header>
            <ScoreBar value={result.score} />
            <details className="result__methods">
              <summary>处理明细（{result.methods.length}）</summary>
              <table>
                <thead>
                  <tr>
                    <th>方案</th>
                    <th>变体</th>
                    <th>先验</th>
                    <th>置信</th>
                    <th>耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {result.methods.map((method) => (
                    <tr key={`${method.solver}@${method.variant}`}>
                      <td>
                        <code>{method.solver}</code>
                      </td>
                      <td>
                        <code>{method.variant}</code>
                      </td>
                      <td>{method.prior.toFixed(2)}</td>
                      <td>{method.score.toFixed(4)}</td>
                      <td>{method.elapsed_ms.toFixed(1)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </article>
        );
      })}
      <p className="hint">
        共 {response.diagnostics.candidates} 条原始候选、{response.diagnostics.solvers_ran} 个方案参跑，
        总耗时 {response.diagnostics.elapsed_ms.toFixed(1)} ms。
      </p>
    </div>
  );
}
