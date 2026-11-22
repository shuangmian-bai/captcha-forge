interface Props {
  value: number;
}

/** 分数条：0-1 的累计可信度，颜色随区间变化，宽度即分数。 */
export function ScoreBar({ value }: Props) {
  const clamped = Math.max(0, Math.min(1, value));
  const level = clamped >= 0.8 ? "high" : clamped >= 0.55 ? "mid" : "low";
  return (
    <div className="score-bar" role="img" aria-label={`可信度 ${(clamped * 100).toFixed(1)}%`}>
      <div className={`score-bar__fill score-bar__fill--${level}`} style={{ width: `${clamped * 100}%` }} />
      <span className="score-bar__text">{(clamped * 100).toFixed(1)}%</span>
    </div>
  );
}
