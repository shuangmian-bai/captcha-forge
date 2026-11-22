interface Props {
  ok: boolean;
  children: React.ReactNode;
}

/** 状态标记：纯文字，不用图标（项目规范：禁 emoji 与装饰符号）。 */
export function StatusTag({ ok, children }: Props) {
  return <span className={`status-tag ${ok ? "status-tag--ok" : "status-tag--bad"}`}>{children}</span>;
}
