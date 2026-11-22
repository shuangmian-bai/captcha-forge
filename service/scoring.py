"""候选合并与排序。

规则（契约，改这里必须同步 docs/设计-可扩展打码平台.md）
    1. 同答案合并：payload 规范化 JSON 相同即视为同一答案，跨方案投票；
    2. 累计可信度用 noisy-OR：score = 1 - prod(1 - prior_i * conf_i)，
       多个方案独立命中同一答案时分数上升（一致性本身就是证据）；
    3. 单方案时分数就是 prior*conf，不会被其它方案稀释；
    4. 排序键依次为：分数降序 → 投票数降序 → 单方案最高分降序；
    5. 只截断 top_k，过滤 min_score，但 members 里保留全部命中方案，
       使用者能看到"这个答案是哪些方式得出的"。
"""

from __future__ import annotations

from typing import Dict, Iterable, List

from core.models import Candidate, MergedCandidate

_MAX_SINGLE = 0.98  # 单个方案不允许把累计可信度推到 1.0，留出"这是估计"的余量


def merge_candidates(
    candidates: Iterable[Candidate],
    top_k: int = 3,
    min_score: float = 0.0,
) -> List[MergedCandidate]:
    groups: Dict[str, List[Candidate]] = {}
    order: List[str] = []
    for candidate in candidates:
        key = candidate.key()
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(candidate)

    merged: List[MergedCandidate] = []
    for key in order:
        members = sorted(groups[key], key=lambda item: item.weight(), reverse=True)
        survive = 1.0
        for member in members:
            survive *= 1.0 - min(_MAX_SINGLE, member.weight())
        score = 1.0 - survive
        merged.append(
            MergedCandidate(
                payload=members[0].payload,
                score=score,
                votes=len(members),
                members=members,
            )
        )

    merged = [item for item in merged if item.score >= float(min_score)]
    merged.sort(key=lambda item: (item.score, item.votes, item.members[0].weight()), reverse=True)
    limit = max(1, int(top_k))
    return merged[:limit]


def summarize(candidates: Iterable[Candidate]) -> Dict:
    """诊断用统计：多少方案产出、最高/最低分、耗时。"""
    items = list(candidates)
    if not items:
        return {"candidates": 0}
    scores = [item.score for item in items]
    return {
        "candidates": len(items),
        "best": round(max(scores), 4),
        "worst": round(min(scores), 4),
        "solvers": sorted({item.solver_id for item in items}),
    }
