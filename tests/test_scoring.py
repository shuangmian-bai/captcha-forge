"""合并与排序：同答案投票、noisy-OR、阈值与截断。"""

from core.models import Candidate
from service.scoring import merge_candidates


def _candidate(payload, score, solver="s", variant="v", prior=0.7):
    return Candidate(payload=payload, score=score, solver_id=solver, variant=variant, prior=prior)


def test_single_candidate_score_is_prior_times_conf():
    merged = merge_candidates([_candidate({"answer": 5}, 0.8)], top_k=3)
    assert len(merged) == 1
    assert abs(merged[0].score - 0.56) < 1e-6


def test_agreement_raises_score():
    one = merge_candidates([_candidate({"answer": 5}, 0.8)])[0].score
    two = merge_candidates([_candidate({"answer": 5}, 0.8), _candidate({"answer": 5}, 0.8, solver="t")])[0].score
    assert two > one


def test_different_payloads_stay_separate():
    merged = merge_candidates([_candidate({"answer": 5}, 0.9), _candidate({"answer": 6}, 0.1)])
    assert [item.payload["answer"] for item in merged] == [5, 6]


def test_min_score_filters_and_top_k_truncates():
    candidates = [_candidate({"answer": 1}, 0.9), _candidate({"answer": 2}, 0.5), _candidate({"answer": 3}, 0.01)]
    assert len(merge_candidates(candidates, top_k=3)) == 3
    assert len(merge_candidates(candidates, top_k=2)) == 2
    assert [item.payload["answer"] for item in merge_candidates(candidates, min_score=0.2)] == [1, 2]
