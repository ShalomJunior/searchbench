import math

import pytest

from src.evaluation.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


def test_precision_and_recall_use_different_denominators():
    ranking = ["a", "b", "c", "d"]
    relevant = ["b", "d"]
    assert precision_at_k(ranking, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, relevant, k=3) == 0.5
    assert recall_at_k(ranking, [], k=3) == 0.0


def test_mrr_counts_only_the_first_hit_within_the_cutoff():
    ranking = list(range(1, 13))
    assert mrr(ranking, [10, 11], k=10) == 0.1
    assert mrr(ranking, [11], k=10) == 0.0
    assert mrr(ranking, [11]) == pytest.approx(1 / 11)
    assert mrr(ranking, [13]) == 0.0


def test_ndcg_against_hand_calculated_ideal_ranking():
    scores = {"a": 3, "b": 2, "c": 1}
    # Gains are 7, 3 and 1. The unjudged document at rank 2 earns zero.
    actual = 3 + 7 / 2
    ideal = 7 + 3 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["b", "unknown", "a", "c"], scores, k=3) == pytest.approx(
        actual / ideal
    )
    assert ndcg_at_k(["a", "b", "c"], scores, k=3) == 1.0
    assert ndcg_at_k(["a"], {"a": 0}) == 0.0


@pytest.mark.parametrize(
    ("rank", "expected_mrr", "expected_recall"),
    [(10, 0.1, 1.0), (11, 0.0, 1.0), (100, 0.0, 1.0), (101, 0.0, 0.0)],
)
def test_multistage_report_cutoffs(rank, expected_mrr, expected_recall, capsys):
    from experiments.benchmark_multistage import evaluate_pipeline

    ranking = [(i, 0.0) for i in range(1, 102)]
    evaluate_pipeline("fixture", {"q": "query"}, {"q": {rank: 1}}, lambda _: ranking)
    _, _, reciprocal_rank, recall, _ = capsys.readouterr().out.split("|")
    assert float(reciprocal_rank) == expected_mrr
    assert float(recall) == expected_recall
