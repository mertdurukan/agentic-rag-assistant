import math

from src.eval.eval_dataset import EVAL_SET
from src.eval.ragas_eval import ModeResult, write_report
from src.eval.retrieval_eval import reciprocal_rank
from src.eval.stats import paired_diff_ci


def test_constant_gain_has_zero_width_interval():
    mean, low, high, n = paired_diff_ci([0.1, 0.5, 0.9], [0.2, 0.6, 1.0])
    assert n == 3
    assert all(math.isclose(v, 0.1) for v in (mean, low, high))


def test_nan_in_either_setup_drops_the_pair():
    nan = float("nan")
    mean, _, _, n = paired_diff_ci([0.0, nan, 0.0], [1.0, 1.0, nan])
    assert (mean, n) == (1.0, 1)


def test_reciprocal_rank():
    assert reciprocal_rank("b", ["a", "b", "b"]) == 0.5
    assert reciprocal_rank("z", ["a", "b"]) == 0.0


def test_golden_set_is_balanced_and_unique():
    assert len({i.paper_id for i in EVAL_SET}) == len(EVAL_SET) == 60
    assert sum(i.style == "named" for i in EVAL_SET) == 30


def test_report_has_interval_and_every_question(tmp_path):
    n = len(EVAL_SET)
    base = ModeResult({"m": 0.5}, {"m": [0.5] * n}, n, 1.0)
    hyb = ModeResult({"m": 0.75}, {"m": [0.75] * n}, n, 2.0)
    report = write_report(base, hyb, tmp_path / "r.md").read_text()
    assert "| m | 60 | +0.2500 | +0.2500 to +0.2500 |" in report
    assert len((tmp_path / "ragas_per_question.csv").read_text().splitlines()) == n + 1
