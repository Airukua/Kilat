"""Auto micro batch selection: the largest divisor of the effective batch that fits, OOM treated as not fitting."""
from __future__ import annotations

import torch

from kilat.engine.memory import choose_micro_batch, micro_batch_candidates
from tests.shared.bdd import And, Scenario, Then


def test_candidates_keep_the_effective_batch_and_cap_growth() -> None:
    with Scenario("effective batch 256, configured micro batch 32"):
        with Then("candidates are divisors of 256 from 4x32 down to 1"):
            assert micro_batch_candidates(256, 32) == [128, 64, 32, 16, 8, 4, 2, 1]
        with And("a micro batch is never larger than the effective batch"):
            assert micro_batch_candidates(48, 32)[0] == 16 and all(48 % c == 0 for c in micro_batch_candidates(48, 32))


def test_choose_skips_oom_and_over_budget_sizes() -> None:
    def peak(c: int) -> int:
        if c >= 128:
            raise torch.OutOfMemoryError("probe")
        return c * 10

    with Scenario("128 OOMs, 64 is over budget, 32 fits"):
        with Then("32 is chosen"):
            assert choose_micro_batch([128, 64, 32, 16], peak, budget_bytes=400) == 32
        with And("when nothing fits the smallest candidate is returned"):
            assert choose_micro_batch([128, 64], peak, budget_bytes=1) == 64
