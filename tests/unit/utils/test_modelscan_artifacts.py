"""Artifact serialization security tests using Protect AI ModelScan."""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any

import torch
from modelscan.modelscan import ModelScan

from tests.shared.bdd import Given, Scenario, Then, When


class _MaliciousPayload:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def _scan_artifact(path: Path) -> dict[str, Any]:
    # shortcut: modelscan 0.8.8 picklescanner.py:151 has a 2-%s/3-arg logger.debug bug at DEBUG level
    ms_logger = logging.getLogger("modelscan")
    prev_level = ms_logger.level
    ms_logger.setLevel(logging.INFO)
    try:
        return ModelScan().scan(path)
    finally:
        ms_logger.setLevel(prev_level)


def test_modelscan_passes_clean_pytorch_checkpoint(tmp_path):
    with Scenario("Unit: ModelScan passes clean PyTorch state_dict checkpoint"):
        with Given("a clean tensor state_dict saved to disk"):
            ckpt_path = tmp_path / "clean_weights.pt"
            torch.save({"weight": torch.zeros(4, 4)}, ckpt_path)
        with When("scanning the checkpoint with ModelScan"):
            result = _scan_artifact(ckpt_path)
        with Then("zero serialization issues are reported"):
            assert len(result.get("issues", [])) == 0


def test_modelscan_detects_malicious_pickle_payload(tmp_path):
    with Scenario("Unit: ModelScan catches unsafe pickle __reduce__ payload"):
        with Given("a pickle file containing an os.system __reduce__ gadget"):
            bad_path = tmp_path / "malicious.pkl"
            bad_path.write_bytes(pickle.dumps(_MaliciousPayload()))
        with When("scanning the malicious artifact with ModelScan"):
            result = _scan_artifact(bad_path)
        with Then("ModelScan flags at least one critical/high issue"):
            assert len(result.get("issues", [])) >= 1
