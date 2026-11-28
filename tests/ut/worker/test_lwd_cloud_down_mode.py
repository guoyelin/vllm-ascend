# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Cloud DOWN mode gates rank-replay collection without changing sampling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.worker.lwd_base_model.lwd_base_model_runner import LwdBaseModelRunner
from vllm_ascend.worker.lwd_cloud_model.lwd_cloud_model_runner import LwdCloudModelRunner


@pytest.mark.parametrize("down_mode", ["rank_replay", "token_ids"])
def test_down_mode_controls_collection_and_preserves_native_output(
    monkeypatch: pytest.MonkeyPatch,
    down_mode: str,
) -> None:
    runner = object.__new__(LwdCloudModelRunner)
    runner._lwd_down_mode = down_mode
    runner.execute_model_state = tuple(object() for _ in range(6))
    runner.input_batch = SimpleNamespace(req_ids=["req-0"])
    runner.discard_request_mask = SimpleNamespace(np=SimpleNamespace(copy=lambda: object()))
    runner._lwd_pending_down_payload = ["stale"]
    native_output = SimpleNamespace(sampled_token_ids=[[11, 12]])
    grammar_output = object()

    def native_sample_tokens(self: LwdBaseModelRunner, grammar: object) -> SimpleNamespace:
        assert grammar is grammar_output
        self._lwd_captured_sampler_output = object()
        return native_output

    collect = Mock(return_value=["down-payload"])
    runner._lwd_collect_down_payload = collect
    monkeypatch.setattr(LwdBaseModelRunner, "sample_tokens", native_sample_tokens)

    output = runner.sample_tokens(grammar_output)

    assert output is native_output
    assert output.sampled_token_ids == [[11, 12]]
    if down_mode == "token_ids":
        collect.assert_not_called()
        assert runner._lwd_pending_down_payload is None
    else:
        collect.assert_called_once()
        assert runner._lwd_pending_down_payload == ["down-payload"]
