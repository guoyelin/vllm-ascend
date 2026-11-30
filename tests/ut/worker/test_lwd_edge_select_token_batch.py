# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Table-driven tests for LwdEdgeWorker.select_token_batch (edge rank replay).

The replay contract: for row ``i``, the returned token id is the
``ranks[i]``-th largest logit of that row (rank 0 = argmax, rank V-1 = the
smallest logit). Ties are resolved by ascending token ID, matching the cloud
rank encoder.

Execution needs the training stack; skipped on hosts without it.
Rerun condition: python>=3.10 with vllm / vllm-ascend installed (CPU tensors
suffice, no NPU required).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip(
    "torch",
    reason="select_token_batch needs torch; rerun on a host with the training stack",
)

from vllm.config.lwd import LwdConnectionId  # noqa: E402

from vllm_ascend.worker.lwd_edge_model.lwd_edge_execution import (  # noqa: E402
    LwdEdgeExecutionMixin,
    replay_accepted_tokens,
)
from vllm_ascend.worker.lwd_edge_model.lwd_edge_model_runner import (  # noqa: E402
    select_token_batch,
)  # noqa: E402


@pytest.mark.parametrize(
    ("logits", "ranks", "expected"),
    [
        # rank 0 picks the argmax token id.
        ([[10, 30, 20]], [0], [1]),
        # rank V-1 picks the smallest logit.
        ([[10, 30, 20]], [2], [0]),
        # Ranks are resolved independently per row.
        ([[10, 30, 20], [3, 1, 2]], [1, 2], [2, 1]),
        # Smallest logit sits at the last column here.
        ([[5, 9, 1]], [2], [2]),
        # Four rows, mixed ranks, distinct values in every row.
        (
            [[7, 5, 3], [1, 2, 3], [9, 0, 5], [4, 6, 8]],
            [1, 0, 2, 1],
            [1, 2, 1, 1],
        ),
        # Equal logits are ordered by ascending token ID.
        ([[10, 10, 10], [5, 5, 5]], [0, 2], [0, 2]),
        ([[10, 10, 0], [10, 10, 0]], [1, 2], [1, 2]),
    ],
    ids=[
        "rank0-argmax",
        "rank-vocab-minus-one",
        "per-row-ranks",
        "min-at-last-column",
        "four-rows-mixed",
        "all-equal",
        "tied-max-and-lower-score",
    ],
)
def test_select_token_batch(logits: list[list[int]], ranks: list[int], expected: list[int]) -> None:
    assert select_token_batch(torch.tensor(logits), ranks) == expected


def replay_all_rows(
    logits: torch.Tensor,
    top_id_ths: list[list[int]],
    num_accept_tokens: list[int],
) -> list[list[int]]:
    flat_ids = select_token_batch(logits, [r for ranks in top_id_ths for r in ranks])
    sampled = []
    offset = 0
    for accept, ranks in zip(num_accept_tokens, top_id_ths):
        sampled.append(flat_ids[offset : offset + accept])
        offset += len(ranks)
    return sampled


@pytest.mark.parametrize(
    ("logits", "top_id_ths", "num_accept_tokens"),
    [
        # Single request: rejected rows must not affect accepted replay.
        (
            [[10, 10, 0], [3, 2, 1], [7, 5, 6]],
            [[1, 0, 2]],
            [2],
        ),
        # Full acceptance keeps the original all-row path.
        (
            [[10, 10, 0], [3, 2, 1], [7, 5, 6], [4, 3, 2]],
            [[1, 0], [2, 1]],
            [2, 2],
        ),
        # Only the middle request has accepted rows.
        (
            [[10, 10, 0], [3, 2, 1], [7, 5, 6], [4, 4, 4], [9, 8, 7], [6, 4, 2]],
            [[0, 1], [0, 2, 1], [1]],
            [0, 2, 0],
        ),
        # Multiple nonempty partial segments take the compatibility path.
        (
            [[10, 10, 0], [3, 2, 1], [7, 5, 6], [4, 4, 4], [8, 6, 4]],
            [[0, 1, 2], [2, 1]],
            [2, 1],
        ),
        # Ties and masked logits retain stable token-ID ordering.
        (
            [[float("-inf"), 1, 1], [5, 5, 5], [2, 2, 2], [0, 1, 0]],
            [[2, 1], [0, 2]],
            [1, 2],
        ),
    ],
    ids=[
        "single-partial",
        "all-accepted",
        "single-nonempty-among-empty",
        "multiple-nonempty-partial",
        "ties-and-negative-inf",
    ],
)
def test_replay_accepted_tokens_matches_all_row_replay(
    logits: list[list[float]],
    top_id_ths: list[list[int]],
    num_accept_tokens: list[int],
) -> None:
    tensor = torch.tensor(logits)
    assert replay_accepted_tokens(tensor, top_id_ths, num_accept_tokens) == replay_all_rows(
        tensor, top_id_ths, num_accept_tokens
    )


def test_replay_all_rejected_returns_aligned_empty_rows() -> None:
    logits = torch.tensor([[3, 2, 1], [2, 1, 0], [1, 0, -1]])
    assert replay_accepted_tokens(logits, [[0, 1], [2]], [0, 0]) == [[], []]


class _ReceivedTensor:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor

    def record_stream(self, stream: object) -> None:
        pass

    def view(self, *shape: int) -> torch.Tensor:
        return self.tensor.view(*shape)


class _UnembedModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.compute_rows: list[int] = []
        self.compute_calls = 0

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.compute_calls += 1
        rows = hidden_states[:, 0].to(torch.int64)
        self.compute_rows.extend(rows.tolist())
        return self.logits[rows]


def _execute_unembed(
    monkeypatch: pytest.MonkeyPatch,
    logits: torch.Tensor,
    accepted: list[int],
    ranks: list[list[int]],
) -> tuple[SimpleNamespace, _UnembedModel]:
    req_ids = [f"req-{index}" for index in range(len(ranks))]
    hidden_rows = sum(map(len, ranks))
    hidden_states = torch.arange(hidden_rows, dtype=torch.float32).reshape(-1, 1)
    future = SimpleNamespace(
        wait_on_current_stream=lambda: None,
        result=lambda: SimpleNamespace(tensor=_ReceivedTensor(hidden_states)),
    )
    model = _UnembedModel(logits)
    runner = object.__new__(LwdEdgeExecutionMixin)
    runner.worker = SimpleNamespace(comm_service=SimpleNamespace(submit_recv=lambda request: future))
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 1)
    runner.get_model = lambda: model
    runner._lwd_watermarked_output = lambda connection=None: SimpleNamespace()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda: object()),
        raising=False,
    )
    batch_meta = SimpleNamespace(
        req_ids=req_ids,
        num_accept_tokens=accepted,
        top_id_ths=ranks,
        recv_num_elements=hidden_states.numel(),
        connection_id=LwdConnectionId(0, 0, 0),
    )
    return runner.execute_lwd_unembed(7, batch_meta), model


@pytest.mark.parametrize(
    ("accepted", "ranks", "expected_compute_rows"),
    [
        ([2], [[0, 1, 2]], [0, 1]),
        ([0, 2, 0], [[0, 1], [0, 2, 1], [1]], [2, 3]),
        ([2, 1], [[0, 1, 2], [2, 1]], [0, 1, 2, 3, 4]),
        ([2, 2], [[0, 1], [2, 1]], [0, 1, 2, 3]),
    ],
    ids=[
        "single-partial-slices-before-lm-head",
        "single-nonempty-among-empty",
        "multiple-nonempty-keeps-full-batch",
        "all-accepted-keeps-full-batch",
    ],
)
def test_unembed_accepted_fast_paths_match_full_replay(
    monkeypatch: pytest.MonkeyPatch,
    accepted: list[int],
    ranks: list[list[int]],
    expected_compute_rows: list[int],
) -> None:
    logits = torch.tensor(
        [
            [10, 10, 0],
            [3, 2, 1],
            [7, 5, 6],
            [4, 4, 4],
            [8, 6, 4],
            [1, 5, 3],
        ]
    )

    output, model = _execute_unembed(monkeypatch, logits, accepted, ranks)

    assert output.sampled_token_ids == replay_all_rows(logits, ranks, accepted)
    assert model.compute_rows == expected_compute_rows
    assert model.compute_calls == 1
    assert output.req_ids == [f"req-{index}" for index in range(len(ranks))]


def test_unembed_all_rejected_skips_lm_head_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logits = torch.tensor([[3, 2, 1], [2, 1, 0], [1, 0, -1]])
    accepted = [0, 0]
    ranks = [[0, 1], [2]]

    output, model = _execute_unembed(monkeypatch, logits, accepted, ranks)

    assert output.sampled_token_ids == [[], []]
    assert model.compute_calls == 0
    assert model.compute_rows == []
