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

from vllm.config.lwd.topology import LwdConnectionId  # noqa: E402

from vllm_ascend.worker.lwd_edge_model.lwd_edge_execution import (  # noqa: E402
    LwdEdgeExecutionMixin,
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
    *,
    req_ids: list[str] | None = None,
    hidden_rows: int | None = None,
) -> tuple[SimpleNamespace, _UnembedModel, SimpleNamespace]:
    if req_ids is None:
        req_ids = [f"req-{index}" for index in range(len(ranks))]
    if hidden_rows is None:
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
    staging = SimpleNamespace(configs=[], rows=[])

    def fake_staging(
        name: str, *, dtype: torch.dtype, min_capacity: int, device_mirror: bool = True
    ) -> SimpleNamespace:
        assert device_mirror
        staging.configs.append((name, dtype, min_capacity))

        def stage_to_device(values: list[int], count: int) -> torch.Tensor:
            assert count == len(values)
            staging.rows.append(list(values))
            return torch.tensor(values, dtype=torch.int64)

        return SimpleNamespace(stage_to_device=stage_to_device)

    runner._lwd_staging = fake_staging
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: object()), raising=False)
    batch_meta = SimpleNamespace(
        req_ids=req_ids,
        num_accept_tokens=accepted,
        top_id_ths=ranks,
        recv_num_elements=hidden_states.numel(),
        connection_id=LwdConnectionId(0, 0, 0),
    )
    return runner.execute_lwd_unembed(7, batch_meta), model, staging


def _old_rank_replay(
    logits: torch.Tensor,
    accepted: list[int],
    ranks: list[list[int]],
) -> list[list[int]]:
    flat_ids = select_token_batch(logits, [rank for request_ranks in ranks for rank in request_ranks])
    output = []
    offset = 0
    for count, request_ranks in zip(accepted, ranks):
        output.append(flat_ids[offset : offset + count])
        offset += len(request_ranks)
    return output


@pytest.mark.parametrize(
    ("accepted", "ranks"),
    [
        ([2, 2], [[0, 1], [2, 0]]),
        ([2, 0, 2], [[0, 2, 1], [1], [2, 0, 3, 1]]),
        ([0, 0, 0], [[1], [0, 2], [1]]),
    ],
    ids=["all-accepted", "partial-variable-with-zero", "all-zero"],
)
def test_unembed_replays_only_accepted_prefix_rows(
    monkeypatch: pytest.MonkeyPatch,
    accepted: list[int],
    ranks: list[list[int]],
) -> None:
    logits = torch.tensor(
        [
            [9, 9, 1, 0],
            [0, 3, 3, 2],
            [4, 1, 4, 0],
            [7, 6, 5, 4],
            [2, 2, 2, 2],
            [8, 0, 8, 1],
            [1, 5, 3, 5],
            [6, 4, 2, 0],
        ]
    )

    index_select_rows = []
    native_index_select = torch.Tensor.index_select

    def recording_index_select(input: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
        assert dim == 0
        index_select_rows.append(index.tolist())
        return native_index_select(input, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", recording_index_select)
    output, model, staging = _execute_unembed(monkeypatch, logits, accepted, ranks)

    assert output.sampled_token_ids == _old_rank_replay(logits, accepted, ranks)
    expected_rows = []
    offset = 0
    for count, request_ranks in zip(accepted, ranks):
        expected_rows.extend(range(offset, offset + count))
        offset += len(request_ranks)
    assert model.compute_rows == expected_rows
    assert model.compute_calls == (1 if any(accepted) else 0)
    if expected_rows and len(expected_rows) != offset:
        assert staging.configs == [("unembed_accepted_rows", torch.int64, 1024)]
        assert staging.rows == [expected_rows]
        assert index_select_rows == [expected_rows]
    else:
        assert staging.configs == []
        assert index_select_rows == []
    assert output.req_ids == [f"req-{index}" for index in range(len(ranks))]
    assert output.req_id_to_index == {req_id: index for index, req_id in enumerate(output.req_ids)}


@pytest.mark.parametrize(
    ("accepted", "ranks", "req_ids", "hidden_rows", "match"),
    [
        ([-1], [[0]], None, None, "invalid accepted count"),
        ([2], [[0]], None, None, "invalid accepted count"),
        ([1, 1], [[0], [1]], None, 3, "row mismatch"),
        ([1], [[0], [1]], None, None, "one accepted count and rank list per request"),
        ([1, 1], [[0]], None, None, "one accepted count and rank list per request"),
    ],
    ids=["negative", "over-segment", "hidden-row-mismatch", "missing-count", "missing-ranks"],
)
def test_unembed_rejects_malformed_accepted_metadata(
    monkeypatch: pytest.MonkeyPatch,
    accepted: list[int],
    ranks: list[list[int]],
    req_ids: list[str] | None,
    hidden_rows: int | None,
    match: str,
) -> None:
    logits = torch.zeros((3, 4))
    with pytest.raises(ValueError, match=match):
        _execute_unembed(
            monkeypatch,
            logits,
            accepted,
            ranks,
            req_ids=req_ids,
            hidden_rows=hidden_rows,
        )
