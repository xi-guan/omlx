# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import omlx.patches.gather_row_tiles as row_tiles
import omlx.patches.m5_gather_qmm as patch_mod
from omlx.patches import m5_gather_qmm_nax as nax

pytestmark = pytest.mark.skipif(
    not row_tiles.enabled(), reason="32-row expert tiles run on M4 GPUs only"
)


def _problem(
    counts, outputs=128, inputs=256, bits=4, group_size=64, dtype=mx.bfloat16, experts=8
):
    counts = counts + [0] * (experts - len(counts))
    rng = np.random.default_rng(len(counts) + outputs + bits)
    w, scales, biases = mx.quantize(
        mx.array(rng.normal(size=(len(counts), outputs, inputs)) * 0.05).astype(dtype),
        group_size=group_size,
        bits=bits,
    )
    indices = mx.array(np.repeat(np.arange(len(counts)), counts).astype(np.uint32))
    x = mx.array(rng.normal(size=(indices.size, 1, inputs))).astype(dtype)
    return (x, w, scales, biases), indices, {"group_size": group_size, "bits": bits}


def _stock(args, indices, kw):
    return nax._stock_gather_qmm()(
        *args, rhs_indices=indices, sorted_indices=True, **kw
    )


def _spy(monkeypatch, module):
    seen = []
    kernel = module.sorted_gather_qmm

    def spy(*args, **kw):
        seen.append(kw)
        return kernel(*args, **kw)

    monkeypatch.setattr(module, "sorted_gather_qmm", spy)
    return seen


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
@pytest.mark.parametrize(
    "outputs,inputs,columns", [(128, 256, 64), (96, 256, 32), (64, 1024, 32)]
)
@pytest.mark.parametrize(
    "counts",
    [
        [32, 64, 128],
        [1, 8, 9, 16, 17, 24, 25, 31, 33],
        [0, 200, 0, 0, 3, 0],
        [40] * 33 + [7],
    ],
)
def test_bits_equal_stock(monkeypatch, bits, outputs, inputs, columns, counts):
    widths = []
    launch = row_tiles._launch

    def spy(*args):
        widths.append(args[7])
        return launch(*args)

    args, indices, kw = _problem(counts, outputs, inputs, bits)
    row_tiles.sorted_gather_qmm(*args, indices, **kw)
    monkeypatch.setattr(row_tiles, "_launch", spy)
    out = row_tiles.sorted_gather_qmm(*args, indices, **kw)
    assert widths == [columns]
    assert nax._bits_equal(out, _stock(args, indices, kw))


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_bits_equal_stock_other_formats(group_size, dtype):
    args, indices, kw = _problem([50, 3, 70], group_size=group_size, dtype=dtype)
    out = row_tiles.sorted_gather_qmm(*args, indices, **kw)
    assert nax._bits_equal(out, _stock(args, indices, kw))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("last", [1, 7, 15, 20, 31, 32])
def test_reads_nothing_past_the_last_row_or_expert(bad, last):
    (x, w, scales, biases), indices, kw = _problem([40, 9, last])
    clean = _stock((x, w, scales, biases), indices, kw)

    def padded(a, value, n):
        extra = mx.full((n, *a.shape[1:]), value, dtype=a.dtype)
        return mx.concatenate([a, extra])[: a.shape[0]]

    args = (
        padded(x, bad, 32),
        padded(w, 0xFFFFFFFF, 1),
        padded(scales, bad, 1),
        padded(biases, bad, 1),
    )
    out = row_tiles.sorted_gather_qmm(*args, indices, **kw)
    assert nax._bits_equal(out, clean)


def test_a_bad_row_stays_in_its_row():
    (x, *weights), indices, kw = _problem([20, 12, 40])
    clean = _stock((x, *weights), indices, kw)
    x[20] = float("nan")
    out = row_tiles.sorted_gather_qmm(x, *weights, indices, **kw)
    assert nax._bits_equal(out[:20], clean[:20])
    assert nax._bits_equal(out[21:], clean[21:])
    assert mx.isnan(out[20]).all().item()


def test_sorted_calls_take_the_tiles(monkeypatch):
    seen = _spy(monkeypatch, row_tiles)
    args, indices, kw = _problem([40, 9, 60])
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert len(seen) == 1
    assert nax._bits_equal(out, _stock(args, indices, kw))


@pytest.mark.parametrize("generation", [0, 13, 14, 15, 17])
def test_other_gpus_keep_stock(monkeypatch, generation):
    seen = _spy(monkeypatch, row_tiles)
    monkeypatch.setattr(row_tiles, "get_apple_gpu_generation", lambda: generation)
    args, indices, kw = _problem([40, 9, 60])
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert not seen
    assert nax._bits_equal(out, _stock(args, indices, kw))


def test_switch_keeps_stock(monkeypatch):
    seen = _spy(monkeypatch, row_tiles)
    monkeypatch.setattr(row_tiles, "_DISABLED", True)
    args, indices, kw = _problem([40, 9, 60])
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert not seen
    assert nax._bits_equal(out, _stock(args, indices, kw))


def test_unsorted_and_short_runs_keep_stock(monkeypatch):
    seen = _spy(monkeypatch, row_tiles)
    args, indices, kw = _problem([40, 9, 60])
    mx.eval(mx.gather_qmm(*args, rhs_indices=indices, **kw))
    args, indices, kw = _problem([3] * 8)
    mx.eval(mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw))
    assert not seen


def test_fewer_than_eight_experts_keep_stock():
    args, indices, kw = _problem([40, 9, 60], experts=3)
    assert row_tiles.sorted_gather_qmm(*args, indices, **kw) is None
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert nax._bits_equal(out, _stock(args, indices, kw))


def test_unsupported_bits_and_mode_keep_stock():
    args, indices, kw = _problem([40, 9, 60], bits=3)
    assert row_tiles.sorted_gather_qmm(*args, indices, **kw) is None
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert nax._bits_equal(out, _stock(args, indices, kw))

    (x, *_), indices, _ = _problem([40, 9, 60])
    w, scales = mx.quantize(
        mx.random.normal((8, 128, 256)).astype(mx.bfloat16), mode="mxfp4"
    )
    kw = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    assert row_tiles.sorted_gather_qmm(x, w, scales, None, indices, **kw) is None
    out = mx.gather_qmm(x, w, scales, rhs_indices=indices, sorted_indices=True, **kw)
    assert nax._bits_equal(out, _stock((x, w, scales), indices, kw))


@pytest.mark.parametrize("failure", ["no_headers", "raises", "wrong_bits"])
def test_failed_self_test_keeps_stock(monkeypatch, failure):
    launch, launches = row_tiles._launch, []

    def broken(*args):
        launches.append(args)
        if failure == "raises":
            raise RuntimeError("kernel does not compile")
        return None if failure == "no_headers" else launch(*args) + 1

    monkeypatch.setattr(nax, "_verified", {})
    monkeypatch.setattr(row_tiles, "_launch", broken)
    args, indices, kw = _problem([40, 9, 60])
    for _ in range(2):
        out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
        assert nax._bits_equal(out, _stock(args, indices, kw))
    assert len(launches) == 1


def test_tensor_unit_hosts_keep_their_kernel(monkeypatch):
    tiles, tensor_units = _spy(monkeypatch, row_tiles), []
    args, indices, kw = _problem([40, 9, 60])
    expected = _stock(args, indices, kw)
    monkeypatch.setattr(patch_mod, "_on_nax_host", lambda: True)
    monkeypatch.setattr(
        nax,
        "sorted_gather_qmm",
        lambda *a, **k: tensor_units.append(k) or expected,
    )
    out = mx.gather_qmm(*args, rhs_indices=indices, sorted_indices=True, **kw)
    assert out is expected
    assert len(tensor_units) == 1 and not tiles
