# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from omlx.utils.hardware import get_apple_gpu_generation

from . import m5_gather_qmm_nax as _nax

logger = logging.getLogger(__name__)

_DISABLED = False
_M4_GENERATION = 16
_TILE_ROWS = 32
_MIN_EXPERTS = 8

_MLX_HEADERS = (
    "mlx/backend/metal/kernels/steel/gemm/gemm.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized.h",
)

_OFFSETS_SOURCE = """
    const uint expert = thread_position_in_grid.x;
    int low = 0, high = idx_shape[0];
    while (low < high) {
        const int middle = (low + high) / 2;
        if (idx[middle] < expert) low = middle + 1; else high = middle;
    }
    offsets[expert] = low;
"""

_TILE_HEADER = """
template <typename T, int GS, int BITS, int ROWS, int BN>
METAL_FUNC void omlx_expert_tile(
    const device T* x,
    const device uint8_t* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const int N,
    const int K,
    const short rows,
    const int rows_left,
    const uint sg,
    const uint lane) {
  constexpr int BK = 32, PAD = BK + 16 / sizeof(T);
  constexpr int LOAD = ROWS == 24 ? 32 : ROWS;
  thread mlx::steel::BlockMMA<T, T, ROWS, BN, BK, 1, 2, false, true, PAD, PAD> mma(sg, lane);
  thread mlx::steel::BlockLoader<T, LOAD, BK, PAD, 1, 64> loader_x(x, K, Xs, sg, lane);
  thread QuantizedBlockLoader<T, BN, BK, PAD, true, 64, GS, BITS> loader_w(
      w, scales, biases, K, Ws, sg, lane);
  if (rows_left >= LOAD) {
    gemm_loop_aligned(Xs, Ws, mma, loader_x, loader_w, K / BK);
  } else {
    gemm_loop_unaligned<false, true, true>(
        Xs, Ws, mma, loader_x, loader_w, K / BK, rows, BN, BK);
  }
  if (rows == ROWS) {
    mma.store_result(y, N);
  } else {
    mma.store_result_safe(y, N, short2(BN, rows));
  }
}
"""

_TILES_SOURCE = """
    threadgroup T Xs[32 * (32 + 16 / sizeof(T))];
    threadgroup T Ws[BN * (32 + 16 / sizeof(T))];
    const int M = x_shape[0], K = x_shape[2], E = w_shape[0], N = w_shape[1];
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    int row, expert;
    short rows;
    if (!schedule_row_tile<32>(
            offsets, E, M, threadgroup_position_in_grid.y, lane, row, expert, rows)) {
        return;
    }
    const size_t column = threadgroup_position_in_grid.x * BN;
    const size_t output = size_t(expert) * N + column;
    const device T* tile_x = x + size_t(row) * K;
    const device uint8_t* tile_w = (const device uint8_t*)w + output * (K * BITS / 8);
    const device T* tile_scales = scales + output * (K / GS);
    const device T* tile_biases = biases + output * (K / GS);
    device T* tile_y = y + size_t(row) * N + column;
    if (rows <= 8) {
        omlx_expert_tile<T, GS, BITS, 8, BN>(
            tile_x, tile_w, tile_scales, tile_biases, tile_y, Xs, Ws, N, K, rows, M - row, sg, lane);
    } else if (rows <= 16) {
        omlx_expert_tile<T, GS, BITS, 16, BN>(
            tile_x, tile_w, tile_scales, tile_biases, tile_y, Xs, Ws, N, K, rows, M - row, sg, lane);
    } else if (rows <= 24) {
        omlx_expert_tile<T, GS, BITS, 24, BN>(
            tile_x, tile_w, tile_scales, tile_biases, tile_y, Xs, Ws, N, K, rows, M - row, sg, lane);
    } else {
        omlx_expert_tile<T, GS, BITS, 32, BN>(
            tile_x, tile_w, tile_scales, tile_biases, tile_y, Xs, Ws, N, K, rows, M - row, sg, lane);
    }
"""


def enabled() -> bool:
    return not _DISABLED and get_apple_gpu_generation() == _M4_GENERATION


@cache
def _kernels():
    header = _nax._read_mlx_headers(_MLX_HEADERS)
    if header is None:
        return None
    offsets = mx.fast.metal_kernel(
        name="omlx_expert_offsets",
        input_names=["idx"],
        output_names=["offsets"],
        source=_OFFSETS_SOURCE,
    )
    tiles = mx.fast.metal_kernel(
        name="omlx_expert_row_tiles",
        input_names=["x", "w", "scales", "biases", "offsets"],
        output_names=["y"],
        header=header + _TILE_HEADER,
        source=_TILES_SOURCE,
    )
    return offsets, tiles


def _launch(x, w, scales, biases, indices, group_size, bits, columns, stream):
    kernels = _kernels()
    if kernels is None:
        return None
    offsets_kernel, tiles_kernel = kernels
    kw = {} if stream is None else {"stream": stream}
    rows, (experts, outputs) = x.shape[0], w.shape[:2]
    offsets = offsets_kernel(
        inputs=[indices],
        grid=(experts, 1, 1),
        threadgroup=(min(experts, 256), 1, 1),
        output_shapes=[(experts,)],
        output_dtypes=[mx.int32],
        **kw,
    )[0]
    tiles = min(rows, (rows + _TILE_ROWS - 1) // _TILE_ROWS + experts - 1)
    return tiles_kernel(
        inputs=[x, w, scales, biases, offsets],
        template=[
            ("T", x.dtype),
            ("GS", group_size),
            ("BITS", bits),
            ("BN", columns),
        ],
        grid=(outputs // columns * 32, tiles * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(rows, 1, outputs)],
        output_dtypes=[x.dtype],
        **kw,
    )[0]


def _self_test(key):
    _, dtype, bits, group_size, columns = key
    try:
        w, scales, biases, _, x, indices = _nax._canary_problem(
            dtype, "affine", bits, group_size, 128, 256
        )
        out = _launch(x, w, scales, biases, indices, group_size, bits, columns, None)
        ok = out is not None and _nax._bits_equal(
            out,
            _nax._stock_gather_qmm()(
                x,
                w,
                scales,
                biases,
                rhs_indices=indices,
                transpose=True,
                group_size=group_size,
                bits=bits,
                sorted_indices=True,
            ),
        )
    except Exception as e:  # noqa: BLE001
        if "transformation" in str(e):
            return None
        logger.warning("32-row expert tiles self-test raised for %s: %s", key, e)
        return False
    if not ok:
        logger.warning("32-row expert tiles disabled for %s: not bit-identical", key)
    return ok


def sorted_gather_qmm(
    x, w, scales, biases, indices, *, group_size, bits, mode="affine", stream=None
):
    if mode != "affine" or not _nax.supports(
        x, w, scales, biases, indices, group_size, bits, mode
    ):
        return None
    if w.shape[0] < _MIN_EXPERTS:
        return None
    columns = 64 if x.shape[2] < 1024 and w.shape[1] % 64 == 0 else 32
    key = ("row_tiles", x.dtype, bits, group_size, columns)
    if not _nax._checked(key, _self_test):
        return None
    return _launch(x, w, scales, biases, indices, group_size, bits, columns, stream)
