# SPDX-License-Identifier: Apache-2.0
import importlib
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_map
from mlx_vlm.speculative.cache_state import start_speculative_cache
from test_mlx_lm_mtp_patch import _adapter, generate

import omlx.patches.mlx_lm_mtp as mlx_lm_mtp
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

apply_mlx_vlm_qwen4_exp_compat_patch()
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.fixture(scope="module")
def model():
    apply_qwen35_gdn_prework_patch()
    text = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=256,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=512,
        hc_count=4,
        hc_lowrank=64,
        layer_types=["linear_attention"] * 3 + ["full_attention", "linear_attention"],
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=4,
        eos_token_id=1,
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [6, 5, 5],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    config = qwen4_exp.ModelConfig(
        text_config=text,
        vision_config=None,
        model_type="qwen4_exp",
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=118,
        vision_end_token_id=119,
        vocab_size=128,
    )
    mx.random.seed(3)
    return _half_quantized(language.LanguageModel(text, config))


def _half_quantized(module):
    module.update(
        tree_map(
            lambda x: (
                x.astype(mx.bfloat16) if mx.issubdtype(x.dtype, mx.floating) else x
            ),
            module.parameters(),
        )
    )
    nn.quantize(
        module,
        group_size=64,
        bits=8,
        class_predicate=lambda path, m: (
            isinstance(m, nn.Linear)
            and m.weight.shape[-1] % 64 == 0
            and "ple" not in path
        ),
    )
    module.eval()
    mx.eval(module.parameters())
    return module


@pytest.fixture
def looped(model, monkeypatch):
    """The same model behind the adapter, with its draft head and coarse scan."""
    from test_mlx_lm_mtp_patch import _adapter
    from test_mlx_vlm_qwen4_exp_compat import _make_bound_qwen4_language_model

    monkeypatch.setattr(bg, "_COARSE_MIN_VOCAB", 0)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    mx.random.seed(3)
    lm, owner = _make_bound_qwen4_language_model(model.config)
    _half_quantized(lm)
    _half_quantized(owner.mtp)
    adapter = _adapter(lm)
    adapter._mtp_owner = owner
    assert bg._coarse_draft_head(adapter) is not None
    return adapter


def _arrays(cache):
    out = []
    for c in cache:
        if isinstance(c, language.ArraysCache):
            out += [x for x in c.cache if x is not None]
        else:
            out += [c.keys[..., : c.offset, :], c.values[..., : c.offset, :]]
    return out


def _same(a, b):
    mx.eval(a, b)
    return len(a) == len(b) and all(
        x.dtype == y.dtype and mx.array_equal(x, y).item() for x, y in zip(a, b)
    )


def _verify(lm, tokens, cache):
    set_verify_qmm_armed(True, row_exact=True)
    try:
        return lm(tokens, cache=cache).logits
    finally:
        set_verify_qmm_armed(False)


def _prefilled(lm):
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[5, 9, 11, 20, 7, 33, 41, 2, 90, 13]]), cache=cache).logits)
    return cache


@pytest.mark.parametrize(
    "rows, accepted, ahead",
    [(2, 0, 2), (2, 1, 2), (4, 0, 2), (4, 1, 2), (4, 2, 2), (4, 3, 2)]
    + [(2, 1, 3), (4, 0, 3), (4, 3, 3), (2, 0, 4), (4, 1, 4), (4, 3, 4)],
)
def test_front_equals_the_verify_after_the_host_commit(
    model, monkeypatch, rows, accepted, ahead
):
    window = mx.array([[17, 23, 31, 44]])[:, :rows]
    following = mx.array([[50, 61, 72, 83]])[:, :ahead]

    plain = _prefilled(model)
    transaction = start_speculative_cache(plain, rows)
    mx.eval(_verify(model, window, plain))
    model.rollback_speculative_cache(plain, transaction, accepted, rows)
    committed = [mx.array(x) for x in _arrays(plain)]
    transaction = start_speculative_cache(plain, ahead)
    want = _verify(model, following, plain)
    mx.eval(want)
    model.rollback_speculative_cache(plain, transaction, 0, ahead)

    cache = _prefilled(model)
    transaction = start_speculative_cache(cache, rows)
    _verify(model, window, cache)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        front = model.mtp_verify_front(following, cache, mx.array([accepted]))
    finally:
        set_verify_qmm_armed(False)
    assert front is not None and len(front.caches) == 3
    model.rollback_speculative_cache(cache, transaction, accepted, rows)
    assert _same(_arrays(cache), committed)
    model.mtp_adopt_front(front, cache)
    assert _same(_arrays(cache), committed)

    transaction = start_speculative_cache(cache, ahead)
    token = model.mtp_resume_front(front)
    try:
        ran = []
        layer = language.Qwen4ExpDecoderLayer
        run = layer.__call__
        monkeypatch.setattr(
            layer,
            "__call__",
            lambda self, *a, **k: ran.append(self) or run(self, *a, **k),
        )
        got = _verify(model, following, cache)
    finally:
        model.mtp_clear_front(token)
    assert ran == list(model.model.layers[3:])
    assert _same([got], [want])
    model.rollback_speculative_cache(cache, transaction, 0, ahead)
    assert _same(_arrays(cache), _arrays(plain))


def test_a_front_is_ignored_when_the_cache_moved_on(model):
    cache = _prefilled(model)
    transaction = start_speculative_cache(cache, 2)
    _verify(model, mx.array([[17, 23]]), cache)
    front = model.mtp_verify_front(mx.array([[50, 61]]), cache, mx.array([1]))
    model.rollback_speculative_cache(cache, transaction, 1, 2)
    start_speculative_cache(cache, 2)
    assert not front.resumes(cache, 2)
    model.mtp_adopt_front(front, cache)
    start_speculative_cache(cache, 2)
    assert front.resumes(cache, 2)
    assert not front.resumes(cache, 3)


def test_offloaded_experts_get_no_front(model, monkeypatch):
    cache = _prefilled(model)
    start_speculative_cache(cache, 2)
    _verify(model, mx.array([[17, 23]]), cache)
    switch = type(model.model.layers[0].mlp.switch_mlp)
    monkeypatch.setattr(language, "OffloadSwitchGLU", switch)
    assert model.mtp_verify_front(mx.array([[50, 61]]), cache, mx.array([1])) is None


@pytest.mark.parametrize(
    "depth, fixed, cap", [(1, True, 3), (2, False, 3), (2, True, 1), (2, False, 0)]
)
def test_queued_depths_resume_fronts_and_keep_greedy_output(
    model, monkeypatch, depth, fixed, cap
):
    monkeypatch.setattr(bg, "_LAZY_MAX_DEPTH", cap)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH", depth)
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_DEPTH_FIXED", fixed)
    monkeypatch.setattr(bg, "_COARSE_MIN_VOCAB", 1)

    class Owner:
        mtp = language.Qwen4ExpMTPModule(model.args)

    owner = Owner()
    owner.mtp.update(tree_map(lambda x: x.astype(mx.bfloat16), owner.mtp.parameters()))
    owner.mtp.eval()
    model.bind_mtp_owner(owner)
    adapter = _adapter(model)
    prompt = [5, 9, 11, 20, 7, 33, 41, 2, 90, 13]
    model._omlx_mtp_decode_enabled = False
    expected = generate(adapter, [prompt], [40])[0][0]
    model._omlx_mtp_decode_enabled = True

    script = [(t + (i % 3 == 0)) % 128 for i, t in enumerate(expected)] + [0] * 8
    draft_next = bg._chain_next_drafts

    def scripted(batch, state, hidden, committed, *args, row=None, **kwargs):
        draft_next(batch, state, hidden, committed, *args, row=row, **kwargs)
        kept = row if row is not None else committed.shape[0] - 1
        first = batch._num_tokens[0] + 1 + kept
        width = state.drafts.shape[0]
        state.drafts = mx.take(
            mx.array(script, dtype=mx.uint32), first + mx.arange(width)
        )

    resumed, queued, uncommitted = [], [], []
    install = language._VerifyFront.install
    cycle = bg._run_verify_cycle_chain
    queue = bg._queue_lazy_cycle

    def traced(batch, state, **kwargs):
        before = len(queued)
        cycle(batch, state, **kwargs)
        if len(queued) > before:
            uncommitted.append(state.mtp_cache[0].offset - state.hist_offset)

    monkeypatch.setattr(
        bg, "_queue_lazy_cycle", lambda *args: queued.append(1) or queue(*args)
    )
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", traced)
    monkeypatch.setattr(bg, "_chain_next_drafts", scripted)
    monkeypatch.setattr(
        language._VerifyFront,
        "install",
        lambda front, cache: resumed.append(front) or install(front, cache),
    )
    assert generate(adapter, [prompt], [40])[0][0] == expected
    assert bool(resumed) == (cap >= depth)
    if resumed:
        assert set(uncommitted) == {0}


def _head_arrays(mtp_cache, length):
    return [
        x[..., :length, :] + 0 for c in mtp_cache for x in (c.keys, c.values)
    ]


def _one_step_apart(a, b):
    """Equal up to bfloat16 rounding: a fold of fewer rows rounds differently."""
    return len(a) == len(b) and all(
        mx.allclose(x, y, rtol=0, atol=2**-5).item() for x, y in zip(a, b)
    )


@pytest.mark.parametrize("depth", [2, 3])
def test_queued_chain_drafts_from_the_accepted_row(looped, monkeypatch, depth):
    """A chain queued on a lazy accept count folds every window row and goes on
    from the accepted row: its first draft matches the chain built after the
    host commit for any count, and the whole chain and the head history do bit
    for bit after a full accept."""
    lang = looped._language_model
    width = lang.args.hc_count * lang.args.hidden_size
    gen = SimpleNamespace(
        model=looped, samplers=[lambda lp: mx.argmax(lp, -1)], logits_processors=None
    )
    mx.random.seed(5)
    history = mx.random.normal((1, 6, width)).astype(mx.bfloat16)
    hidden = mx.random.normal((1, 4, width)).astype(mx.bfloat16)
    drafts, anchor = [11, 12, 13], 40
    rows = mx.array(drafts + [anchor], dtype=mx.uint32)

    steps = []
    head = bg._CoarseDraftHead.hidden

    def recorded(self, hidden_states, tokens, cache):
        out = head(self, hidden_states, tokens, cache)
        steps.append((hidden_states, out[1]))
        return out

    monkeypatch.setattr(bg._CoarseDraftHead, "hidden", recorded)

    def primed():
        state = bg._MtpState(uid=0, mtp_cache=looped.make_mtp_cache(), depth=depth)
        seen = mx.array([3, 4, 5, 6, 7, 8], dtype=mx.uint32)
        bg._chain_next_drafts(gen, state, history, seen, None, depth=depth)
        mx.eval(state.drafts)
        bg._mtp_head_trim_to(state.mtp_cache, state.hist_offset)
        return state

    for accepted in range(4):
        want, got = primed(), primed()
        base = want.hist_offset
        committed = mx.array(drafts[:accepted] + [anchor], dtype=mx.uint32)
        bg._chain_next_drafts(
            gen, want, hidden[:, : accepted + 1], committed, None, depth=depth
        )
        queued = mx.where(mx.arange(4) < accepted, rows, mx.array(anchor, mx.uint32))
        steps.clear()
        bg._chain_next_drafts(
            gen, got, hidden, queued, None, depth=depth, row=mx.array([accepted])
        )
        (_, fold), (second, _) = steps[:2]
        assert _same([second], [fold[:, accepted : accepted + 1]])
        assert got.drafts.shape == (depth,)
        assert got.drafts[0].item() == want.drafts[0].item()
        if accepted == 3:
            assert got.drafts.tolist() == want.drafts.tolist()
        kept = base + accepted + 1
        for state in (want, got):
            bg._mtp_head_trim_to(state.mtp_cache, kept)
        ours = _head_arrays(got.mtp_cache, kept)
        theirs = _head_arrays(want.mtp_cache, kept)
        assert (_same if accepted == 3 else _one_step_apart)(ours, theirs)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_queued_cycles_match_the_plain_loop(looped, monkeypatch, depth):
    """Greedy output, every cycle's accepted count and the committed head history
    are those of the loop that drafts after the host commit, for accepted counts
    from none to all. Drafts are scripted from the true continuation with some
    tokens flipped, so both loops verify the same windows."""
    from test_mlx_lm_mtp_patch import generate

    host = looped._language_model
    monkeypatch.setattr(host, "_omlx_mtp_depth", depth, raising=False)
    monkeypatch.setattr(host, "_omlx_mtp_depth_fixed", True, raising=False)
    prompt, limit = [3, 4, 5, 6, 7, 8, 9, 10], 48
    host._omlx_mtp_decode_enabled = False
    expected = generate(looped, [prompt], [limit])[0][0]
    host._omlx_mtp_decode_enabled = True
    script = mx.array(
        [t ^ (i % 5 == 3 or i % 11 == 0) for i, t in enumerate(expected + [0] * 8)],
        dtype=mx.uint32,
    )
    at = {}
    chain = bg._chain_next_drafts

    def scripted_chain(gen_batch, state, hidden_rows, committed, *args, **kwargs):
        row = kwargs.get("row")
        valid = committed.shape[0] if row is None else row + 1
        at["index"], at["step"] = state.hist_offset - len(prompt) + 1 + valid, 0
        return chain(gen_batch, state, hidden_rows, committed, *args, **kwargs)

    def scripted_token(self, source):
        index = mx.array(at["index"] + at["step"]).reshape(1)
        at["step"] += 1
        return mx.take(script, index)

    monkeypatch.setattr(bg, "_chain_next_drafts", scripted_chain)
    monkeypatch.setattr(bg._CoarseDraftHead, "greedy_token", scripted_token)
    cycle, queue = bg._run_verify_cycle_chain, bg._queue_lazy_cycle
    trace, queued = [], []

    def traced(row, state, **kwargs):
        seen = (
            state.drafts.tolist(),
            state.next_main.tolist(),
            state.hist_offset,
            state.verify_front is not None,
            _head_arrays(state.mtp_cache, state.hist_offset),
        )
        accepted = state.stats.accepts
        out = cycle(row, state, **kwargs)
        trace.append(seen + (state.stats.accepts - accepted,))
        return out

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", traced)
    monkeypatch.setattr(
        bg, "_queue_lazy_cycle", lambda *a, **k: queued.append(1) or queue(*a, **k)
    )
    runs = {}
    for lazy_depth in (0, 3):
        monkeypatch.setattr(bg, "_LAZY_MAX_DEPTH", lazy_depth)
        trace.clear()
        queued.clear()
        output = generate(looped, [prompt], [limit])[0][0]
        runs[lazy_depth] = (output, list(trace), len(queued))
    (plain_out, plain, none), (lazy_out, lazy, count) = runs[0], runs[3]
    assert plain_out == expected and lazy_out == expected
    assert none == 0 and count >= len(lazy) - 2
    assert {step[5] for step in plain} == set(range(depth + 1))
    assert len(lazy) == len(plain)
    for a, b in zip(plain, lazy):
        assert a[:3] == b[:3] and a[5] == b[5]
        assert _one_step_apart(a[4], b[4])
    # Every queued cycle but the last hands its verify front to the next one.
    assert sum(step[3] for step in lazy) >= count - 1
    assert not any(step[3] for step in plain)


def test_no_chain_is_queued_after_a_copied_window(looped, monkeypatch):
    """A copied window folds all of its rows into the head, which costs more
    than the queue saves; chain cycles around it still queue."""
    from test_mlx_lm_mtp_patch import generate

    from omlx.patches.mlx_lm_mtp import context_copy

    host = looped._language_model
    prompt, limit = [3, 4, 5, 6, 7, 8, 9, 10], 48
    host._omlx_mtp_decode_enabled = False
    expected = generate(looped, [prompt], [limit])[0][0]
    host._omlx_mtp_decode_enabled = True
    asked = []

    def propose(self, limit):
        asked.append(1)
        done = len(self._ids) - len(prompt)
        copied = list(expected[done : done + min(limit, 7)])
        return copied if len(asked) % 2 and len(copied) >= 2 else []

    monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
    monkeypatch.setattr(context_copy.ContextCopy, "observe", lambda *args: None)
    cycle, queue = bg._run_verify_cycle_chain, bg._queue_lazy_cycle
    copied_windows, queued_after_copy = [], []

    def traced(row, state, **kwargs):
        copied_windows.append(state.copy_drafts)
        return cycle(row, state, **kwargs)

    def queued(gen_batch, state, *args, **kwargs):
        queued_after_copy.append(state.copy_drafts)
        return queue(gen_batch, state, *args, **kwargs)

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", traced)
    monkeypatch.setattr(bg, "_queue_lazy_cycle", queued)
    assert generate(looped, [prompt], [limit])[0][0] == expected
    assert any(copied_windows) and not all(copied_windows)
    assert queued_after_copy and not any(queued_after_copy)
