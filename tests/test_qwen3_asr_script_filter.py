# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.engine.qwen3_asr_script_filter import _foreign, install


@pytest.mark.parametrize(
    "text", ["タイミング", "ジョ", "ーション", "あ", "안녕", "привет", "مرحبا", "々"]
)
def test_foreign_scripts_are_blocked(text):
    assert _foreign(text)


@pytest.mark.parametrize(
    "text",
    [
        "。",
        "，",
        "？",
        "、",
        "timing",
        " Källa",
        "ö",
        "Å",
        "μ",
        "π",
        "°",
        "中文",
        "<|im_end|>",
        "�",
        "１２",
    ],
)
def test_chinese_english_and_symbols_are_kept(text):
    assert not _foreign(text)


class _Tokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def __len__(self):
        return len(self.pieces)

    def batch_decode(self, ids):
        return [self.pieces[i[0]] for i in ids]


class Qwen3ASRModel:
    def __init__(self, pieces, vocab_size):
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(vocab_size=vocab_size)
        )
        self._tokenizer = _Tokenizer(pieces)
        self.calls = []

    def stream_generate(self, audio, *, logits_processors=None, **kwargs):
        self.calls.append(logits_processors)
        return iter(())


def test_install_masks_only_foreign_tokens_and_keeps_other_logits_exact():
    inner = Qwen3ASRModel(["好", "timing", "タイミング", "吧", "안"], vocab_size=7)
    assert install(SimpleNamespace(_model=inner)) == 2

    list(inner.stream_generate("a.wav", language="Chinese"))
    (processors,) = inner.calls
    logits = mx.array([[0.5, 3.0, 9.0, 1.25, 8.0, 2.0, -1.0]], dtype=mx.bfloat16)
    out = processors[0](None, logits)

    assert out.dtype == mx.bfloat16
    assert out[0, 2].item() == float("-inf") and out[0, 4].item() == float("-inf")
    kept = [0, 1, 3, 5, 6]
    assert mx.array_equal(out[0, kept], logits[0, kept]).item()
    assert mx.argmax(out, axis=-1).item() == 1


def test_install_keeps_callers_processors():
    inner = Qwen3ASRModel(["タ"], vocab_size=1)
    install(SimpleNamespace(_model=inner))
    own = object()
    list(inner.stream_generate("a.wav", logits_processors=[own]))
    assert inner.calls[0][1] is own


def test_other_models_are_left_alone():
    model = SimpleNamespace(_model=SimpleNamespace(stream_generate=None))
    assert install(model) == 0
    assert model._model.stream_generate is None
