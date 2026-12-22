# SPDX-License-Identifier: Apache-2.0
import unicodedata

import mlx.core as mx

ALLOWED_LETTERS = ("LATIN", "FULLWIDTH LATIN", "CJK ", "GREEK", "MODIFIER LETTER")


def _foreign(text: str) -> bool:
    for ch in text:
        if (
            ord(ch) >= 0x370
            and unicodedata.category(ch).startswith("L")
            and not unicodedata.name(ch, "").startswith(ALLOWED_LETTERS)
        ):
            return True
    return False


def install(model) -> int:
    inner = getattr(model, "_model", model)
    if type(inner).__name__ != "Qwen3ASRModel":
        return 0
    size = inner.config.text_config.vocab_size
    pieces = inner._tokenizer.batch_decode(
        [[i] for i in range(min(size, len(inner._tokenizer)))]
    )
    banned = [_foreign(p) for p in pieces] + [False] * (size - len(pieces))
    if not any(banned):
        return 0
    mask = mx.array(banned)

    def block_foreign(tokens, logits):
        return mx.where(mask, mx.array(-mx.inf, dtype=logits.dtype), logits)

    original = inner.stream_generate

    def stream_generate(audio, *, logits_processors=None, **kwargs):
        return original(
            audio,
            logits_processors=[block_foreign, *(logits_processors or [])],
            **kwargs,
        )

    inner.stream_generate = stream_generate
    return sum(banned)
