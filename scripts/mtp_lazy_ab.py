# SPDX-License-Identifier: Apache-2.0
"""A/B the early MTP draft queue (batch_generator._LAZY_MAX_DEPTH 0 vs 3) on this machine.

Starts one isolated server on port 8211 with a copy of the model's live settings, flips
the switch between requests, and prints every run's decode speed and whether the
outputs match. The live oMLX service must not have a model loaded while this runs.

usage: .venv/bin/python scripts/mtp_lazy_ab.py --model <name> [--model-dir DIR]
           [--runs 3] [--max-tokens 512] [--think] [--force]
"""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8211
BOOT = """
import os, sys, threading, time
def _ctl():
    path, last = os.environ['LAZY_CTL'], None
    while True:
        time.sleep(0.02)
        try:
            want = open(path).read().strip()
        except OSError:
            continue
        mod = sys.modules.get('omlx.patches.mlx_lm_mtp.batch_generator')
        if not want or want == last or mod is None:
            continue
        mod._LAZY_MAX_DEPTH = int(want.split()[1])
        open(path + '.ack', 'w').write(want)
        last = want
threading.Thread(target=_ctl, daemon=True).start()
from omlx.cli import main
sys.argv[0] = 'omlx'
main()
"""
CODE_TASK = (
    "Above is `omlx/utils/tokenizer.py`.\n\n"
    "Task: write a pytest module `tests/test_tokenizer_helpers.py` that tests the small "
    "helper functions of this file. Cover the normal cases and the edge cases visible in "
    "the code (missing attributes, wrong types, config overrides, unreadable or invalid "
    "JSON). Use `tmp_path` and small stub objects, not real models. Output only the "
    "complete Python file."
)
ZH_TASK = (
    "以上是 omlx 项目的一部分源码。\n\n"
    "任务: 用中文写一份技术说明。先用一段话概括这部分代码的职责, 再逐个说明其中最重要的"
    "类和函数各自做什么、彼此怎样调用, 最后指出三处可以改进的地方并说明理由。"
    "只输出说明正文, 不要输出代码。"
)


def prompts():
    code = (ROOT / "omlx/utils/tokenizer.py").read_text(encoding="utf-8")
    pool = (ROOT / "omlx/engine_pool.py").read_text(encoding="utf-8")
    return [
        ("code_6k", f"```python\n{code[:26000]}\n```\n\n{CODE_TASK}"),
        ("code_1k", f"```python\n{code[:3600]}\n```\n\n{CODE_TASK}"),
        ("zh_6k", f"```python\n{pool[:24000]}\n```\n\n{ZH_TASK}"),
    ]


def model_dirs(args):
    if args.model_dir:
        return args.model_dir
    data = json.loads((Path.home() / ".omlx/settings.json").read_text())
    model = data.get("model", {})
    dirs = model.get("model_dirs") or ([model["model_dir"]] if model.get("model_dir") else [])
    if not dirs:
        return str(Path.home() / ".omlx/models")
    return ",".join(dirs)


def live_model_loaded():
    for port in (8200, 8000):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                pool = json.loads(r.read()).get("engine_pool") or {}
            return port, pool.get("current_model_memory", 0)
        except (OSError, ValueError):
            continue
    return None, 0


def switch(ctl, seq, cap):
    want = f"{seq} {cap}"
    Path(ctl).write_text(want)
    ack = Path(ctl + ".ack")
    for _ in range(1500):
        try:
            if ack.read_text() == want:
                return
        except OSError:
            pass
        time.sleep(0.02)
    raise SystemExit("switch not acknowledged (is this the branch with _LAZY_MAX_DEPTH?)")


def ask(model, prompt, max_tokens, think):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 7,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer bench"},
    )
    first = last = usage = None
    text = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text.append(piece)
    n_out = usage["completion_tokens"]
    speed = (n_out - 1) / (last - first) if last and first and last > first else 0.0
    sha = hashlib.sha256("".join(text).encode()).hexdigest()[:12]
    return speed, sha, usage.get("prompt_tokens"), n_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--force", action="store_true", help="skip the loaded-model check")
    args = ap.parse_args()

    port, loaded = live_model_loaded()
    if loaded > 2 * 2**30 and not args.force:
        raise SystemExit(
            f"the oMLX service on port {port} holds {loaded / 2**30:.1f} GB of models; "
            "unload them (or stop the service) first, this test loads its own copy "
            "(--force skips this check)"
        )
    live = json.loads((Path.home() / ".omlx/model_settings.json").read_text())
    if args.model not in live["models"]:
        raise SystemExit(f"{args.model} not in model_settings.json: {sorted(live['models'])}")
    entry = live["models"][args.model]
    print("model", args.model, {k: entry.get(k) for k in ("mtp_enabled", "qwen4_ple_ssd_offload")})

    home = tempfile.mkdtemp(prefix="omlx-lazy-ab-")
    (Path(home) / "model_settings.json").write_text(
        json.dumps({"version": live.get("version", 4), "models": {args.model: entry}})
    )
    ctl = home + "/lazy.ctl"
    log_path = Path(tempfile.gettempdir()) / "omlx-lazy-ab-server.log"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "LAZY_CTL": ctl}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-c", BOOT, "serve", "--model-dir", model_dirs(args),
             "--host", "127.0.0.1", "--port", str(PORT), "--base-path", home,
             "--api-key", "bench", "--headless"],
            cwd=ROOT, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        )
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise SystemExit(f"server exited early, see {log_path}")
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/models",
                    headers={"Authorization": "Bearer bench"},
                )
                urllib.request.urlopen(req, timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit(f"server did not start, see {log_path}")
        ask(args.model, "Say hello in three sentences.", 48, False)
        seq, rows = 0, []
        for pi, (name, prompt) in enumerate(prompts()):
            ask(args.model, prompt, 8, args.think)
            off, ext, shas = [], [], set()
            for run in range(args.runs):
                order = [(0, off), (3, ext)] if (pi + run) % 2 == 0 else [(3, ext), (0, off)]
                for cap, sink in order:
                    seq += 1
                    switch(ctl, seq, cap)
                    speed, sha, n_prompt, n_out = ask(
                        args.model, prompt, args.max_tokens, args.think
                    )
                    sink.append(speed)
                    shas.add(sha)
            a, b = statistics.median(off), statistics.median(ext)
            rows.append((name, n_prompt, off, ext, a, b, len(shas) == 1))
            print(
                f"{name:8s} prompt {n_prompt:6d}  off {' '.join(f'{x:6.1f}' for x in off)}"
                f"  ext {' '.join(f'{x:6.1f}' for x in ext)}"
                f"  median {a:6.1f} -> {b:6.1f} ({(b / a - 1) * 100:+.1f}%)"
                f"  outputs {'same' if len(shas) == 1 else 'DIFFER'}",
                flush=True,
            )
        print("all outputs same:", all(r[-1] for r in rows))
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(home, ignore_errors=True)


main()
