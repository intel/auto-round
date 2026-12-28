#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Qwen3-8B W4A16 benchmark for ARK NUMA-TP (CPU, int4 WOQ).

This is the model-level counterpart of the C++ GEMV benchmarks: it loads a real
quantized Qwen3-8B W4A16 checkpoint through ``AutoModelForCausalLM`` ->
``auto_round_kernel`` ``QuantLinear`` layers and measures prefill / decode with
the NUMA-TP switch on and off.

The NUMA-TP path is wired into ``QuantLinear.forward`` (``qlinear.py``): on a
multi-NUMA-node host, ``set_tp()`` enables it before the model is loaded
(``QuantLinear.post_init`` packs the per-node B shards once at load time), and
``forward`` routes m <= 4 to ``tp_woq_run``.  Prefill (m > 4) stays on the
single-node ``woqgemm`` path.

TP runs on the *shared OpenMP pool* (the same pool torch and the bestla kernels
use), so the thread count is whatever the process already configured --
``OMP_NUM_THREADS`` / ``torch.set_num_threads``.  Use 44 or 66 threads on a
3-node / 66-core host so the worker placement spans all NUMA nodes; TP-on and
TP-off are always compared at the *same* thread count (each mode runs in its
own subprocess to avoid any pool-state carry-over).

Run (multi-NUMA-node Intel CPU host with ``auto_round_kernel`` CPU installed):

    # quantize Qwen/Qwen3-8B to W4A16 (no-zp) once, then compare TP off vs on
    OMP_NUM_THREADS=44 python examples/ark_tp_qwen3_8b.py --quantized-dir ./qwen3-8b-ark

    # reuse an already saved checkpoint
    OMP_NUM_THREADS=44 python examples/ark_tp_qwen3_8b.py \\
        --skip-quantize --quantized-dir ./qwen3-8b-ark

    # a single mode (e.g. TP on only):
    OMP_NUM_THREADS=44 python examples/ark_tp_qwen3_8b.py \\
        --skip-quantize --quantized-dir ./qwen3-8b-ark --mode on
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import torch

DEFAULT_PROMPT = (
    "In 1: Explain the difference between NumPy array multiplication and "
    "matrix multiplication, and show a minimal code example. Reply in three "
    "short paragraphs."
)


# ---------------------------------------------------------------------------
# quantization / loading
# ---------------------------------------------------------------------------
def quantize(model, tokenizer, outdir, alg):
    """Quantize to W4A16 int4 (group_size=128, sym) in the no-zp format that the
    ARK CPU backend consumes, and return the saved checkpoint directory.

    ``format="auto_round:gptqmodel"`` is the GPTQ no-zp packing (no ``qzeros``),
    which selects the ``auto_round_kernel`` backend (``QuantLinear``) rather
    than the ``_zp`` variant -- ``QuantLinearGPTQ`` re-packs with ``qzeros`` and
    the NUMA-TP path is built for the plain no-zp ``QuantLinear``.
    """
    from auto_round import AutoRound

    ar = AutoRound(
        model=model,
        tokenizer=tokenizer,
        scheme="W4A16",
        alg_configs=alg or "rtn",
        group_size=128,
        sym=True,
        nsamples=8,
        batch_size=1,
        seqlen=512,
        low_cpu_mem_usage=False,
        low_gpu_mem_usage=False,
        enable_torch_compile=False,
        device_map="cpu",
        calibration_data_device="cpu",
    )
    _, folders = ar.quantize_and_save(outdir, format="auto_round:gptqmodel", inplace=True)
    saved = folders[0] if isinstance(folders, (list, tuple)) else folders
    return os.path.abspath(saved)


def resolve_checkpoint(path):
    """Accept either the saved folder itself or a parent holding one."""
    if os.path.isfile(os.path.join(path, "config.json")):
        return os.path.abspath(path)
    cands = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(path, "**", "config.json"), recursive=True))
    if not cands:
        raise FileNotFoundError(f"no quantized checkpoint (config.json) found under {path}")
    # shallowest candidate wins (the exporter can nest one level down)
    candidates = sorted(set(cands), key=lambda d: (d.count(os.sep), d))
    return os.path.abspath(candidates[0])


def load_model(saved, mode, tp_threads):
    """Load the quantized model. ``mode`` controls whether NUMA-TP is prepared:
    ``off`` reports TP as unsupported so ``QuantLinear.post_init`` creates no
    TP handle (plain single-node path); ``on`` calls ``set_tp()`` first so each
    layer packs its per-node B shards at load time."""
    import auto_round_kernel as ark
    from transformers import AutoModelForCausalLM

    if mode == "on":
        ark.set_tp(tp_threads)
    else:
        # no TP handle, no pinning -- the plain single-node woqgemm path
        ark.tp_woq_supported = lambda: 0

    model = AutoModelForCausalLM.from_pretrained(
        saved, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
    )
    n_tp = sum(1 for m in model.modules() if getattr(m, "_tp_handle", None) not in (None, -1))
    return model, ark, n_tp


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------
def prefill_seconds(model, inputs):
    """One forward pass over the whole prompt, no decode."""
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(**inputs)
    return time.perf_counter() - t0, out.logits[0, -1, :8].float().tolist()


def decode_seconds_per_token(model, ids, n_decode, keep_tokens=False):
    """Average seconds/token over ``n_decode`` autoregressive steps."""
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=ids, max_new_tokens=n_decode, do_sample=False, use_cache=True)
    dt = (time.perf_counter() - t0) / max(n_decode, 1)
    tokens = out[0, ids.shape[1] :].tolist() if keep_tokens else None
    return dt, tokens


def _loadavg():
    """1-minute load average; record it so contested measurements are visible."""
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def run_mode(saved, mode, args):
    """Benchmark one mode and return a result dict."""
    load0 = _loadavg()
    model, ark, n_tp = load_model(saved, mode, args.tp_threads)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(saved, trust_remote_code=True)
    long_enc = tok(DEFAULT_PROMPT * 16, return_tensors="pt")
    short_enc = tok(DEFAULT_PROMPT, return_tensors="pt")
    ids = short_enc["input_ids"]

    info = {
        "mode": mode,
        "torch_threads": torch.get_num_threads(),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "tp_supported": int(ark.tp_woq_supported()),
        "num_nodes": int(ark.tp_woq_num_nodes()),
        "tl_layers": n_tp,
        "long_tokens": int(long_enc["input_ids"].shape[1]),
        "short_tokens": int(ids.shape[1]),
        "load_start": load0,
    }
    print(
        f"[{mode}] threads={info['torch_threads']} tp_supported={info['tp_supported']} "
        f"nodes={info['num_nodes']} tp_layers={n_tp} load={load0:.2f}",
        flush=True,
    )

    # warmup
    prefill_seconds(model, long_enc)
    decode_seconds_per_token(model, ids, 2)

    pf = sorted(prefill_seconds(model, long_enc)[0] for _ in range(args.n_reps))
    dc = sorted(decode_seconds_per_token(model, ids, args.n_decode)[0] for _ in range(args.n_reps))
    _, tokens = decode_seconds_per_token(model, ids, args.n_decode, keep_tokens=True)
    _, logits = prefill_seconds(model, long_enc)

    info.update(
        {
            "prefill_s_best": pf[0],
            "prefill_s_med": pf[len(pf) // 2],
            "decode_spt_best": dc[0],
            "decode_spt_med": dc[len(dc) // 2],
            "tokens": tokens,
            "logits8": logits,
            "load_end": _loadavg(),
        }
    )
    print(
        f"[{mode}] prefill {pf[0]:.3f}s  decode {dc[0] * 1000:.2f} ms/token  " f"load_end={info['load_end']:.2f}",
        flush=True,
    )
    return info


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _ensure_checkpoint(args):
    """Return the checkpoint dir, quantizing the base model first if needed."""
    if args.skip_quantize:
        return resolve_checkpoint(args.quantized_dir)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[0] quantizing {args.model} -> {args.quantized_dir} (W4A16, no-zp)", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
    )
    saved = quantize(model, tok, args.quantized_dir, args.alg)
    del model
    import gc

    gc.collect()
    print(f"[0] saved {saved}", flush=True)
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--quantized-dir", default="./qwen3-8b-ark")
    ap.add_argument("--skip-quantize", action="store_true")
    ap.add_argument("--alg", default="rtn", help="rtn or signround")
    ap.add_argument(
        "--mode",
        choices=["off", "on", "both"],
        default="both",
        help="TP off, TP on, or both (default; each in its own process)",
    )
    ap.add_argument("--tp-threads", type=int, default=None, help="hint for set_tp(); the pool size is OMP_NUM_THREADS")
    ap.add_argument("--n-decode", type=int, default=16)
    ap.add_argument("--n-reps", type=int, default=2)
    ap.add_argument("--out-json", default=None, help="write results as JSON here")
    args = ap.parse_args()

    if args.mode == "both":
        # Quantize once up front (if requested), then run each TP mode in its own
        # subprocess with the same environment: TP handles are prepared at model
        # load time, so they cannot be switched on and off inside one process
        # without changing the pool state. Running both in fresh processes also
        # guarantees the same thread count and no pool carry-over.
        saved = _ensure_checkpoint(args)
        out_off = f"{args.out_json}.off" if args.out_json else None
        out_on = f"{args.out_json}.on" if args.out_json else None
        results = {}
        for mode, out in (("off", out_off), ("on", out_on)):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--mode",
                mode,
                "--skip-quantize",
                "--quantized-dir",
                saved,
                "--n-decode",
                str(args.n_decode),
                "--n-reps",
                str(args.n_reps),
            ]
            if args.tp_threads is not None:
                cmd += ["--tp-threads", str(args.tp_threads)]
            if out:
                cmd += ["--out-json", out]
            subprocess.run(cmd, check=True)
            if out:
                with open(out) as f:
                    results[mode] = json.load(f)

        if "off" in results and "on" in results:
            off, on = results["off"], results["on"]
            same_tokens = off["tokens"] == on["tokens"]
            same_logits = off["logits8"] == on["logits8"]
            pf_speedup = off["prefill_s_best"] / on["prefill_s_best"]
            dec_speedup = off["decode_spt_best"] / on["decode_spt_best"]
            print(f"\n{'Metric':<16}{'TP OFF':>12}{'TP ON':>12}{'Speedup':>10}")
            print(
                f"{'Prefill s/seq':<16}{off['prefill_s_best']:>12.4f}"
                f"{on['prefill_s_best']:>12.4f}{pf_speedup:>9.3f}x"
            )
            print(
                f"{'Decode ms/tok':<16}{off['decode_spt_best'] * 1000:>12.2f}"
                f"{on['decode_spt_best'] * 1000:>12.2f}{dec_speedup:>9.3f}x"
            )
            print(
                f"\nthreads={off['torch_threads']} (same for both modes)  "
                f"nodes={off['num_nodes']}  TP layers={on['tl_layers']}  "
                f"tokens identical: {same_tokens}  logits identical: {same_logits}"
            )
            if args.out_json:
                print(f"results written to {out_off} and {out_on}")
            if not (same_tokens and same_logits):
                sys.exit(2)
        return

    # -- single mode -------------------------------------------------------
    saved = _ensure_checkpoint(args)
    res = run_mode(saved, args.mode, args)
    if args.out_json:
        # keep tokens/logits in the JSON when running under --mode both so the
        # parent can check correctness against the other mode
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {args.out_json}")
    if args.mode == "on" and res["tl_layers"] == 0:
        print("NOTE: no layer prepared a TP handle -> fell back to the single-node path")
        return


if __name__ == "__main__":
    main()
