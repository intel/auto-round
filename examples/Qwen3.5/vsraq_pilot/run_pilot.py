# SPDX-License-Identifier: Apache-2.0
r"""Reproduce the three-block W4A16 research pilot (not the native PR benchmark).

In a separate environment with a B200-capable CUDA PyTorch already installed:

    python -m pip install 'transformers==5.12.0' matplotlib \
        'vsraq[quantize] @ git+https://github.com/WeiweiZhang1/vsraq.git@688366028db39088c2f7e5510d006d5767d98c7e'
    python run_pilot.py --gpu 0 --model /models/Qwen3.6-35B-A3B \
        --output ~/pilot-runs/qwen36-w4a16

The pinned harness installs its compatible AutoRound revision and supplies the
historical TopK-MSE control. Do not install this PR editable in that environment.
By default, WikiText-2 raw v1 is prepared in the local Hugging Face cache. For
offline use, pass --train-arrow and --test-arrow pointing to the corresponding
WikiText-2 raw v1 Arrow splits. Outputs are local to a fresh directory; nothing
is uploaded. To replot completed results, use plot_layers.py separately.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from plot_layers import plot

WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def split_paths(train, test):
    if (train is None) != (test is None):
        raise ValueError("Supply both --train-arrow and --test-arrow, or neither.")
    if train is None:
        from datasets import load_dataset

        dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision=WIKITEXT_REV)
        paths = []
        for split in ("train", "test"):
            files = dataset[split].cache_files
            if len(files) != 1:
                raise ValueError(f"Expected one Arrow file for WikiText {split}; use explicit local split paths.")
            paths.append(Path(files[0]["filename"]))
        train, test = paths
    train, test = train.expanduser().resolve(strict=True), test.expanduser().resolve(strict=True)
    if not train.is_file() or not test.is_file() or train.samefile(test):
        raise ValueError("Expected distinct train and test Arrow files.")
    return train, test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", required=True, help="One idle physical GPU index or UUID (never GPU 7).")
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3.6-35B-A3B checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="New local output directory.")
    parser.add_argument("--train-arrow", type=Path)
    parser.add_argument("--test-arrow", type=Path)
    args = parser.parse_args()
    model = args.model.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("Output already exists. Choose a fresh directory or use plot_layers.py to replot.")
    if not (model / "model.safetensors.index.json").is_file():
        parser.error("Expected a local sharded model checkpoint.")
    model_cfg = json.loads((model / "config.json").read_text())["text_config"]
    if (model_cfg["num_hidden_layers"], model_cfg["num_experts_per_tok"]) != (40, 8):
        parser.error("This pilot expects 40 text blocks and top-8 routing.")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    from vsraq.fake_quant_validation import validate_gpu

    uuid = validate_gpu(args.gpu)["uuid"]
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import matplotlib  # noqa: F401 -- fail before starting expensive runs
    from vsraq.autoround import VSRAQAutoRoundConfig

    VSRAQAutoRoundConfig(mode="topk", iters=20, enable_quanted_input=False)
    train, test = split_paths(args.train_arrow, args.test_arrow)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "pilot-config.json"
    config_path.write_text(
        json.dumps(
            dict(
                model=str(model),
                output_dir=str(output),
                train_arrow=str(train),
                test_arrow=str(test),
                blocks=[0, 19, 39],
                scheme="W4A16",
                group_size=128,
                iters=20,
                seed=42,
                eval_seed=42,
                seqlen=128,
                train_samples=8,
                eval_samples=8,
                cpu_threads=8,
                objective_backend="legacy",
                save_weights=False,
                vsraq=dict(top_k=8, lambda_router=0.1, strict_router_discovery=True),
            ),
            indent=2,
        )
        + "\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    for method in ("fp", "rtn", "baseline", "topk", "vsraq"):
        print(f"Running {method} on {uuid}; local log: {output / (method + '.log')}", flush=True)
        with (output / f"{method}.log").open("x") as log:
            subprocess.run(
                [sys.executable, "-u", "-m", "vsraq.fake_quant_validation", str(config_path), "--method", method],
                cwd=output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    plot(output, output)


if __name__ == "__main__":
    main()
