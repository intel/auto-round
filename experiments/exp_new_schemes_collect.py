import argparse
import json
from pathlib import Path


MODELS = [
    ("llama31-8b", "Llama-3.1-8B-Instruct"),
    ("phi-4", "Phi-4"),
    ("qwen25-7b", "Qwen2.5-7B-Instruct"),
    ("qwen3-32b", "Qwen3-32B"),
]
SCHEMES = [
    "EXP-FP4-UE5M3-G32",
    "EXP-INT4-E4M3-G32",
    "EXP-UINT4-ZP-UE5M3-G32",
    "EXP-FP4-E4M3-GS",
    "EXP-INT8-E4M3-G32",
    "EXP-UINT8-ZP-UE5M3-G32",
    "EXP-FP8-UE5M3-G32",
]
TASK_METRICS = ["gsm8k", "mmlu", "hellaswag", "piqa"]


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def metric_value(metrics, candidates):
    for key in candidates:
        if key in metrics:
            try:
                return float(metrics[key])
            except (TypeError, ValueError):
                pass
    return None


def read_job_results(run_root, model_key, scheme):
    likelihood = load_json(run_root / model_key / scheme / "likelihood.json")
    gsm8k = load_json(run_root / model_key / scheme / "gsm8k.json")
    likelihood_results = (likelihood or {}).get("evaluation", {}).get("results", {})
    gsm8k_results = (gsm8k or {}).get("evaluation", {}).get("results", {})

    mmlu_metrics = likelihood_results.get("mmlu", {})
    hellaswag_metrics = likelihood_results.get("hellaswag", {})
    piqa_metrics = likelihood_results.get("piqa", {})
    gsm8k_metrics = gsm8k_results.get("gsm8k", {})

    return {
        "gsm8k": metric_value(gsm8k_metrics, ["exact_match,strict-match", "strict-match,none", "strict-match"]),
        "mmlu": metric_value(mmlu_metrics, ["acc,none", "acc"]),
        "hellaswag": metric_value(hellaswag_metrics, ["acc_norm,none", "acc_norm"]),
        "piqa": metric_value(piqa_metrics, ["acc_norm,none", "acc_norm"]),
        "hellaswag_acc": metric_value(hellaswag_metrics, ["acc,none", "acc"]),
        "piqa_acc": metric_value(piqa_metrics, ["acc,none", "acc"]),
    }


def percent(value):
    return "Pending" if value is None else f"{value * 100:.2f}"


def average(values):
    if not values or any(value is None for value in values):
        return None
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser(description="Build report tables from new-scheme evaluation JSON files.")
    parser.add_argument("--run-root", default="/data/xinhe/exp_new_schemes_20261126")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if any of the 56 task jobs is missing.")
    args = parser.parse_args()
    run_root = Path(args.run_root)
    results = {}
    missing = []
    for model_key, model_name in MODELS:
        for scheme in SCHEMES:
            metrics = read_job_results(run_root, model_key, scheme)
            results[(model_key, scheme)] = metrics
            for stage in ("likelihood", "gsm8k"):
                if not (run_root / model_key / scheme / f"{stage}.json").is_file():
                    missing.append(f"{model_key}/{scheme}/{stage}")

    print("### Full Results")
    print("| Model | Scheme | GSM8K strict-match | MMLU acc | HellaSwag acc_norm | PIQA acc_norm |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for model_key, model_name in MODELS:
        for scheme in SCHEMES:
            metrics = results[(model_key, scheme)]
            values = [percent(metrics[name]) for name in TASK_METRICS]
            print(f"| {model_name} | `{scheme}` | " + " | ".join(values) + " |")

    print("\n### Four-Metric Mean by Scheme")
    print("| Scheme | Llama-3.1-8B-Instruct | Phi-4 | Qwen2.5-7B-Instruct | Qwen3-32B | Four-model mean |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for scheme in SCHEMES:
        model_means = []
        for model_key, _ in MODELS:
            metrics = results[(model_key, scheme)]
            model_means.append(average([metrics[name] for name in TASK_METRICS]))
        overall = average(model_means)
        print(f"| `{scheme}` | " + " | ".join(percent(value) for value in model_means + [overall]) + " |")

    print("\n### Per-Task Four-Model Mean")
    print("| Scheme | GSM8K strict-match | MMLU acc | HellaSwag acc_norm | PIQA acc_norm |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for scheme in SCHEMES:
        means = []
        for metric in TASK_METRICS:
            means.append(average([results[(model_key, scheme)][metric] for model_key, _ in MODELS]))
        print(f"| `{scheme}` | " + " | ".join(percent(value) for value in means) + " |")

    print(f"\nAvailable result files: {56 - len(missing)}/56")
    if missing:
        print("Missing jobs:")
        for job in missing:
            print(f"- {job}")
    if args.strict and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
