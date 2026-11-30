import argparse
import json
import os
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--scheme", required=True)
    parser.add_argument("--device-map", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--eval-bs", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gsm8k", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="unknown")
    parser.add_argument("--gpu", default="unknown")
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from auto_round import AutoRound
    from auto_round.eval.eval_cli import eval_task_by_task

    try:
        quantizer = AutoRound(
            args.model,
            scheme=args.scheme,
            algorithm="rtn",
            iters=0,
            disable_opt_rtn=True,
            nsamples=128,
            seqlen=2048,
            batch_size=8,
            device_map=args.device_map,
            seed=args.seed,
            enable_deterministic_algorithms=True,
            format="fake",
            low_cpu_mem_usage=True,
        )
        model, _ = quantizer.quantize()
        model.eval()
        results = eval_task_by_task(
            model,
            tokenizer=quantizer.tokenizer,
            device=args.device_map,
            tasks=args.tasks,
            batch_size=args.eval_bs,
            limit=args.limit,
            eval_model_dtype="bfloat16",
            num_fewshot=5 if args.gsm8k else None,
            gen_kwargs={"max_gen_toks": 1024, "do_sample": False} if args.gsm8k else None,
            retry_oom=False,
        )
    except Exception as error:
        if "out of memory" in str(error).lower() or error.__class__.__name__ == "OutOfMemoryError":
            print(f"CUDA OOM at batch_size={args.eval_bs}: {error}", file=sys.stderr, flush=True)
            raise SystemExit(75) from error
        raise
    if not args.output_json:
        return
    result = {
        "metadata": {
            "model": args.model,
            "scheme": args.scheme,
            "group_size": 32 if args.scheme.endswith("-G32") else 16,
            "tasks": args.tasks,
            "batch_size": args.eval_bs,
            "seed": args.seed,
            "gsm8k": args.gsm8k,
            "limit": args.limit,
            "host": args.host,
            "gpu": args.gpu,
        },
        "evaluation": results,
    }
    output_path = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(output_path), delete=False) as output:
        json.dump(result, output, ensure_ascii=False, indent=2, default=str)
        output.write("\n")
        temporary_path = output.name
    os.replace(temporary_path, output_path)


if __name__ == "__main__":
    main()