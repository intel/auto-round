# New-Scheme Evaluation Procedure

This guide covers the seven schemes added to the [W4A4/W8A8 evaluation report](report.md). Runs use RTN fake quantization and evaluate Llama-3.1-8B-Instruct, Phi-4, Qwen2.5-7B-Instruct, and Qwen3-32B on GSM8K, MMLU, HellaSwag, and PIQA. Each model/scheme pair is split into likelihood and GSM8K jobs, for 56 jobs total. Scheme definitions and BPW are maintained in the report.

## Environment

Start the controller on either node. By default it manages h20-120 and h20-97 (`118.195.144.97`). It recognizes `aice-h20-120` / `aice-h20-97` as local hostnames and uses SSH BatchMode for the other node. Both nodes need `/data/xinhe/auto-round`, `/data/xinhe/.venv`, model caches, and evaluation-data caches, plus SSH and `rsync`. Results are copied back from remote workers, so the run root does not need to be on shared storage.

Run on the controller node:

```bash
cd /data/xinhe/auto-round
/data/xinhe/.venv/bin/python experiments/exp_new_schemes_20261126.py
```

Inspect the queue without connecting to GPUs or starting work:

```bash
/data/xinhe/.venv/bin/python experiments/exp_new_schemes_20261126.py --dry-run
```

If the local hostname is not detected, set `--local-host h20-120` or `--local-host 118.195.144.97`. Override the nodes with `--hosts h20-120 118.195.144.97`. Do not start multiple controllers; `controller.lock` prevents duplicate instances.

## Jobs And Batch Sizes

- Every evaluation job uses exactly one idle GPU, including Qwen3-32B.
- Likelihood tasks (MMLU, HellaSwag, PIQA) start at batch size 64; GSM8K starts at 16.
- Qwen3-32B starts pre-halved: 32 for likelihood and 8 for GSM8K.
- The controller checks both nodes every 60 seconds. A GPU is considered idle only when it has no compute process and uses at most 2 GiB of memory.
- The queue prioritizes 4-bit schemes before 8-bit schemes, and the three smaller models before Qwen3-32B. GSM8K runs before likelihood within each model tier. GPUs are not reserved in advance; a job starts when an idle card is found.
- OOM exits with code 75. The controller halves the batch size using integer division and puts that job at the queue head. OOM at batch size 1 blocks that job for intervention.
- Other failures are retained at the queue head and marked blocked; the controller skips blocked jobs while continuing with other work. After fixing the cause, stop the old controller and restart with `--retry-failed` to clear blocked state and prioritize those jobs.
- Ctrl-C persists queue state without terminating remote jobs. On restart, the controller checks remote pid/status; a vanished process without a completion status is requeued at the head. If SSH is temporarily unavailable, its running record is retained until connectivity returns to avoid duplicate launches.

## Outputs And Recovery

The default result directory is `/data/xinhe/exp_new_schemes_20261126` (`--run-root` overrides it). Remote attempts default to `/tmp/xinhe-exp-new-schemes-20261126` (`--remote-root` overrides it).

```text
RUN_ROOT/
  queue_state.json
  controller.lock
  completed/{model}__{scheme}__{stage}.json
  {model}/{scheme}/{likelihood|gsm8k}.json
  logs/{model}__{scheme}__{stage}.attempt-{n}.log
```

Result JSON retains the complete lm-eval `results`, `versions`, `n-shot`, task metrics (including acc and acc_norm), and model, scheme, group size, stage, batch size, seed, host, and GPU metadata. Full stdout/stderr is saved for every attempt, including OOM and failed attempts. `queue_state.json` tracks pending, running, blocked, and completed jobs for resume. Do not edit it while the controller is running.

## Single-Job Smoke Test

Use an idle card and a small sample to confirm model cache and scheme availability. Keep smoke-test results outside the formal run root:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data/xinhe/auto-round \
  /data/xinhe/.venv/bin/python /data/xinhe/auto-round/experiments/exp_w4a4_in_memory_eval.py \
  --model Qwen/Qwen2.5-7B-Instruct --scheme EXP-FP4-UE5M3-G32 \
  --device-map 0 --tasks mmlu,hellaswag,piqa --eval-bs 64 \
  --output-json /tmp/exp-smoke.json --host local --gpu 0 --limit 20
```

For GSM8K, use `--tasks gsm8k --eval-bs 16 --gsm8k`. The full queue does not set `--limit`; it uses seed 42, BF16 evaluation dtype, and 5-shot greedy GSM8K with a 1024-token generation limit.

## Aggregation

Stage JSON files are the source of truth. Likelihood JSON contains MMLU acc, HellaSwag acc/acc_norm, and PIQA acc/acc_norm; GSM8K JSON contains strict-match and flexible-extract. Run `experiments/exp_new_schemes_collect.py --run-root RUN_ROOT` to generate report-ready tables; add `--strict` to fail unless all 56 JSON files exist. The four-metric mean uses GSM8K strict-match, MMLU acc, HellaSwag acc_norm, and PIQA acc_norm. Do not infer values for incomplete jobs.
