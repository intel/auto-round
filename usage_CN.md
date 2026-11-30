起

# 新增量化方案测试方法

本说明对应 [W4A4/W8A8 评测报告](report_CN.md) 中新增的 7 种方案。测试采用 RTN fake quant，在 Llama-3.1-8B-Instruct、Phi-4、Qwen2.5-7B-Instruct 和 Qwen3-32B 上评估 GSM8K、MMLU、HellaSwag、PIQA。每个模型和方案拆成 likelihood 与 GSM8K 两个任务，共 56 个任务；scheme 定义与 BPW 以报告为准。

## 环境

控制器从一台节点启动，默认同时管理 h20-120 和 h20-97（`118.195.144.97`）。默认识别 `aice-h20-120` / `aice-h20-97` 为本机；其余节点通过 SSH BatchMode 访问。两台节点都需要有 `/data/xinhe/auto-round`、`/data/xinhe/.venv`、模型缓存和评测数据缓存，并允许 SSH、`rsync`。控制器从远端复制回结果，因此不要求 run root 是共享文件系统。

在控制器节点运行：

```bash
cd /data/xinhe/auto-round
/data/xinhe/.venv/bin/python experiments/exp_new_schemes_20261126.py
```

先用 `--dry-run` 检查队列，不会连接 GPU 或启动任务：

```bash
/data/xinhe/.venv/bin/python experiments/exp_new_schemes_20261126.py --dry-run
```

若本机主机名无法自动识别，可显式指定，例如 `--local-host h20-120` 或 `--local-host 118.195.144.97`。主机列表可用 `--hosts h20-120 118.195.144.97` 覆盖。不要同时启动多个控制器；`controller.lock` 会阻止重复实例。

## 任务与 batch size

- 每个评测任务只使用一张空闲 GPU，包括 Qwen3-32B。
- likelihood（MMLU、HellaSwag、PIQA）默认 batch size 64；GSM8K 默认 16。
- Qwen3-32B 默认预先减半：likelihood 32，GSM8K 8。
- 控制器每 60 秒查询一次两台节点。无 compute process 且显存占用不超过 2 GiB 的卡视为空闲。
- 初始队列优先 4bit，再测 8bit；三个较小模型优先于 Qwen3-32B，同一模型层级内 GSM8K 优先于 likelihood。发现空卡后立即从队列派发，不提前锁定 GPU。
- OOM 以退出码 75 标记；batch size 整数减半后任务放回队首。batch size 为 1 仍 OOM 时任务阻塞在队首，等待处理。
- 其他失败也保留在队列首部并进入 blocked 状态，控制器会跳过它继续运行其他任务。修复环境或代码后，停止旧控制器，再用 `--retry-failed` 重启；该选项清除 blocked 状态并优先重跑失败任务。
- Ctrl-C 会保存队列状态，不会主动终止远端任务。重启控制器会检查远端 pid/status；发现进程消失且没有完成状态时，会把任务放回队首。SSH 节点暂时不可达时会保留运行记录，待恢复连接后再判定，避免重复启动。

## 输出与恢复

默认结果目录为 `/data/xinhe/exp_new_schemes_20261126`，可用 `--run-root` 覆盖；远端临时目录默认为 `/tmp/xinhe-exp-new-schemes-20261126`，可用 `--remote-root` 覆盖。

```text
RUN_ROOT/
  queue_state.json
  controller.lock
  completed/{model}__{scheme}__{stage}.json
  {model}/{scheme}/{likelihood|gsm8k}.json
  logs/{model}__{scheme}__{stage}.attempt-{n}.log
```

结果 JSON 保留完整 lm-eval `results`、`versions`、`n-shot`、任务指标（包括 acc 和 acc_norm）及模型、scheme、group size、stage、batch size、seed、host/GPU 元数据。每次尝试的完整 stdout/stderr 都单独保留；OOM 和失败尝试也会有 log。`queue_state.json` 保存 pending、running、blocked、completed，可用于控制器中断后的续跑。请勿在控制器运行时手动编辑该文件。

## 单任务调试

先确认缓存和 scheme 可用，可用空卡运行一个小样本。调试结果不要放进正式 run root：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data/xinhe/auto-round \
  /data/xinhe/.venv/bin/python /data/xinhe/auto-round/experiments/exp_w4a4_in_memory_eval.py \
  --model Qwen/Qwen2.5-7B-Instruct --scheme EXP-FP4-UE5M3-G32 \
  --device-map 0 --tasks mmlu,hellaswag,piqa --eval-bs 64 \
  --output-json /tmp/exp-smoke.json --host local --gpu 0 --limit 20
```

GSM8K 单任务使用 `--tasks gsm8k --eval-bs 16 --gsm8k`。正式队列不设 `--limit`，并固定 seed 42、BF16 评测 dtype、5-shot greedy GSM8K（max generation 1024）。

## 汇总

每个 stage 的 JSON 是结果源文件。似然 JSON 含 MMLU acc、HellaSwag acc/acc_norm、PIQA acc/acc_norm；GSM8K JSON 含 strict-match 和 flexible-extract。完成任务后运行 `experiments/exp_new_schemes_collect.py --run-root RUN_ROOT` 生成 report 表格；加 `--strict` 可在 56 个 JSON 未全部齐备时返回失败。只对 4 项平均使用 GSM8K strict-match、MMLU acc、HellaSwag acc_norm、PIQA acc_norm。未完成的任务不得填入推测值。
