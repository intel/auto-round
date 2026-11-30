import argparse
import fcntl
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path


REPO = "/data/xinhe/auto-round"
PYTHON = "/data/xinhe/.venv/bin/python"
RUN_ROOT = "/data/xinhe/exp_new_schemes_20261126"
REMOTE_ROOT = "/data/xinhe/exp_new_schemes_20261126/remote"
GPU_COOLDOWN_SECONDS = 2 * 60 * 60
MODELS = {
    "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "phi-4": "microsoft/phi-4",
    "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3-32b": "Qwen/Qwen3-32B",
}
SCHEMES = [
    "EXP-FP4-UE5M3-G32",
    "EXP-INT4-E4M3-G32",
    "EXP-UINT4-ZP-UE5M3-G32",
    "EXP-FP4-E4M3-GS",
    "EXP-INT8-E4M3-G32",
    "EXP-UINT8-ZP-UE5M3-G32",
    "EXP-FP8-UE5M3-G32",
]
STAGES = {
    "likelihood": ("mmlu,hellaswag,piqa", 64),
    "gsm8k": ("gsm8k", 16),
}


def build_jobs():
    jobs = []
    for scheme_index, scheme in enumerate(SCHEMES):
        is_8bit = "INT8" in scheme or "UINT8" in scheme or "FP8" in scheme
        for model_key, model_id in MODELS.items():
            for stage, (tasks, batch_size) in STAGES.items():
                if model_key == "qwen3-32b":
                    batch_size //= 2
                job_id = f"{model_key}__{scheme}__{stage}"
                jobs.append(
                    {
                        "id": job_id,
                        "model_key": model_key,
                        "model_id": model_id,
                        "scheme": scheme,
                        "stage": stage,
                        "tasks": tasks,
                        "batch_size": batch_size,
                        "attempt": 0,
                        "priority": [int(model_key == "qwen3-32b"), int(is_8bit), int(stage != "gsm8k"), scheme_index],
                    }
                )
    jobs.sort(key=lambda job: job["priority"])
    return jobs


def run_command(command, timeout=20):
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True, timeout=timeout).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None


def remote_command(host, command, local_host):
    if host == local_host:
        return run_command(["bash", "-lc", command])
    return run_command(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, command], timeout=15)


def detect_local_host(hosts, requested):
    if requested:
        return requested
    current = socket.gethostname().split(".", 1)[0]
    for host in hosts:
        labels = {host}
        if host == "h20-120":
            labels.add("aice-h20-120")
        if host == "118.195.144.97":
            labels.update({"h20-97", "aice-h20-97"})
        if any(current == label or current.startswith(label + "-") or label in current for label in labels):
            return host
    return current


def load_state(state_path):
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"pending": build_jobs(), "running": [], "blocked": [], "completed": []}
    state.setdefault("gpu_cooldowns", {})
    return state


def save_state(state_path, state):
    temporary_path = state_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_path, state_path)


def query_idle_gpus(host, local_host):
    gpu_output = remote_command(
        host,
        "nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits",
        local_host,
    )
    if gpu_output is None:
        return None
    apps_output = remote_command(
        host,
        "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader",
        local_host,
    ) or ""
    busy_uuids = {line.strip() for line in apps_output.splitlines() if line.strip()}
    idle = []
    for line in gpu_output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            continue
        index, gpu_uuid, used_mb = fields
        try:
            if gpu_uuid not in busy_uuids and int(used_mb) <= 2048:
                idle.append(index)
        except ValueError:
            continue
    return idle


def start_job(job, host, gpu, args, local_host):
    token = uuid.uuid4().hex
    remote_dir = f"{args.remote_root}/{token}"
    remote_log = f"{remote_dir}/worker.log"
    remote_json = f"{remote_dir}/result.json"
    remote_status = f"{remote_dir}/status"
    tasks, _ = STAGES[job["stage"]]
    runner = Path(args.repo) / "experiments" / "exp_w4a4_in_memory_eval.py"
    command = [
        args.python,
        str(runner),
        "--model",
        job["model_id"],
        "--scheme",
        job["scheme"],
        "--device-map",
        "0",
        "--tasks",
        tasks,
        "--eval-bs",
        str(job["batch_size"]),
        "--output-json",
        remote_json,
        "--host",
        host,
        "--gpu",
        gpu,
    ]
    if job["stage"] == "gsm8k":
        command.append("--gsm8k")
    environment = {
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTHONPATH": args.repo,
        "HF_HOME": "/data/xinhe/.cache/huggingface",
        "HF_HUB_CACHE": "/data/xinhe/.cache/huggingface/hub",
        "HF_HUB_DISABLE_XET": "1",
        "HF_DATASETS_CACHE": "/data/xinhe/huggingface/datasets",
        "HTTP_PROXY": "http://127.0.0.1:2080",
        "HTTPS_PROXY": "http://127.0.0.1:2080",
        "http_proxy": "http://127.0.0.1:2080",
        "https_proxy": "http://127.0.0.1:2080",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }
    env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in environment.items())
    command_text = " ".join(shlex.quote(value) for value in command)
    worker_script = (
        f"{env_prefix} {command_text}; result=$?; "
        f"printf '%s\\n' \"$result\" > {shlex.quote(remote_status)}"
    )
    shell_script = (
        f"mkdir -p {shlex.quote(remote_dir)} || exit 1; "
        f"cd {shlex.quote(args.repo)} || exit 1; "
        f"nohup bash -c {shlex.quote(worker_script)} > {shlex.quote(remote_log)} 2>&1 < /dev/null & "
        "worker_pid=$!; printf '%s\\n' \"$worker_pid\""
    )
    launch_output = remote_command(host, f"bash -lc {shlex.quote(shell_script)}", local_host)
    if launch_output is None or not launch_output.isdigit():
        return None
    return {
        "job": job,
        "host": host,
        "gpu": gpu,
        "pid": launch_output,
        "token": token,
        "remote_dir": remote_dir,
        "remote_log": remote_log,
        "remote_json": remote_json,
        "remote_status": remote_status,
        "poll_errors": 0,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def poll_job(running, local_host):
    status = remote_command(
        running["host"],
        f"if test -f {shlex.quote(running['remote_status'])}; then cat {shlex.quote(running['remote_status'])}; "
        f"elif kill -0 {shlex.quote(running['pid'])} 2>/dev/null; then echo RUNNING; else echo LOST; fi",
        local_host,
    )
    if status is None:
        running["poll_errors"] += 1
        return "UNREACHABLE" if running["poll_errors"] >= 3 else "UNKNOWN"
    running["poll_errors"] = 0
    return status


def copy_remote_file(host, remote_path, local_path, local_host):
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if host == local_host:
        command = ["cp", remote_path, str(local_path)]
    else:
        command = ["rsync", "-a", f"{host}:{remote_path}", str(local_path)]
    try:
        subprocess.run(command, check=True, timeout=60)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


def preserve_attempt(running, run_root, local_host):
    job = running["job"]
    attempt_log = run_root / "logs" / f"{job['id']}.attempt-{job['attempt'] + 1}.log"
    return copy_remote_file(running["host"], running["remote_log"], attempt_log, local_host)


def cool_down_gpu(state, running, reason):
    host = running["host"]
    gpu = str(running["gpu"])
    key = f"{host}:{gpu}"
    until = time.time() + GPU_COOLDOWN_SECONDS
    state["gpu_cooldowns"][key] = {
        "host": host,
        "gpu": gpu,
        "until": until,
        "reason": str(reason),
    }
    resumes = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(until))
    print(f"cooling down GPU {host}:{gpu} for 2h after {reason}; resumes at {resumes}", flush=True)


def gpu_is_cooling_down(state, host, gpu, now=None):
    cooldown = state["gpu_cooldowns"].get(f"{host}:{gpu}")
    return cooldown is not None and cooldown["until"] > (time.time() if now is None else now)


def handle_finished(running, status, state, run_root, local_host):
    job = running["job"]
    preserve_attempt(running, run_root, local_host)
    if status == "0":
        result_path = run_root / job["model_key"] / job["scheme"] / f"{job['stage']}.json"
        if copy_remote_file(running["host"], running["remote_json"], result_path, local_host):
            marker = run_root / "completed" / f"{job['id']}.json"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"job": job, "host": running["host"], "gpu": running["gpu"]}, indent=2) + "\n", encoding="utf-8")
            state["completed"].append(job["id"])
            print(f"complete {job['id']} on {running['host']}:{running['gpu']}", flush=True)
            return
        status = "RESULT_COPY_FAILED"
    if status == "75":
        next_batch_size = job["batch_size"] // 2
        if next_batch_size >= 1 and next_batch_size < job["batch_size"]:
            job["batch_size"] = next_batch_size
            job["attempt"] += 1
            state["pending"].insert(0, job)
            print(f"OOM: requeued first {job['id']} with batch_size={next_batch_size}", flush=True)
            return
        status = "OOM_AT_BATCH_SIZE_1"
    if status in {"137", "143", "LOST"}:
        cool_down_gpu(state, running, status)
        job["attempt"] += 1
        state["pending"].insert(0, job)
        print(f"interrupted; requeued first {job['id']}", flush=True)
        return
    job["attempt"] += 1
    state["blocked"].insert(0, {"job": job, "reason": str(status), "host": running["host"], "gpu": running["gpu"]})
    state["pending"].insert(0, job)
    print(f"blocked at queue head {job['id']}: {status}; use --retry-failed after repair", flush=True)


def reconcile(state, run_root, local_host):
    active = []
    for running in state["running"]:
        status = poll_job(running, local_host)
        if status in {"RUNNING", "UNKNOWN"}:
            active.append(running)
        elif status == "UNREACHABLE":
            active.append(running)
            print(f"host unreachable; retaining {running['job']['id']} for next poll", flush=True)
        elif status == "LOST":
            handle_finished(running, status, state, run_root, local_host)
        else:
            handle_finished(running, status, state, run_root, local_host)
    state["running"] = active


def choose_next_job(state):
    blocked_ids = {item["job"]["id"] for item in state["blocked"]}
    for index, job in enumerate(state["pending"]):
        if job["id"] not in blocked_ids:
            return state["pending"].pop(index)
    return None


def main():
    parser = argparse.ArgumentParser(description="Queue and run one-GPU EXP scheme evaluations across H20 nodes.")
    parser.add_argument("--hosts", nargs="+", default=["h20-120", "118.195.144.97"])
    parser.add_argument("--local-host")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--python", default=PYTHON)
    parser.add_argument("--run-root", default=RUN_ROOT)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        for job in build_jobs():
            print(f"{job['id']} bs={job['batch_size']}")
        return

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    for directory in ("logs", "completed"):
        (run_root / directory).mkdir(exist_ok=True)
    lock_file = (run_root / "controller.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another controller is already running", file=sys.stderr)
        raise SystemExit(2)

    local_host = detect_local_host(args.hosts, args.local_host)
    state_path = run_root / "queue_state.json"
    state = load_state(state_path)
    canonical_priorities = {job["id"]: job["priority"] for job in build_jobs()}
    for job in state["pending"]:
        if job["id"] in canonical_priorities:
            job["priority"] = canonical_priorities[job["id"]]
    for running in state["running"]:
        job = running["job"]
        if job["id"] in canonical_priorities:
            job["priority"] = canonical_priorities[job["id"]]
    for item in state["blocked"]:
        job = item["job"]
        if job["id"] in canonical_priorities:
            job["priority"] = canonical_priorities[job["id"]]
    if args.retry_failed and state["blocked"]:
        blocked_jobs = [item["job"] for item in state["blocked"]]
        known_ids = {job["id"] for job in state["pending"]}
        state["pending"] = [job for job in blocked_jobs if job["id"] not in known_ids] + state["pending"]
        state["blocked"] = []
        print("cleared blocked state; failed jobs remain at queue head", flush=True)

    print(f"controller started hosts={','.join(args.hosts)} local_host={local_host} root={run_root}", flush=True)
    try:
        while state["pending"] or state["running"] or state["blocked"]:
            reconcile(state, run_root, local_host)
            state["pending"].sort(key=lambda job: (job["priority"], -job["attempt"]))
            busy = {(job["host"], job["gpu"]) for job in state["running"]}
            now = time.time()
            expired_cooldowns = [
                key for key, cooldown in state["gpu_cooldowns"].items()
                if cooldown["until"] <= now
            ]
            for key in expired_cooldowns:
                cooldown = state["gpu_cooldowns"].pop(key)
                print(f"GPU cooldown expired for {cooldown['host']}:{cooldown['gpu']}; monitoring resumes", flush=True)
            idle_gpus = []
            for host in args.hosts:
                host_gpus = query_idle_gpus(host, local_host)
                if host_gpus is None:
                    print(f"GPU query failed for {host}", flush=True)
                    continue
                idle_gpus.extend(
                    (host, gpu)
                    for gpu in host_gpus
                    if (host, gpu) not in busy
                    and not gpu_is_cooling_down(state, host, gpu, now)
                )
            for host, gpu in idle_gpus:
                job = choose_next_job(state)
                if job is None:
                    break
                running = start_job(job, host, gpu, args, local_host)
                if running is None:
                    state["pending"].insert(0, job)
                    state["blocked"].insert(0, {"job": job, "reason": "LAUNCH_FAILED", "host": host, "gpu": gpu})
                    print(f"launch failed; retained at queue head {job['id']} on {host}:{gpu}", flush=True)
                    save_state(state_path, state)
                    continue
                state["running"].append(running)
                print(f"started {job['id']} bs={job['batch_size']} on {host}:{gpu} pid={running['pid']}", flush=True)
                save_state(state_path, state)
            save_state(state_path, state)
            if state["pending"] or state["running"]:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        save_state(state_path, state)
        print("controller stopped; running remote jobs remain tracked for resume", flush=True)
    finally:
        save_state(state_path, state)


if __name__ == "__main__":
    main()