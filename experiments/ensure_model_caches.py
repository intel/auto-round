import json
import logging
import os
import time
from pathlib import Path


CACHE_DIR = Path("/data/xinhe/.cache/huggingface/hub")
MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    "microsoft/phi-4": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}


def model_is_complete(repo_id: str, revision: str) -> tuple[bool, list[str]]:
    model_dir = CACHE_DIR / f"models--{repo_id.replace('/', '--')}"
    snapshot = model_dir / "snapshots" / revision
    index_path = snapshot / "model.safetensors.index.json"
    if not index_path.is_file():
        return False, ["model.safetensors.index.json"]
    try:
        weights = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    except (OSError, json.JSONDecodeError, KeyError) as error:
        return False, [f"invalid index: {error}"]
    missing = sorted(
        shard for shard in set(weights.values()) if not (snapshot / shard).is_file()
    )
    return not missing, missing


def main() -> None:
    os.environ.setdefault("HF_HOME", "/data/xinhe/.cache/huggingface")
    os.environ.setdefault("HF_HUB_CACHE", str(CACHE_DIR))
    from huggingface_hub import snapshot_download

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pending = dict(MODELS)
    while pending:
        for repo_id, revision in list(pending.items()):
            complete, missing = model_is_complete(repo_id, revision)
            if complete:
                logging.info("complete: %s", repo_id)
                pending.pop(repo_id)
                continue
            logging.info("incomplete: %s; missing=%s", repo_id, missing[:8])
            try:
                snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir=str(CACHE_DIR),
                    max_workers=2,
                    etag_timeout=30,
                )
                complete, missing = model_is_complete(repo_id, revision)
                if not complete:
                    raise RuntimeError(f"download finished but shards remain missing: {missing[:8]}")
                logging.info("download complete: %s", repo_id)
                pending.pop(repo_id)
            except Exception:
                logging.exception("download failed for %s; will retry", repo_id)
                time.sleep(60)
                break
    logging.info("all model snapshots are complete")


if __name__ == "__main__":
    main()