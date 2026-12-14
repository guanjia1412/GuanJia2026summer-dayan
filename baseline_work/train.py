"""训练入口：支持一键切换 DCN 传统路线 与 TRANS 生成式路线，并完成验证集早停。"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import platform
import random
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from .data import ROOT, TASKS, META_FIELDS, absolute, load_split, prepare_data, read_config, write_json
from .metrics import compute_metrics
# 【改动1】：这里引入了你刚在 model.py 里加的 TransPle
from .model import DCNPle, TransPle, multitask_loss


def setup_runtime(cfg: dict) -> torch.device:
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    requested = cfg["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但是当前 Python 环境没有可用 CUDA。")
    return device


def tensor_bank(arrays: dict, device: torch.device) -> dict:
    return {name: torch.from_numpy(arrays[name]).to(device) for name in ["categorical", "tags", "dense", "labels"]}


@torch.inference_mode()
def predict_probabilities(model, bank: dict, batch_size: int) -> np.ndarray:
    model.eval()
    probabilities = []
    for start in range(0, len(bank["dense"]), batch_size):
        sl = slice(start, start + batch_size)
        logits = model(bank["categorical"][sl], bank["tags"][sl], bank["dense"][sl])
        probabilities.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(probabilities)


def source_snapshot(output: Path) -> dict:
    hashes = {}
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "baseline").rglob("*")):
            if path.is_file() and path.suffix in [".py", ".json", ".md", ".txt"]:
                name = path.relative_to(ROOT).as_posix()
                archive.write(path, name)
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def export_predictions(output: Path, arrays: dict, probabilities: np.ndarray):
    frame = pd.DataFrame({f: arrays[f] for f in META_FIELDS})
    for i, task in enumerate(TASKS):
        frame[task] = arrays["labels"][:, i].astype(np.int8)
        frame["p_" + task] = probabilities[:, i]
    frame.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8", float_format="%.9g")


# 【改动2】：接收 route 参数
def run(cfg: dict, route: str = "DCN", smoke: bool = False) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    output = absolute(cfg["output_dir"])
    if smoke:
        output = output.with_name(output.name + "_smoke")
        cfg = {**cfg, "output_dir": str(output), "max_epochs": 2}
    
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"运行目录已有文件，请指定新的 --output-dir：{output}")
    
    device = setup_runtime(cfg)
    prep, manifest = prepare_data(cfg)
    arrays = {s: load_split(cfg, s) for s in ["train", "valid", "test"]}
    if smoke:
        generator = np.random.default_rng(cfg["seed"])
        for s, limit in [("train", 16384), ("valid", 4096), ("test", 4096)]:
            ids = np.sort(generator.choice(len(arrays[s]["labels"]), min(limit, len(arrays[s]["labels"])), replace=False))
            arrays[s] = {k: v[ids] for k, v in arrays[s].items()}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", cfg)
    write_json(output / "data_manifest.json", manifest)
    write_json(output / "preprocessor.json", prep)
    environment = {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
        "cuda_runtime": torch.version.cuda, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "source_sha256": source_snapshot(output),
        "route_selected": route # 记录路线
    }
    write_json(output / "environment.json", environment)
    banks = {s: tensor_bank(a, device) for s, a in arrays.items()}
    
    # 【改动3】：根据选择的 route 动态实例化模型
    if route == "TRANS":
        model = TransPle(prep["vocab_sizes"], cfg).to(device)
    else:
        model = DCNPle(prep["vocab_sizes"], cfg).to(device)
        
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    best_loss, best_epoch, stale = float("inf"), 0, 0
    start_time = time.perf_counter()
    log_file = (output / "train.log").open("w", encoding="utf-8")

    def log(text):
        print(text, flush=True)
        log_file.write(text + "\n")
        log_file.flush()

    # 打印的时候带上路线名字
    log(f"route={route}; device={device}; input_dim={model.encoder.output_dim if route=='DCN' else cfg['embedding_dim']}; parameters={parameter_count}; smoke={smoke}")
    log("rows=" + str({s: len(a["labels"]) for s, a in arrays.items()}))
    try:
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            epoch_start = time.perf_counter()
            train = banks["train"]
            count = len(train["labels"])
            order = torch.randperm(count, device=device)
            loss_sums = torch.zeros(len(TASKS), device=device)
            for step, start in enumerate(range(0, count, cfg["batch_size"]), 1):
                ids = order[start:start + cfg["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                logits = model(train["categorical"][ids], train["tags"][ids], train["dense"][ids])
                loss, task_loss = multitask_loss(logits, train["labels"][ids])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"epoch {epoch} step {step}: non-finite loss")
                loss.backward()
                optimizer.step()
                loss_sums += task_loss.detach() * len(ids)
                if step % 300 == 0:
                    log(f"epoch={epoch} step={step} processed={min(start + len(ids), count)}/{count}")
            train_losses = (loss_sums / count).cpu().tolist()
            valid_probabilities = predict_probabilities(model, banks["valid"], cfg["eval_batch_size"])
            valid_metrics = compute_metrics(arrays["valid"]["labels"], valid_probabilities)
            value = valid_metrics["mean_log_loss"]
            entry = {"epoch": epoch, "train_task_bce": dict(zip(TASKS, train_losses)),
                     "train_loss_sum": sum(train_losses), "valid": valid_metrics,
                     "elapsed_seconds": time.perf_counter() - epoch_start}
            history.append(entry)
            write_json(output / "history.json", {"epochs": history})
            log(f"epoch={epoch} train_loss={sum(train_losses):.6f} valid_mean_log_loss={value:.6f} seconds={entry['elapsed_seconds']:.1f}")
            if value < best_loss:
                best_loss, best_epoch, stale = value, epoch, 0
                checkpoint = {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "model_config": cfg, "vocab_sizes": prep["vocab_sizes"], "preprocessor": prep,
                    "epoch": epoch, "valid_mean_log_loss": value, "tasks": TASKS,
                    "data_fingerprint": manifest["fingerprint"],
                }
                torch.save(checkpoint, output / "best_model.pt")
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    log(f"early_stop epoch={epoch}; best_epoch={best_epoch}")
                    break
        checkpoint = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        test_probabilities = predict_probabilities(model, banks["test"], cfg["eval_batch_size"])
        test_metrics = compute_metrics(arrays["test"]["labels"], test_probabilities)
        export_predictions(output, arrays["test"], test_probabilities)
        result = {
            "status": "completed", "run_type": f"full_{route}_seed_baseline",
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": cfg["seed"], "device": str(device), "gpu": environment["gpu"],
            "parameters": parameter_count,
            "completed_epochs": len(history), "best_epoch": best_epoch,
            "best_valid": history[best_epoch - 1]["valid"], "test": test_metrics,
            "rows": {s: len(a["labels"]) for s, a in arrays.items()},
            "training_and_evaluation_seconds": time.perf_counter() - start_time,
            "peak_torch_gpu_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else None,
            "data_fingerprint": manifest["fingerprint"],
            "limitations": "Single seed; Scale-up route comparison.",
        }
        write_json(output / "metrics.json", result)
        log("test=" + json.dumps(test_metrics))
        log(f"completed; best_epoch={best_epoch}; output={output}")
        return result
    finally:
        log_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练多任务推荐模型")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--smoke", action="store_true", help="小样本两轮，仅验证流程")
    parser.add_argument("--output-dir", help="新运行的输出目录")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    # 【改动4】：加入路线选择参数
    parser.add_argument("--route", choices=["DCN", "TRANS"], default="DCN", help="选择模型路线：传统 DCN 或 生成式 TRANS")
    args = parser.parse_args()
    
    cfg = read_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.device:
        cfg["device"] = args.device
        
    run(cfg, route=args.route, smoke=args.smoke)