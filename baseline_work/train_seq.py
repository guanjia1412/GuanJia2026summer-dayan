"""历史行为序列 Scale-up 训练入口（纯 CPU 极速优化版）。"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import META_FIELDS, TASKS, absolute, prepare_data, read_config, write_json
from .metrics import compute_metrics
from .model import multitask_loss
from .seq_data import build_sequence_cache, load_split_with_seq
from .seq_model import SeqDCNPle, SeqOneTransPle


def setup_runtime(cfg: dict) -> torch.device:
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else torch.device(cfg["device"])
    return device


def _get_task_dict(metrics: dict, task: str) -> dict:
    """自动兼容 metrics.py 的不同字典嵌套格式。"""
    if task in metrics and isinstance(metrics[task], dict):
        return metrics[task]
    for container in ("tasks", "per_task", "by_task", "metrics"):
        sub = metrics.get(container)
        if isinstance(sub, dict) and task in sub and isinstance(sub[task], dict):
            return sub[task]
    return {}


def _fmt_metric(d: dict, *keys) -> str:
    for k in keys:
        if k in d and d[k] is not None:
            return f"{float(d[k]):.5f}"
    return "N/A"


def tensor_bank(arrays: dict, seq_len: int) -> dict:
    bank = {
        "categorical": torch.from_numpy(arrays["categorical"]),
        "tags": torch.from_numpy(arrays["tags"]),
        "dense": torch.from_numpy(arrays["dense"]),
        "labels": torch.from_numpy(arrays["labels"]),
    }
    if seq_len > 0:
        # 仅截取最右侧最近 seq_len 条历史，保持低内存占用
        bank["hist_vid"] = torch.from_numpy(np.ascontiguousarray(arrays["hist_vid"][:, -seq_len:]))
        bank["hist_tag"] = torch.from_numpy(np.ascontiguousarray(arrays["hist_tag"][:, -seq_len:]))
        bank["hist_act"] = torch.from_numpy(np.ascontiguousarray(arrays["hist_act"][:, -seq_len:]))
    return bank


@torch.inference_mode()
def predict_probabilities(model, bank: dict, batch_size: int, device: torch.device, seq_len: int) -> np.ndarray:
    model.eval()
    probabilities = []
    n = len(bank["dense"])
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        cat = bank["categorical"][sl].to(device)
        tags = bank["tags"][sl].to(device)
        dense = bank["dense"][sl].to(device)
        if seq_len > 0:
            hv = bank["hist_vid"][sl].to(device=device, dtype=torch.long)
            ht = bank["hist_tag"][sl].to(device=device, dtype=torch.long)
            ha = bank["hist_act"][sl].to(device=device, dtype=torch.long)
            logits = model(cat, tags, dense, hv, ht, ha)
        else:
            logits = model(cat, tags, dense)
        probabilities.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(probabilities)


def export_predictions(output: Path, arrays: dict, probabilities: np.ndarray) -> None:
    frame = pd.DataFrame({f: arrays[f] for f in META_FIELDS})
    for i, task in enumerate(TASKS):
        frame[task] = arrays["labels"][:, i].astype(np.int8)
        frame["p_" + task] = probabilities[:, i]
    frame.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8", float_format="%.9g")


def run(cfg: dict, route: str, seq_len: int, max_cache_len: int = 20, smoke: bool = False) -> dict:
    if seq_len > max_cache_len:
        raise ValueError(f"seq_len({seq_len}) 不能大于缓存上限 max_cache_len({max_cache_len})。")

    started_at = datetime.now(timezone.utc).isoformat()
    output = absolute(cfg["output_dir"])
    if smoke:
        output = output.with_name(output.name + "_smoke")
        cfg = {**cfg, "output_dir": str(output), "max_epochs": 2}
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"运行目录已存在文件，请换一个新的 --output-dir：{output}")

    device = setup_runtime(cfg)
    prep, manifest = prepare_data(cfg)
    build_sequence_cache(cfg, max_len=max_cache_len, rebuild=False)
    arrays = {s: load_split_with_seq(cfg, s, max_len=max_cache_len) for s in ["train", "valid", "test"]}

    if smoke:
        gen = np.random.default_rng(cfg["seed"])
        for s, limit in [("train", 16384), ("valid", 4096), ("test", 4096)]:
            ids = np.sort(gen.choice(len(arrays[s]["labels"]), min(limit, len(arrays[s]["labels"])), replace=False))
            arrays[s] = {k: v[ids] for k, v in arrays[s].items()}

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {**cfg, "route": route, "seq_len": seq_len})

    banks = {s: tensor_bank(a, seq_len) for s, a in arrays.items()}
    if route == "ONETRANS":
        model = SeqOneTransPle(prep["vocab_sizes"], cfg, seq_len=seq_len).to(device)
    else:
        model = SeqDCNPle(prep["vocab_sizes"], cfg, seq_len=seq_len).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    history = []
    best_loss, best_epoch, stale = float("inf"), 0, 0
    start_time = time.perf_counter()
    log_file = (output / "train.log").open("w", encoding="utf-8")

    def log(text: str) -> None:
        print(text, flush=True)
        log_file.write(text + "\n")
        log_file.flush()

    log(
        f"route={route}; seq_len={seq_len}; dim={cfg['embedding_dim']}; "
        f"batch_size={cfg['batch_size']}; device={device}; params={param_count:,}; smoke={smoke}"
    )

    try:
        train_bank = banks["train"]
        n_train = len(train_bank["labels"])
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            ep_start = time.perf_counter()
            order = torch.randperm(n_train)
            loss_sums = torch.zeros(len(TASKS), device=device)

            for step, start in enumerate(range(0, n_train, cfg["batch_size"]), 1):
                ids = order[start:start + cfg["batch_size"]]
                cat = train_bank["categorical"][ids].to(device)
                tags = train_bank["tags"][ids].to(device)
                dense = train_bank["dense"][ids].to(device)
                y = train_bank["labels"][ids].to(device)

                optimizer.zero_grad(set_to_none=True)
                if seq_len > 0:
                    hv = train_bank["hist_vid"][ids].to(device=device, dtype=torch.long)
                    ht = train_bank["hist_tag"][ids].to(device=device, dtype=torch.long)
                    ha = train_bank["hist_act"][ids].to(device=device, dtype=torch.long)
                    logits = model(cat, tags, dense, hv, ht, ha)
                else:
                    logits = model(cat, tags, dense)

                loss, task_loss = multitask_loss(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"epoch {epoch} step {step}: 出现非有限 loss")
                loss.backward()
                optimizer.step()
                loss_sums += task_loss.detach() * len(ids)

                if step % 200 == 0:
                    log(f"  epoch={epoch} step={step} processed={min(start + len(ids), n_train):,}/{n_train:,}")

            train_losses = (loss_sums / n_train).cpu().tolist()
            valid_probs = predict_probabilities(model, banks["valid"], cfg["eval_batch_size"], device, seq_len)
            valid_metrics = compute_metrics(arrays["valid"]["labels"], valid_probs)
            val_loss = valid_metrics["mean_log_loss"]
            ep_sec = time.perf_counter() - ep_start

            v_click = _get_task_dict(valid_metrics, "is_click")
            v_like = _get_task_dict(valid_metrics, "is_like")

            entry = {
                "epoch": epoch,
                "train_task_bce": dict(zip(TASKS, train_losses)),
                "train_loss_sum": sum(train_losses),
                "valid": valid_metrics,
                "elapsed_seconds": ep_sec,
            }
            history.append(entry)
            write_json(output / "history.json", {"epochs": history})
            log(
                f"epoch={epoch} train_loss={sum(train_losses):.5f} "
                f"valid_log_loss={val_loss:.5f} "
                f"valid_click_auc={_fmt_metric(v_click, 'roc_auc', 'auc')} "
                f"valid_like_ap={_fmt_metric(v_like, 'average_precision', 'ap')} "
                f"sec={ep_sec:.1f}s"
            )

            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save(
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "model_config": {**cfg, "route": route, "seq_len": seq_len},
                        "vocab_sizes": prep["vocab_sizes"],
                        "epoch": epoch,
                        "valid_mean_log_loss": val_loss,
                    },
                    output / "best_model.pt",
                )
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    log(f"early_stop epoch={epoch}; best_epoch={best_epoch}")
                    break

        ckpt = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        test_probs = predict_probabilities(model, banks["test"], cfg["eval_batch_size"], device, seq_len)
        test_metrics = compute_metrics(arrays["test"]["labels"], test_probs)
        export_predictions(output, arrays["test"], test_probs)

        result = {
            "status": "completed",
            "route": route,
            "seq_len": seq_len,
            "embedding_dim": cfg["embedding_dim"],
            "seed": cfg["seed"],
            "parameters": param_count,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_valid": history[best_epoch - 1]["valid"],
            "test": test_metrics,
            "total_seconds": time.perf_counter() - start_time,
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output / "metrics.json", result)

        log("=" * 65)
        log(f"【最终测试集结果】route={route} | seq_len={seq_len} | dim={cfg['embedding_dim']} | best_epoch={best_epoch}")
        for task in TASKS:
            td = _get_task_dict(test_metrics, task)
            log(
                f"  {task:<10}: AUC = {_fmt_metric(td, 'roc_auc', 'auc')} | "
                f"AP = {_fmt_metric(td, 'average_precision', 'ap')} | "
                f"LogLoss = {_fmt_metric(td, 'log_loss', 'logloss')}"
            )
        log("raw_test=" + json.dumps(test_metrics, ensure_ascii=False))
        log(f"  总耗时: {result['total_seconds']:.1f} 秒 | 结果保存在: {output}")
        log("=" * 65)
        return result
    finally:
        log_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核显极速序列 Scale-up 训练脚本")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--route", choices=["DCN", "ONETRANS"], default="ONETRANS")
    parser.add_argument("--seq-len", type=int, default=10, help="历史序列长度: 0 / 5 / 10 / 20")
    parser.add_argument("--dim", type=int, default=16, help="Embedding 维度，CPU 推荐 16")
    parser.add_argument("--trans-layers", type=int, default=1, help="OneTrans Transformer 层数，CPU 推荐 1")
    parser.add_argument("--batch-size", type=int, default=2048, help="CPU 上 2048 比 1024 快近一倍")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true", help="10秒极速冒烟测试，先验证零报错")
    args = parser.parse_args()

    cfg = read_config(args.config)
    cfg["embedding_dim"] = args.dim
    cfg["trans_layers"] = args.trans_layers
    cfg["batch_size"] = args.batch_size
    cfg["seed"] = args.seed
    cfg["output_dir"] = args.output_dir

    run(cfg, route=args.route, seq_len=args.seq_len, smoke=args.smoke)