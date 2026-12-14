"""加载 checkpoint 和保存的预处理，独立生成概率，不重新拟合词表。"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import META_FIELDS, TASKS, absolute, encode_features, load_split, write_json
from .metrics import compute_metrics
from .model import DCNPle
from .train import setup_runtime, tensor_bank, predict_probabilities


def predict(checkpoint_path: str, output_path: str, split: str = "test", csv_path: str | None = None) -> dict:
    checkpoint = torch.load(absolute(checkpoint_path), map_location="cpu", weights_only=True)
    cfg, prep = checkpoint["model_config"], checkpoint["preprocessor"]
    device = setup_runtime(cfg)
    model = DCNPle(checkpoint["vocab_sizes"], cfg).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    if csv_path:
        frame = pd.read_csv(absolute(csv_path), dtype={f: "string" for f in ["user_id", "video_id", "tab", "tag"]})
        required = ["user_id", "video_id", "tab", "tag", "video_duration"]
        if any(f not in frame for f in required):
            raise ValueError("输入 CSV 必须含 user_id video_id tab tag video_duration，时长单位毫秒。")
        arrays = encode_features(frame, prep)
        # 推理接口不要求真实标签；占位只用于复用 tensor_bank，绝不作为模型输入。
        arrays["labels"] = frame[TASKS].to_numpy(dtype=np.float32) if all(t in frame for t in TASKS) else np.zeros((len(frame), 3), dtype=np.float32)
        output = frame.copy()
        has_labels = all(t in frame for t in TASKS)
    else:
        manifest_path = absolute(cfg["cache_dir"]) / "manifest.json"
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != checkpoint["data_fingerprint"]:
            raise ValueError("缓存数据与 checkpoint 的预处理版本不匹配。")
        arrays = load_split(cfg, split)
        output = pd.DataFrame({f: arrays[f] for f in META_FIELDS})
        for i, task in enumerate(TASKS):
            output[task] = arrays["labels"][:, i].astype(np.int8)
        has_labels = True
    if len(arrays["dense"]) == 0:
        raise ValueError("预测输入为空。")
    probs = predict_probabilities(model, tensor_bank(arrays, device), cfg["eval_batch_size"])
    for i, task in enumerate(TASKS):
        output["p_" + task] = probs[:, i]
    destination = absolute(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, encoding="utf-8", float_format="%.9g")
    result = {"rows": len(output), "output": str(destination)}
    if has_labels:
        result["metrics"] = compute_metrics(arrays["labels"], probs)
    write_json(destination.with_suffix(".metrics.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="加载第一版模型预测")
    parser.add_argument("--checkpoint", default="outputs/baseline_seed42/best_model.pt")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--csv", help="包含五个输入字段的新样本 CSV，不需要行为标签")
    parser.add_argument("--output", default="outputs/baseline_seed42/predictions_reloaded.csv")
    args = parser.parse_args()
    print(predict(args.checkpoint, args.output, args.split, args.csv))
