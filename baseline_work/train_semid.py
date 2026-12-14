"""在最优 OneTrans (L=20) 主干上引入层级 Semantic ID，并自动对比全量与长尾视频子集收益。"""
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
from torch import nn

from .data import META_FIELDS, PAD, TASKS, absolute, prepare_data, read_config, write_json
from .metrics import compute_metrics
from .model import PLELayer, multitask_loss
from .seq_data import build_sequence_cache, load_split_with_seq
from .seq_model import PreLNTransformerBlock, SeqFeatureEncoder


class SemOneTransPle(nn.Module):
    """OneTrans + 层级 Semantic ID 统一主干：
    - 候选视频：新增 1 个层级 Semantic ID Token（与 5 个 NS Token 组成 6 个 NS Token）
    - 历史序列：为每个历史视频 Token 注入共享的层级 Semantic ID 残差表征，增强长尾视频自注意力匹配
    """

    def __init__(self, vocab_sizes: dict, cfg: dict, vid_to_sem: np.ndarray, n_clusters: int, seq_len: int = 20):
        super().__init__()
        self.seq_len = seq_len
        dim = cfg["embedding_dim"]
        self.encoder = SeqFeatureEncoder(vocab_sizes, dim)

        # 注册 video_id -> (c1, c2, c3) 查表缓冲区
        self.register_buffer("vid_to_sem", torch.from_numpy(vid_to_sem.astype(np.int64)))
        n_levels = vid_to_sem.shape[1]
        self.sem_embs = nn.ModuleList(
            nn.Embedding(n_clusters + 1, dim, padding_idx=PAD) for _ in range(n_levels)
        )
        for emb in self.sem_embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[PAD].zero_()

        self.sem_hist_gate = nn.Parameter(torch.tensor(0.5))
        self.ns_pos_emb = nn.Parameter(torch.randn(1, 6, dim) * 0.02)
        self.s_pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        num_heads = 2 if dim % 2 == 0 else 1
        self.blocks = nn.ModuleList(
            PreLNTransformerBlock(dim, num_heads=num_heads, dropout=cfg["dropout"])
            for _ in range(cfg.get("trans_layers", 1))
        )
        self.final_norm = nn.LayerNorm(dim)

        ple_input_dim = 6 * dim
        width = cfg["expert_width"]
        self.ple = nn.ModuleList(
            PLELayer(ple_input_dim if i == 0 else width, width, cfg["dropout"], final=(i == cfg["ple_layers"] - 1))
            for i in range(cfg["ple_layers"])
        )
        self.towers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, cfg["tower_width"]),
                nn.SiLU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(cfg["tower_width"], 1),
            )
            for _ in TASKS
        )

    def _encode_sem(self, video_ids: torch.Tensor) -> torch.Tensor:
        codes = self.vid_to_sem[video_ids]  # [..., 3]
        out = self.sem_embs[0](codes[..., 0])
        for lvl in range(1, len(self.sem_embs)):
            out = out + self.sem_embs[lvl](codes[..., lvl])
        return out

    def forward(self, categorical, tags, dense, hist_vid, hist_tag, hist_act):
        ns_base = self.encoder.encode_static(categorical, tags, dense)  # [B, 5, D]
        target_sem = self._encode_sem(categorical[:, 1]).unsqueeze(1)   # [B, 1, D]
        ns_tokens = torch.cat([ns_base, target_sem], dim=1) + self.ns_pos_emb  # [B, 6, D]

        s_tokens, h_mask = self.encoder.encode_history(hist_vid, hist_tag, hist_act)
        hist_sem = self._encode_sem(hist_vid)
        s_tokens = (s_tokens + self.sem_hist_gate * hist_sem + self.s_pos_emb) * h_mask.unsqueeze(-1)

        x = torch.cat([ns_tokens, s_tokens], dim=1)  # [B, 6 + L, D]
        ns_pad = torch.zeros((x.size(0), 6), dtype=torch.bool, device=x.device)
        key_padding_mask = torch.cat([ns_pad, ~h_mask], dim=1)

        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)
        x = self.final_norm(x)

        ns_out = x[:, :6, :].flatten(start_dim=1)
        branches = [ns_out] * (len(TASKS) + 1)
        for layer in self.ple:
            branches = layer(branches)
        return torch.cat([tower(branches[i]) for i, tower in enumerate(self.towers)], dim=1)


def setup_runtime(cfg: dict) -> torch.device:
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else torch.device(cfg["device"])


def tensor_bank(arrays: dict, seq_len: int) -> dict:
    return {
        "categorical": torch.from_numpy(arrays["categorical"]),
        "tags": torch.from_numpy(arrays["tags"]),
        "dense": torch.from_numpy(arrays["dense"]),
        "labels": torch.from_numpy(arrays["labels"]),
        "hist_vid": torch.from_numpy(np.ascontiguousarray(arrays["hist_vid"][:, -seq_len:])),
        "hist_tag": torch.from_numpy(np.ascontiguousarray(arrays["hist_tag"][:, -seq_len:])),
        "hist_act": torch.from_numpy(np.ascontiguousarray(arrays["hist_act"][:, -seq_len:])),
    }


@torch.inference_mode()
def predict_probabilities(model, bank: dict, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    n = len(bank["dense"])
    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        logits = model(
            bank["categorical"][sl].to(device),
            bank["tags"][sl].to(device),
            bank["dense"][sl].to(device),
            bank["hist_vid"][sl].to(device=device, dtype=torch.long),
            bank["hist_tag"][sl].to(device=device, dtype=torch.long),
            bank["hist_act"][sl].to(device=device, dtype=torch.long),
        )
        probs.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(probs)


def export_predictions(output: Path, arrays: dict, probabilities: np.ndarray) -> None:
    frame = pd.DataFrame({f: arrays[f] for f in META_FIELDS})
    for i, task in enumerate(TASKS):
        frame[task] = arrays["labels"][:, i].astype(np.int8)
        frame["p_" + task] = probabilities[:, i]
    frame.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8", float_format="%.9g")


def evaluate_tail_comparison(
    test_arrays: dict,
    new_probs: np.ndarray,
    vid_freq: np.ndarray,
    base_pred_csv: str,
    log_fn,
) -> dict:
    """自动对比 Semantic ID 在全量及不同低频/长尾视频子集上相对纯 OneTrans 的收益。"""
    base_path = absolute(base_pred_csv)
    if not base_path.is_file():
        log_fn(f"未找到对照预测文件 {base_path}，跳过长尾对比。")
        return {}

    base_df = pd.read_csv(base_path)
    if not np.array_equal(base_df["row_id"].to_numpy(), test_arrays["row_id"]):
        log_fn("警告：对照预测文件的 row_id 顺序不一致，跳过长尾对比。")
        return {}

    base_probs = np.column_stack([base_df["p_" + t].to_numpy(dtype=np.float64) for t in TASKS])
    labels = test_arrays["labels"]
    test_vids = test_arrays["categorical"][:, 1]
    freqs = vid_freq[test_vids]

    report = {}
    log_fn("\n" + "=" * 72)
    log_fn("【Semantic ID 递进消融对比：OneTrans(L=20) vs OneTrans(L=20) + SemID】")
    for name, mask in [
        ("全量测试集 (All)", np.ones(len(labels), dtype=bool)),
        ("中低频视频 (训练曝光 < 200)", freqs < 200),
        ("长尾视频 (训练曝光 < 50)", freqs < 50),
    ]:
        cnt = int(mask.sum())
        if cnt < 50:
            continue
        m_base = compute_metrics(labels[mask], base_probs[mask])
        m_new = compute_metrics(labels[mask], new_probs[mask])
        report[name] = {"rows": cnt, "base": m_base, "semid": m_new}
        d_click = m_new["is_click"]["roc_auc"] - m_base["is_click"]["roc_auc"]
        d_long = m_new["long_view"]["roc_auc"] - m_base["long_view"]["roc_auc"]
        d_like = m_new["is_like"]["average_precision"] - m_base["is_like"]["average_precision"]
        d_loss = m_new["mean_log_loss"] - m_base["mean_log_loss"]
        log_fn(
            f"  [{name} | rows={cnt:,}]\n"
            f"    is_click AUC : {m_base['is_click']['roc_auc']:.5f} -> {m_new['is_click']['roc_auc']:.5f} ({d_click:+.5f})\n"
            f"    long_view AUC: {m_base['long_view']['roc_auc']:.5f} -> {m_new['long_view']['roc_auc']:.5f} ({d_long:+.5f})\n"
            f"    is_like AP   : {m_base['is_like']['average_precision']:.5f} -> {m_new['is_like']['average_precision']:.5f} ({d_like:+.5f})\n"
            f"    Mean LogLoss : {m_base['mean_log_loss']:.5f} -> {m_new['mean_log_loss']:.5f} ({d_loss:+.5f})"
        )
    log_fn("=" * 72)
    return report


def run(cfg: dict, sem_path: str, base_pred_csv: str, seq_len: int = 20) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    output = absolute(cfg["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"运行目录已存在文件，请换一个新的 --output-dir：{output}")

    device = setup_runtime(cfg)
    prep, _ = prepare_data(cfg)
    build_sequence_cache(cfg, max_len=seq_len, rebuild=False)
    arrays = {s: load_split_with_seq(cfg, s, max_len=seq_len) for s in ["train", "valid", "test"]}

    with np.load(absolute(sem_path), allow_pickle=False) as sem_npz:
        vid_to_sem = sem_npz["vid_to_sem"]
        vid_freq = sem_npz["vid_train_freq"]
        n_clusters = int(sem_npz["n_clusters"])

    output.mkdir(parents=True, exist_ok=True)
    banks = {s: tensor_bank(a, seq_len) for s, a in arrays.items()}
    model = SemOneTransPle(prep["vocab_sizes"], cfg, vid_to_sem, n_clusters, seq_len=seq_len).to(device)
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

    log(f"model=SemOneTransPle; seq_len={seq_len}; dim={cfg['embedding_dim']}; clusters={n_clusters}; params={param_count:,}")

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
                optimizer.zero_grad(set_to_none=True)
                logits = model(
                    train_bank["categorical"][ids].to(device),
                    train_bank["tags"][ids].to(device),
                    train_bank["dense"][ids].to(device),
                    train_bank["hist_vid"][ids].to(device=device, dtype=torch.long),
                    train_bank["hist_tag"][ids].to(device=device, dtype=torch.long),
                    train_bank["hist_act"][ids].to(device=device, dtype=torch.long),
                )
                loss, task_loss = multitask_loss(logits, train_bank["labels"][ids].to(device))
                loss.backward()
                optimizer.step()
                loss_sums += task_loss.detach() * len(ids)
                if step % 200 == 0:
                    log(f"  epoch={epoch} step={step} processed={min(start + len(ids), n_train):,}/{n_train:,}")

            train_losses = (loss_sums / n_train).cpu().tolist()
            valid_probs = predict_probabilities(model, banks["valid"], cfg["eval_batch_size"], device)
            valid_metrics = compute_metrics(arrays["valid"]["labels"], valid_probs)
            val_loss = valid_metrics["mean_log_loss"]
            ep_sec = time.perf_counter() - ep_start
            history.append({"epoch": epoch, "train_loss_sum": sum(train_losses), "valid": valid_metrics, "elapsed_seconds": ep_sec})
            log(
                f"epoch={epoch} train_loss={sum(train_losses):.5f} valid_log_loss={val_loss:.5f} "
                f"valid_click_auc={valid_metrics['is_click']['roc_auc']:.5f} "
                f"valid_like_ap={valid_metrics['is_like']['average_precision']:.5f} sec={ep_sec:.1f}s"
            )
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save(
                    {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch},
                    output / "best_model.pt",
                )
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    log(f"early_stop epoch={epoch}; best_epoch={best_epoch}")
                    break

        ckpt = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        test_probs = predict_probabilities(model, banks["test"], cfg["eval_batch_size"], device)
        test_metrics = compute_metrics(arrays["test"]["labels"], test_probs)
        export_predictions(output, arrays["test"], test_probs)

        tail_report = evaluate_tail_comparison(arrays["test"], test_probs, vid_freq, base_pred_csv, log)
        result = {
            "status": "completed",
            "model": "SemOneTransPle",
            "seq_len": seq_len,
            "embedding_dim": cfg["embedding_dim"],
            "n_clusters": n_clusters,
            "parameters": param_count,
            "best_epoch": best_epoch,
            "test": test_metrics,
            "tail_comparison": tail_report,
            "total_seconds": time.perf_counter() - start_time,
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output / "metrics.json", result)
        log(f"总耗时: {result['total_seconds']:.1f} 秒 | 结果保存在: {output}")
        return result
    finally:
        log_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 OneTrans + Semantic ID 并自动对比长尾视频收益")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--sem-path", default="work/baseline_data/semantic_ids_k32.npz")
    parser.add_argument("--base-pred", default="outputs/seq_onetrans_L20/test_predictions.csv")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/seq_onetrans_L20_semid")
    args = parser.parse_args()

    cfg = read_config(args.config)
    cfg["embedding_dim"] = args.dim
    cfg["trans_layers"] = 1
    cfg["batch_size"] = args.batch_size
    cfg["seed"] = args.seed
    cfg["output_dir"] = args.output_dir

    run(cfg, sem_path=args.sem_path, base_pred_csv=args.base_pred, seq_len=args.seq_len)