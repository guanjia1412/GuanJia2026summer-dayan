"""基于训练期真实协同表征 + 视频侧特征，通过 3 层残差 K-Means 构建层级 Semantic ID（对标 TIGER/LETTER）。"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.cluster import KMeans

from .data import PAD, absolute, load_split, read_config


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def build_semantic_ids(cfg: dict, ckpt_path: str, n_clusters: int = 32, n_levels: int = 3, seed: int = 42) -> None:
    t0 = time.perf_counter()
    ckpt_file = absolute(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"找不到模型权重：{ckpt_file}")

    print(f"读取训练集学好的协同 Embedding：{ckpt_file}", flush=True)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    vid_emb = state["encoder.embeddings.video_id.weight"].numpy().astype(np.float32)  # [V, D]
    tag_emb = state["encoder.embeddings.tag.weight"].numpy().astype(np.float32)       # [T, D]
    v_size, dim = vid_emb.shape

    # 仅使用训练集统计每个视频的 tag 均值向量、时长特征与训练曝光频次（严格防泄露）
    train = load_split(cfg, "train")
    train_vids = train["categorical"][:, 1]
    train_tags = train["tags"]
    train_dur = train["dense"][:, 0]

    vid_freq = np.bincount(train_vids, minlength=v_size).astype(np.int32)

    # 提取每个视频的侧表特征（取其在训练集中首次出现的 tag 和 duration）
    vid_tag_vec = np.zeros((v_size, dim), dtype=np.float32)
    vid_dur = np.zeros((v_size, 1), dtype=np.float32)
    seen_vids, first_idx = np.unique(train_vids, return_index=True)
    for vid, idx in zip(seen_vids, first_idx):
        if vid < 3:
            continue
        t_ids = train_tags[idx]
        valid_t = t_ids[t_ids != PAD]
        if len(valid_t) > 0:
            vid_tag_vec[vid] = tag_emb[valid_t].mean(axis=0)
        vid_dur[vid, 0] = train_dur[idx]

    # 只对真实存在的训练视频 (id >= 3) 做残差聚类；0(PAD)/1(UNK)/2(MISSING) 保持 [0, 0, 0]
    valid_ids = np.arange(3, v_size)
    feat = np.concatenate(
        [
            l2_normalize(vid_emb[valid_ids]),
            0.5 * l2_normalize(vid_tag_vec[valid_ids]),
            0.2 * np.clip(vid_dur[valid_ids], -3.0, 3.0),
        ],
        axis=1,
    )

    print(f"开始 3 层残差 K-Means 量化（视频数={len(valid_ids):,}, 特征维={feat.shape[1]}, 每层码本={n_clusters}）……", flush=True)
    vid_to_sem = np.zeros((v_size, n_levels), dtype=np.int32)
    residual = feat.copy()
    for lvl in range(n_levels):
        km = KMeans(n_clusters=n_clusters, random_state=seed + lvl, n_init=10)
        codes = km.fit_predict(residual)
        # 编码从 1 开始，0 留给 PAD/UNK
        vid_to_sem[valid_ids, lvl] = codes + 1
        residual = residual - km.cluster_centers_[codes]
        used = len(np.unique(codes))
        print(f"  Level {lvl + 1}: 码本利用率 {used}/{n_clusters}, 残差均方范数={float(np.mean(np.sum(residual ** 2, axis=1))):.4f}", flush=True)

    # 统计完整 3 元组语义 ID 的唯一率（呼应 TIGER/LETTER 码本冲突分析）
    unique_tuples = len(np.unique(vid_to_sem[valid_ids], axis=0))
    print(f"生成完成！共 {len(valid_ids):,} 个视频映射为 {unique_tuples:,} 个唯一 3 级语义元组（总耗时 {time.perf_counter() - t0:.2f} 秒）。", flush=True)

    out_path = absolute(cfg["cache_dir"]) / f"semantic_ids_k{n_clusters}.npz"
    np.savez_compressed(out_path, vid_to_sem=vid_to_sem, vid_train_freq=vid_freq, n_clusters=np.array(n_clusters))
    print(f"已保存至：{out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 3 层残差 K-Means 协同 Semantic ID")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--ckpt", default="outputs/seq_onetrans_L20/best_model.pt")
    parser.add_argument("--clusters", type=int, default=32)
    args = parser.parse_args()
    build_semantic_ids(read_config(args.config), ckpt_path=args.ckpt, n_clusters=args.clusters)