"""基于已缓存的 baseline_data，严格按时间戳防穿越构建用户历史行为序列。"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from .data import PAD, absolute, load_split, read_config

# 历史动作编码：0=PAD, 1=曝光未点击(跳过), 2=点击, 3=长播, 4=点赞
ACTION_VOCAB_SIZE = 5


def seq_cache_path(cfg: dict, split: str, max_len: int = 20) -> Path:
    return absolute(cfg["cache_dir"]) / f"seq_L{max_len}_{split}.npz"


def build_sequence_cache(cfg: dict, max_len: int = 20, rebuild: bool = False) -> None:
    splits = ["train", "valid", "test"]
    if not rebuild and all(seq_cache_path(cfg, s, max_len).exists() for s in splits):
        print(f"历史序列缓存已存在（max_len={max_len}），跳过构建。", flush=True)
        return

    t0 = time.perf_counter()
    print(f"开始构建严格防穿越的用户历史行为序列（max_len={max_len}）……", flush=True)
    loaded = {s: load_split(cfg, s) for s in splits}

    # 按时间顺序拼接 train -> valid -> test
    split_lengths = {s: len(loaded[s]["labels"]) for s in splits}
    raw_users = np.concatenate([loaded[s]["user_id"] for s in splits])
    enc_vids = np.concatenate([loaded[s]["categorical"][:, 1] for s in splits])
    enc_tags = np.concatenate([loaded[s]["tags"][:, 0] for s in splits])
    dates = np.concatenate([loaded[s]["date"] for s in splits])
    times = np.concatenate([loaded[s]["time_ms"] for s in splits])
    labels = np.concatenate([loaded[s]["labels"] for s in splits], axis=0)

    # 校验全局日期单调非递减
    if not np.all(np.diff(dates) >= 0):
        raise ValueError("数据未按时间严格排序，无法构建防穿越序列！")

    n_total = len(raw_users)
    hist_vid = np.zeros((n_total, max_len), dtype=np.int32)
    hist_tag = np.zeros((n_total, max_len), dtype=np.int32)
    hist_act = np.zeros((n_total, max_len), dtype=np.int8)

    # 按原始 user_id 隔离每个用户的历史，避免测试集新用户(UNK)互相串历史
    user_hist_v: dict[int, deque] = {}
    user_hist_t: dict[int, deque] = {}
    user_hist_a: dict[int, deque] = {}
    user_pending: dict[int, list] = {}
    user_last_ts: dict[int, tuple[int, int]] = {}

    clicks = labels[:, 0]
    longs = labels[:, 1]
    likes = labels[:, 2]

    for i in range(n_total):
        u = int(raw_users[i])
        ts = (int(dates[i]), int(times[i]))

        last_ts = user_last_ts.get(u)
        if last_ts is not None and ts != last_ts:
            # 只有当时间戳严格推进后，才把上一时刻的交互写入历史（杜绝同时间戳泄露）
            pending = user_pending[u]
            if pending:
                dq_v, dq_t, dq_a = user_hist_v[u], user_hist_t[u], user_hist_a[u]
                for pv, pt, pa in pending:
                    dq_v.append(pv)
                    dq_t.append(pt)
                    dq_a.append(pa)
                pending.clear()

        # 读取当前样本之前的历史（右对齐：最右边始终是最近一次交互，方便切片 [:, -L:]）
        dq_v = user_hist_v.get(u)
        if dq_v:
            cur_len = len(dq_v)
            offset = max_len - cur_len
            hist_vid[i, offset:] = dq_v
            hist_tag[i, offset:] = user_hist_t[u]
            hist_act[i, offset:] = user_hist_a[u]

        # 计算当前交互的动作编码并暂存到 pending
        if likes[i] > 0.5:
            act_code = 4
        elif longs[i] > 0.5:
            act_code = 3
        elif clicks[i] > 0.5:
            act_code = 2
        else:
            act_code = 1

        if u not in user_hist_v:
            user_hist_v[u] = deque(maxlen=max_len)
            user_hist_t[u] = deque(maxlen=max_len)
            user_hist_a[u] = deque(maxlen=max_len)
            user_pending[u] = []
        user_last_ts[u] = ts
        user_pending[u].append((int(enc_vids[i]), int(enc_tags[i]), act_code))

        if (i + 1) % 350000 == 0 or (i + 1) == n_total:
            print(f"  已处理 {i + 1:,} / {n_total:,} 条交互...", flush=True)

    # 切分保存回 train / valid / test
    cursor = 0
    for s in splits:
        cnt = split_lengths[s]
        hv = hist_vid[cursor:cursor + cnt]
        ht = hist_tag[cursor:cursor + cnt]
        ha = hist_act[cursor:cursor + cnt]
        cursor += cnt

        valid_lens = (ha != PAD).sum(axis=1)
        has_hist_ratio = float((valid_lens > 0).mean())
        mean_len = float(valid_lens.mean())
        out_path = seq_cache_path(cfg, s, max_len)
        np.savez_compressed(out_path, hist_vid=hv, hist_tag=ht, hist_act=ha)
        print(
            f"  [{s}] 保存完成: rows={cnt:,}, 有历史覆盖率={has_hist_ratio:.2%}, "
            f"平均有效历史长度={mean_len:.2f} -> {out_path.name}",
            flush=True,
        )

    print(f"全部历史序列缓存构建完成，总耗时 {time.perf_counter() - t0:.1f} 秒。", flush=True)


def load_split_with_seq(cfg: dict, split: str, max_len: int = 20) -> dict[str, np.ndarray]:
    base = load_split(cfg, split)
    p = seq_cache_path(cfg, split, max_len)
    if not p.exists():
        raise FileNotFoundError(f"未找到历史序列缓存 {p}，请先运行 python -m baseline.seq_data")
    with np.load(p, allow_pickle=False) as seq_npz:
        base["hist_vid"] = seq_npz["hist_vid"]
        base["hist_tag"] = seq_npz["hist_tag"]
        base["hist_act"] = seq_npz["hist_act"]
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建用户历史行为序列缓存")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--max-len", type=int, default=20)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build_sequence_cache(read_config(args.config), max_len=args.max_len, rebuild=args.rebuild)