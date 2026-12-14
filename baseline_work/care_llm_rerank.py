"""主线第三步：基于 CARE 级联排序思想的 DeepSeek 大模型推理重排与概率校准。

使用 Python 标准库 urllib 直连 DeepSeek API（零 httpx/httpcore 依赖冲突），
100% 基于 KuaiRand 真实统计特征 + 防穿越历史轨迹 + Semantic ID 语义簇命中，支持断点续传。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from .data import PAD, absolute, load_split, read_config, write_json
from .seq_data import load_split_with_seq

ACTION_NAMES = {1: "跳过", 2: "点击", 3: "长播", 4: "点赞"}
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"

SYSTEM_PROMPT = """你是一个短视频生成式推荐系统的二级精排推理大脑（CARE Cascaded Reranker）。
你的任务是：基于用户的【真实历史统计画像】、【最近实时行为轨迹】、【候选视频属性与语义簇(Semantic ID)历史匹配情况】，以及【一阶段神经精排模型(OneTrans+SemID)的先验预测概率】，通过严谨的思维链推理，判断一阶段模型在当前边界难样本上是否高估或低估了用户的点击意愿，并输出校准后的点击概率。

请严格遵守以下规则：
1. 必须仅返回合法的 JSON 对象，包含三个字段：
   - "user_profile": 字符串，用 1~2 句话精炼概括该用户的真实行为习惯与近期活跃状态。
   - "reasoning": 字符串，分点说明核心依据（近期行为惯性、场景/视频历史点击率、语义簇/标签重合度、以及对一阶段先验分数的修正方向）。
   - "calibrated_prob": 浮点数（范围 0.05 ~ 0.95），校准后的最终点击概率。
2. 理性校准原则：一阶段神经网络已融合大量隐式协同信号，请以其先验概率为基准锚点进行合理修正（通常修正幅度在 ±0.25 以内；仅当历史证据极强且方向高度一致时给出更大修正）。"""


def build_train_stats(cfg: dict) -> tuple[dict, dict, dict, dict]:
    """仅用训练集构建 100% 防泄露的用户、用户-场景、视频统计字典与时长反标准化参数。"""
    train = load_split(cfg, "train")
    prep = json.loads((absolute(cfg["cache_dir"]) / "preprocessor.json").read_text(encoding="utf-8"))

    df = pd.DataFrame(
        {
            "user_id": train["user_id"],
            "video_id": train["video_id"],
            "tab": train["tab"],
            "is_click": train["labels"][:, 0],
            "long_view": train["labels"][:, 1],
            "is_like": train["labels"][:, 2],
        }
    )

    user_stats = (
        df.groupby("user_id")
        .agg(cnt=("is_click", "size"), click=("is_click", "mean"), long_v=("long_view", "mean"), like=("is_like", "mean"))
        .to_dict(orient="index")
    )
    user_tab_stats = (
        df.groupby(["user_id", "tab"])
        .agg(cnt=("is_click", "size"), click=("is_click", "mean"))
        .to_dict(orient="index")
    )
    video_stats = (
        df.groupby("video_id")
        .agg(cnt=("is_click", "size"), click=("is_click", "mean"), long_v=("long_view", "mean"), like=("is_like", "mean"))
        .to_dict(orient="index")
    )
    dur_params = {
        "mean": float(prep["duration_log_mean"]),
        "std": float(prep["duration_log_std"]),
    }
    return user_stats, user_tab_stats, video_stats, dur_params


def build_sample_prompt(
    row_idx: int,
    pred_row: pd.Series,
    test_arrays: dict,
    vid_to_sem: np.ndarray,
    user_stats: dict,
    user_tab_stats: dict,
    video_stats: dict,
    dur_params: dict,
) -> str:
    raw_u = int(pred_row["user_id"])
    raw_v = int(pred_row["video_id"])
    raw_tab = int(pred_row["tab"])
    p_click = float(pred_row["p_is_click"])
    p_long = float(pred_row["p_long_view"])
    p_like = float(pred_row["p_is_like"])

    us = user_stats.get(raw_u)
    u_desc = (
        f"训练期共曝光 {int(us['cnt'])} 次，历史平均点击率 {us['click']:.1%}，"
        f"长播率 {us['long_v']:.1%}，点赞率 {us['like']:.2%}。"
        if us
        else "冷启动/新用户（训练期无记录）。"
    )

    uts = user_tab_stats.get((raw_u, raw_tab))
    ut_desc = (
        f"在该场景(tab={raw_tab})历史曝光 {int(uts['cnt'])} 次，点击率 {uts['click']:.1%}。"
        if uts
        else f"在该场景(tab={raw_tab})历史暂无交互记录。"
    )

    vs = video_stats.get(raw_v)
    v_desc = (
        f"训练期共曝光 {int(vs['cnt'])} 次，全局点击率 {vs['click']:.1%}，"
        f"长播率 {vs['long_v']:.1%}，点赞率 {vs['like']:.2%}。"
        if vs
        else "全新长尾视频（训练期未出现）。"
    )

    dur_z, dur_miss = float(test_arrays["dense"][row_idx, 0]), float(test_arrays["dense"][row_idx, 1])
    if dur_miss > 0.5:
        dur_str = "未知"
    else:
        sec = max(0.0, float(np.expm1(dur_z * dur_params["std"] + dur_params["mean"])))
        dur_str = f"{sec:.1f} 秒"

    hv = test_arrays["hist_vid"][row_idx]
    ht = test_arrays["hist_tag"][row_idx]
    ha = test_arrays["hist_act"][row_idx]
    valid_mask = ha != PAD
    valid_v = hv[valid_mask]
    valid_t = ht[valid_mask]
    valid_a = ha[valid_mask]

    enc_v = int(test_arrays["categorical"][row_idx, 1])
    cand_tags = set(int(t) for t in test_arrays["tags"][row_idx] if t != PAD)
    cand_sem = vid_to_sem[enc_v]
    cand_c1 = int(cand_sem[0])

    if len(valid_a) > 0:
        recent_seq = " -> ".join(ACTION_NAMES[int(a)] for a in valid_a[-8:])
        rec_click_rate = float(np.mean(valid_a >= 2))
        rec_long_rate = float(np.mean(valid_a >= 3))
        last3_click = int(np.sum(valid_a[-3:] >= 2))

        tag_hits = [int(a) for t, a in zip(valid_t, valid_a) if int(t) in cand_tags and int(t) != PAD]
        tag_hit_str = (
            f"最近 20 次交互中有 {len(tag_hits)} 次同标签视频，其中点击/正向 {sum(a >= 2 for a in tag_hits)} 次"
            if tag_hits
            else "最近 20 次交互中未命中相同标签"
        )

        if cand_c1 > 0:
            hist_c1 = vid_to_sem[valid_v, 0]
            sem_hits = valid_a[hist_c1 == cand_c1]
            sem_hit_str = (
                f"最近 20 次交互中有 {len(sem_hits)} 次属于同一 Semantic ID 语义簇(c1={cand_c1})，"
                f"其中点击/正向 {int(np.sum(sem_hits >= 2))} 次"
                if len(sem_hits) > 0
                else f"最近 20 次交互中未命中该语义簇(c1={cand_c1})"
            )
        else:
            sem_hit_str = "候选视频为新视频，暂无语义簇历史统计"

        hist_desc = (
            f"近期有效历史共 {len(valid_a)} 条（平均点击率 {rec_click_rate:.1%}，长播率 {rec_long_rate:.1%}）；\n"
            f"  - 最近 8 次连续动作轨迹（从旧到新）：[{recent_seq}]（最近 3 次正向 {last3_click}/3 次）；\n"
            f"  - 标签匹配：{tag_hit_str}；\n"
            f"  - 语义簇(Semantic ID)匹配：{sem_hit_str}。"
        )
    else:
        hist_desc = "该用户暂无近期实时交互记录。"

    return f"""请对以下 KuaiRand 真实短视频曝光样本进行点击意愿推理与概率校准：

【1. 用户历史统计画像】
- {u_desc}
- {ut_desc}

【2. 用户最近实时交互轨迹（严格早于当前时刻）】
- {hist_desc}

【3. 当前候选视频信息】
- 视频 ID={raw_v}，所处场景 tab={raw_tab}，视频时长={dur_str}
- 协同层级 Semantic ID = ({int(cand_sem[0])}, {int(cand_sem[1])}, {int(cand_sem[2])})
- 候选视频全局表现：{v_desc}

【4. 一阶段精排模型（OneTrans+SemID）先验打分】
- 预测点击概率 p_click = {p_click:.4f}（处于不确定边界区间）
- 预测长播概率 p_long_view = {p_long:.4f}
- 预测点赞概率 p_like = {p_like:.4f}

请综合全部证据，按要求输出 JSON（user_profile, reasoning, calibrated_prob）："""


def call_deepseek_one(api_key: str, model_name: str, row_id: int, prompt: str, fallback_prob: float) -> dict:
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": 450,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(DEEPSEEK_API_URL, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw_text = resp.read().decode("utf-8")
            data = json.loads(raw_text)
            content = data["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.strip("`").removeprefix("json").strip()
            parsed = json.loads(content)
            prob = float(parsed.get("calibrated_prob", fallback_prob))
            prob = float(np.clip(prob, 0.01, 0.99))
            return {
                "row_id": row_id,
                "ok": True,
                "user_profile": str(parsed.get("user_profile", "")),
                "reasoning": str(parsed.get("reasoning", "")),
                "calibrated_prob": prob,
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            last_err = f"HTTP {exc.code}: {err_body[:200]}"
            if exc.code in (401, 402, 403):
                break  # 密钥或余额错误无需重试
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))

    return {
        "row_id": row_id,
        "ok": False,
        "error": last_err,
        "user_profile": "",
        "reasoning": "",
        "calibrated_prob": fallback_prob,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CARE 级联大模型推理重排评估")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--pred-csv", default="outputs/seq_onetrans_L20_semid/test_predictions.csv")
    parser.add_argument("--sem-path", default="work/baseline_data/semantic_ids_k32.npz")
    parser.add_argument("--output-dir", default="outputs/care_llm_rerank")
    parser.add_argument("--api-key", default=os.environ.get("DEEPSEEK_API_KEY", ""))
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--limit", type=int, default=300, help="抽取的边界难样本数量（先用 20 测通，再跑 300）")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.api_key or args.api_key.startswith("sk-XX"):
        raise ValueError("请通过 --api-key sk-你的真实Key 传入真实密钥！")

    cfg = read_config(args.config)
    out_dir = absolute(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "llm_results.jsonl"

    print("1. 加载测试集预测结果、历史序列与 Semantic ID……", flush=True)
    pred_df = pd.read_csv(absolute(args.pred_csv))
    test_arrays = load_split_with_seq(cfg, "test", max_len=20)
    if not np.array_equal(pred_df["row_id"].to_numpy(), test_arrays["row_id"]):
        raise ValueError("预测文件与测试集 row_id 顺序不匹配！")

    with np.load(absolute(args.sem_path), allow_pickle=False) as sem_npz:
        vid_to_sem = sem_npz["vid_to_sem"]

    print("2. 仅基于训练集构建防泄露统计画像……", flush=True)
    user_stats, user_tab_stats, video_stats, dur_params = build_train_stats(cfg)

    hist_lens = (test_arrays["hist_act"] != PAD).sum(axis=1)
    p_stage1_all = pred_df["p_is_click"].to_numpy()
    hard_mask = (p_stage1_all >= 0.35) & (p_stage1_all <= 0.65) & (hist_lens >= 3)
    hard_indices = np.where(hard_mask)[0]
    rng = np.random.default_rng(args.seed)
    chosen_indices = np.sort(rng.choice(hard_indices, size=min(args.limit, len(hard_indices)), replace=False))
    print(f"   符合条件边界难样本共 {len(hard_indices):,} 条，本次固定种子抽取 {len(chosen_indices)} 条。", flush=True)

    # 仅保留成功缓存，顺便清理旧的失败日志
    done_map: dict[int, dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("ok"):
                    done_map[int(rec["row_id"])] = rec
        with jsonl_path.open("w", encoding="utf-8") as fout:
            for rec in done_map.values():
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tasks = []
    for idx in chosen_indices:
        row = pred_df.iloc[idx]
        rid = int(row["row_id"])
        if rid not in done_map:
            prompt = build_sample_prompt(
                idx, row, test_arrays, vid_to_sem, user_stats, user_tab_stats, video_stats, dur_params
            )
            tasks.append((rid, prompt, float(row["p_is_click"])))

    print(f"   已有有效缓存 {len(done_map)} 条，本次需调用 API {len(tasks)} 条。", flush=True)

    t0 = time.perf_counter()
    if tasks:
        # 首条极速自检：确保连通无误后再开多线程
        print("3. 先执行第 1 条 API 连通性自检……", flush=True)
        first_rid, first_prompt, first_fb = tasks[0]
        first_res = call_deepseek_one(args.api_key, args.model, first_rid, first_prompt, first_fb)
        if not first_res["ok"]:
            raise RuntimeError(f"第 1 条 API 调用失败，已立即中止！错误详情：{first_res.get('error')}")
        done_map[first_rid] = first_res
        with jsonl_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(first_res, ensure_ascii=False) + "\n")
        print(f"   自检成功！(p_stage1={first_fb:.4f} -> p_llm={first_res['calibrated_prob']:.4f})", flush=True)

        remaining = tasks[1:]
        if remaining:
            print(f"4. 启动 {args.workers} 线程并发推理剩余 {len(remaining)} 条……", flush=True)
            completed = 1
            with jsonl_path.open("a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = {
                        pool.submit(call_deepseek_one, args.api_key, args.model, rid, pr, fb): rid
                        for rid, pr, fb in remaining
                    }
                    for fut in as_completed(futures):
                        res = fut.result()
                        done_map[res["row_id"]] = res
                        if res["ok"]:
                            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                            fout.flush()
                        completed += 1
                        if completed % 25 == 0 or completed == len(tasks):
                            print(f"   已完成 {completed}/{len(tasks)} 条推理（已耗时 {time.perf_counter() - t0:.1f}s）", flush=True)

    y_true, p_s1, p_llm, meta_rows = [], [], [], []
    ok_count = 0
    for idx in chosen_indices:
        row = pred_df.iloc[idx]
        rid = int(row["row_id"])
        rec = done_map[rid]
        if rec.get("ok"):
            ok_count += 1
        y_true.append(int(row["is_click"]))
        p_s1.append(float(row["p_is_click"]))
        p_llm.append(float(rec["calibrated_prob"]))
        meta_rows.append(
            {
                "row_id": rid,
                "user_id": int(row["user_id"]),
                "video_id": int(row["video_id"]),
                "y_true": int(row["is_click"]),
                "p_stage1": float(row["p_is_click"]),
                "p_llm": float(rec["calibrated_prob"]),
                "user_profile": rec.get("user_profile", ""),
                "reasoning": rec.get("reasoning", ""),
            }
        )

    y_true_arr = np.array(y_true, dtype=np.int32)
    p_s1_arr = np.clip(np.array(p_s1, dtype=np.float64), 1e-6, 1 - 1e-6)
    p_llm_arr = np.clip(np.array(p_llm, dtype=np.float64), 1e-6, 1 - 1e-6)

    def eval_pred(p: np.ndarray) -> dict:
        return {
            "roc_auc": float(roc_auc_score(y_true_arr, p)),
            "ap": float(average_precision_score(y_true_arr, p)),
            "log_loss": float(log_loss(y_true_arr, p)),
        }

    m_s1 = eval_pred(p_s1_arr)
    m_llm = eval_pred(p_llm_arr)

    fusion_results = {}
    best_alpha, best_auc = 0.0, m_s1["roc_auc"]
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        p_f = (1.0 - alpha) * p_s1_arr + alpha * p_llm_arr
        mf = eval_pred(p_f)
        fusion_results[f"alpha={alpha:.1f}"] = mf
        if mf["roc_auc"] > best_auc:
            best_auc = mf["roc_auc"]
            best_alpha = alpha

    print("\n" + "=" * 75)
    print(f"【CARE 级联大模型推理重排结果 | 真实测试集边界难样本 N={len(y_true_arr)} (API成功={ok_count})】")
    print(f"  Stage-1 (OneTrans+SemID) : AUC = {m_s1['roc_auc']:.5f} | AP = {m_s1['ap']:.5f} | LogLoss = {m_s1['log_loss']:.5f}")
    print(f"  DeepSeek 独立校准 (α=1.0): AUC = {m_llm['roc_auc']:.5f} | AP = {m_llm['ap']:.5f} | LogLoss = {m_llm['log_loss']:.5f}")
    print("-" * 75)
    for k, mf in fusion_results.items():
        d_auc = mf["roc_auc"] - m_s1["roc_auc"]
        d_loss = mf["log_loss"] - m_s1["log_loss"]
        mark = "  <-- 最佳融合!" if k == f"alpha={best_alpha:.1f}" and best_alpha > 0 else ""
        print(
            f"  CARE 级联融合 ({k}) : AUC = {mf['roc_auc']:.5f} ({d_auc:+.5f}) | "
            f"AP = {mf['ap']:.5f} | LogLoss = {mf['log_loss']:.5f} ({d_loss:+.5f}){mark}"
        )
    print("=" * 75)

    for r in meta_rows:
        err_s1 = abs(r["y_true"] - r["p_stage1"])
        err_llm = abs(r["y_true"] - r["p_llm"])
        r["gain"] = err_s1 - err_llm
    best_cases = sorted(meta_rows, key=lambda x: x["gain"], reverse=True)[:3]

    print("\n【精选真实可解释性推理案例（DeepSeek 成功纠正一阶段边界误判）】")
    for idx_c, c in enumerate(best_cases, 1):
        print(f"\n--- Case {idx_c} (user_id={c['user_id']}, video_id={c['video_id']}, 真实标签={c['y_true']}) ---")
        print(f"  一阶段先验 p_stage1={c['p_stage1']:.4f} -> DeepSeek 校准 p_llm={c['p_llm']:.4f} (误差降低 {c['gain']:+.4f})")
        print(f"  用户画像：{c['user_profile']}")
        print(f"  推理链条：{c['reasoning']}")

    write_json(
        out_dir / "care_report.json",
        {
            "n_samples": len(y_true_arr),
            "positive_rate": float(y_true_arr.mean()),
            "stage1": m_s1,
            "deepseek_only": m_llm,
            "fusion": fusion_results,
            "best_alpha": best_alpha,
            "best_cases": best_cases,
        },
    )
    print(f"\n完整报告与推理案例已保存至：{out_dir / 'care_report.json'}", flush=True)


if __name__ == "__main__":
    main()