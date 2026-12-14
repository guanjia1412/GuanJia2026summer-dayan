"""读取原始压缩包，严格按训练期拟合编码，缓存数值数组。

不需要解压整个数据集。保留全部 19 列完成去重后，才选模型需要的列。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["is_click", "long_view", "is_like"]
CATEGORY_FIELDS = ["user_id", "video_id", "tab"]
META_FIELDS = ["row_id", "user_id", "video_id", "tab", "date", "time_ms"]
STANDARD_FILES = ["log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"]
PAD, UNK, MISSING = 0, 1, 2
PREPROCESS_VERSION = 1


def absolute(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def read_config(path: str | Path = "baseline/config.json") -> dict:
    return json.loads(absolute(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_tags(value) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return list(dict.fromkeys(t.strip() for t in str(value).split(",") if t.strip()))


def fit_vocabulary(values) -> dict[str, int]:
    # 原始编号 0 也是普通类别，不能直接当作 padding。
    return {str(value): i + 3 for i, value in enumerate(sorted(set(values)))}


def encode_ids(values, vocabulary: dict[str, int]) -> np.ndarray:
    return np.array([MISSING if pd.isna(v) else vocabulary.get(str(v), UNK) for v in values], dtype=np.int64)


def fit_preprocessor(train: pd.DataFrame) -> dict:
    vocab = {name: fit_vocabulary(train[name].tolist()) for name in CATEGORY_FIELDS}
    # 侧表视频去重，避免热门视频曝光次数改变时长补值及标准化统计。
    videos = train.drop_duplicates("video_id")
    tag_lists = videos["tag"].map(parse_tags)
    vocab["tag"] = fit_vocabulary([t for tags in tag_lists for t in tags])
    duration = pd.to_numeric(videos["video_duration"], errors="coerce").to_numpy(dtype=np.float64) / 1000
    invalid = ~np.isfinite(duration) | (duration <= 0)
    if invalid.all():
        raise ValueError("训练期视频没有有效时长，无法拟合预处理参数。")
    median = float(np.median(duration[~invalid]))
    logs = np.log1p(np.where(invalid, median, duration))
    std = float(logs.std(ddof=0)) or 1.0
    return {
        "version": PREPROCESS_VERSION,
        "vocabularies": vocab,
        "vocab_sizes": {name: len(v) + 3 for name, v in vocab.items()},
        "duration_median_seconds": median,
        "duration_log_mean": float(logs.mean()),
        "duration_log_std": std,
        "duration_fit_video_count": len(videos),
        "max_tags": 3,
        "special_ids": {"PAD": PAD, "UNK": UNK, "MISSING": MISSING},
        "category_fields": CATEGORY_FIELDS,
        "tasks": TASKS,
    }


def encode_features(frame: pd.DataFrame, prep: dict) -> dict[str, np.ndarray]:
    vocab = prep["vocabularies"]
    cats = np.column_stack([encode_ids(frame[f].tolist(), vocab[f]) for f in CATEGORY_FIELDS])
    tags = np.zeros((len(frame), prep["max_tags"]), dtype=np.int64)
    # 只有 7 千余种视频；先编码不同 tag 字符串，再回填，减少逐曝光解析开销。
    tag_cache = {}
    for value in frame["tag"].drop_duplicates().tolist():
        key = "" if pd.isna(value) else str(value)
        tokens = parse_tags(value)
        if len(tokens) > prep["max_tags"]:
            raise ValueError("视频标签超过约定上限，请调整配置后重新预处理。")
        tag_cache[key] = [vocab["tag"].get(t, UNK) for t in tokens] if tokens else [MISSING]
    for i, value in enumerate(frame["tag"]):
        ids = tag_cache["" if pd.isna(value) else str(value)]
        tags[i, :len(ids)] = ids
    duration = pd.to_numeric(frame["video_duration"], errors="coerce").to_numpy(dtype=np.float64) / 1000
    missing = ~np.isfinite(duration) | (duration <= 0)
    filled = np.where(missing, prep["duration_median_seconds"], duration)
    z = (np.log1p(filled) - prep["duration_log_mean"]) / prep["duration_log_std"]
    dense = np.column_stack([z, missing]).astype(np.float32)
    if not np.isfinite(dense).all():
        raise ValueError("编码后出现无效数值。")
    return {"categorical": cats, "tags": tags, "dense": dense}


def split_masks(frame: pd.DataFrame, cfg: dict) -> dict:
    dates = frame["date"]
    masks = {
        "train": dates <= cfg["train_end"],
        "valid": dates.between(cfg["valid_start"], cfg["valid_end"]),
        "test": dates.between(cfg["test_start"], cfg["test_end"]),
    }
    coverage = sum(mask.astype(int) for mask in masks.values())
    if not (coverage == 1).all() or not all(mask.any() for mask in masks.values()):
        raise ValueError("时间划分必须完整、不重叠，且每个子集非空。")
    return masks


def read_archive_table(archive: tarfile.TarFile, filename: str, **kwargs) -> pd.DataFrame:
    with archive.extractfile("KuaiRand-Pure/data/" + filename) as f:
        return pd.read_csv(f, **kwargs)


def prepare_data(cfg: dict, rebuild: bool = False) -> tuple[dict, dict]:
    archive_path = absolute(cfg["archive"])
    if not archive_path.is_file():
        raise FileNotFoundError(f"找不到原始压缩包：{archive_path}")
    actual_md5 = file_md5(archive_path)
    if actual_md5 != cfg["archive_md5"]:
        raise ValueError(f"原始数据 MD5 不符：{actual_md5}")
    key = {k: cfg[k] for k in ["train_end", "valid_start", "valid_end", "test_start", "test_end"]}
    key.update(md5=actual_md5, preprocess_version=PREPROCESS_VERSION)
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    cache = absolute(cfg["cache_dir"])
    manifest_path = cache / "manifest.json"
    if not rebuild and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") == fingerprint and all((cache / f"{s}.npz").exists() for s in ["train", "valid", "test"]) and (cache / "preprocessor.json").exists():
            return json.loads((cache / "preprocessor.json").read_text(encoding="utf-8")), manifest
    print("读取两份正常推荐日志并核查原始数据……", flush=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        logs = [read_archive_table(archive, name) for name in STANDARD_FILES]
        videos = read_archive_table(archive, "video_features_basic_pure.csv", usecols=["video_id", "tag", "video_duration"], dtype={"tag": "string"})
    original_lengths = [len(x) for x in logs]
    frame = pd.concat(logs, ignore_index=True)
    raw_rows = len(frame)
    if len(frame.columns) != 19:
        raise ValueError("原始日志字段数变化，不能沿用当前去重约定。")
    frame = frame.drop_duplicates().copy()
    frame["row_id"] = frame.index.astype(np.int64)
    duplicate_rows = raw_rows - len(frame)
    for target in TASKS:
        if not frame[target].isin([0, 1]).all():
            raise ValueError(f"{target} 存在缺失或非二元标签。")
    if videos["video_id"].duplicated().any():
        raise ValueError("视频侧表主键不唯一。")
    frame = frame[META_FIELDS + TASKS].merge(videos, how="left", on="video_id", validate="many_to_one", indicator=True)
    if not (frame["_merge"] == "both").all():
        raise ValueError("日志中的视频无法关联基础侧表。")
    frame = frame.sort_values(["date", "time_ms", "row_id"], kind="stable").reset_index(drop=True)
    masks = split_masks(frame, cfg)
    prep = fit_preprocessor(frame.loc[masks["train"]])
    encoded = encode_features(frame, prep)
    labels = frame[TASKS].to_numpy(dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {
        "fingerprint": fingerprint, "archive_md5": actual_md5,
        "source_files": dict(zip(STANDARD_FILES, original_lengths)),
        "raw_rows": raw_rows, "full_duplicate_rows_removed": duplicate_rows,
        "clean_rows": len(frame), "date_min": int(frame["date"].min()),
        "date_max": int(frame["date"].max()),
        "dedup_rule": "all 19 original columns; do not deduplicate user-video pairs",
        "preprocessing_fit": "training interactions only; duration statistics on distinct training videos",
        "duration_median_seconds": prep["duration_median_seconds"],
        "vocab_sizes": prep["vocab_sizes"], "splits": {},
    }
    for split, mask in masks.items():
        selection = mask.to_numpy()
        arrays = {name: value[selection] for name, value in encoded.items()}
        arrays["labels"] = labels[selection]
        arrays.update({f: frame.loc[mask, f].to_numpy(dtype=np.int64) for f in META_FIELDS})
        np.savez_compressed(cache / f"{split}.npz", **arrays)
        y = arrays["labels"]
        manifest["splits"][split] = {
            "rows": len(y), "date_min": int(arrays["date"].min()), "date_max": int(arrays["date"].max()),
            "users": int(frame.loc[mask, "user_id"].nunique()), "videos": int(frame.loc[mask, "video_id"].nunique()),
            "positive_counts": dict(zip(TASKS, y.sum(axis=0).astype(int).tolist())),
            "positive_rates": dict(zip(TASKS, y.mean(axis=0, dtype=np.float64).tolist())),
            "unknown_user_rows": int((arrays["categorical"][:, 0] == UNK).sum()),
            "unknown_video_rows": int((arrays["categorical"][:, 1] == UNK).sum()),
        }
    write_json(cache / "preprocessor.json", prep)
    # 最后写 manifest，避免半成品缓存被误认为完成。
    write_json(manifest_path, manifest)
    return prep, manifest


def load_split(cfg: dict, split: str) -> dict[str, np.ndarray]:
    if split not in ["train", "valid", "test"]:
        raise ValueError("split 必须为 train、valid 或 test。")
    with np.load(absolute(cfg["cache_dir"]) / f"{split}.npz", allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="核查并缓存第一版训练数据")
    parser.add_argument("--config", default="baseline/config.json")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    _, manifest = prepare_data(read_config(args.config), args.rebuild)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
