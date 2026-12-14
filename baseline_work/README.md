# KuaiRand Pure 三任务基线

本项目实现研究方案的第一版主模型，目标是先跑通端到端流程。尚未运行其他对照模型、消融或多随机种子实验。

模型结构为：四个独立的 8 维 Embedding 和两个数值输入 → 34 维拼接 → 两层矩阵 Cross → 两层 PLE → 点击/有效播放、长播放、点赞三个任务塔。

## 从哪里开始阅读

1. 阅读 `config.json`，查看日期边界和训练参数。
2. 阅读 `data.py`，理解如何从原始交互得到输入和标签。
3. 阅读 `model.py`，按编码、交叉、PLE、任务塔的顺序跟踪张量尺寸。
4. 阅读 `train.py`，理解训练、验证集早停、最佳模型保存和最终测试。
5. 使用 `predict.py` 独立加载 checkpoint 预测。

所有命令从本项目父目录，也就是包含 `baseline/`、`work/`、`outputs/` 的当前文件夹执行。

## 已验证的本机环境

本机 `.venv` 继承 `D:\ANACONDA\envs\study` 中已有的 PyTorch CUDA 环境。NumPy 2.2.6 单独安装在当前项目的 `.venv` 中，以满足 SciPy 兼容范围。原 Anaconda 环境未修改。`.venv` 依赖该本机路径，迁移项目时需要重建环境。

实际环境为 Python 3.12.7、PyTorch 2.4.1+cu121、NumPy 2.2.6、pandas 2.2.3、scikit-learn 1.8.0，GPU 为 RTX 4060 Laptop。每次运行还会保存 `environment.json`，以实际记录为准。

在本机 PowerShell 中，无需激活环境即可运行：

```powershell
# 验证关键逻辑
& '.\.venv\Scripts\python.exe' -X utf8 -m unittest baseline.test_baseline -v

# 读取原始压缩包、完成清洗编码并生成缓存
& '.\.venv\Scripts\python.exe' -X utf8 -m baseline.data

# 小样本流程调试。结果写入单独的 smoke 目录，不代表完整模型效果。
& '.\.venv\Scripts\python.exe' -X utf8 -m baseline.train --smoke --output-dir outputs/debug_run

# 完整数据训练单个随机种子。目录已经有内容时会拒绝覆盖。
& '.\.venv\Scripts\python.exe' -X utf8 -m baseline.train --output-dir outputs/baseline_seed42_rerun

# 使用已经完成的正式运行 checkpoint，重新预测完整测试集
& '.\.venv\Scripts\python.exe' -X utf8 -m baseline.predict --checkpoint outputs/baseline_seed42/best_model.pt --output outputs/baseline_seed42/predictions_reloaded.csv
```

新机器可自行建立 Python 3.12 环境，按照 `requirements.txt` 安装依赖。CUDA 安装方式应按驱动选择，参见 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/)。CPU 也可以使用同一套代码，训练命令加 `--device cpu`。

## 数据及预处理

原始包位于 `work/KuaiRand-Pure.tar.gz`，程序先检查 MD5，再直接读取以下文件，无需整体解压：

- `log_standard_4_08_to_4_21_pure.csv`
- `log_standard_4_22_to_5_08_pure.csv`
- `video_features_basic_pure.csv`

保留全部 19 个原始日志字段完成完全重复行去重，再按 `video_id` 多对一左连接视频基础表。不会按用户和视频的组合去重，不使用随机曝光日志、用户画像和整月视频统计表。

两份日志原始共 1,436,609 行，去除 21,987 个完全重复的额外行后为 1,414,622 行。清洗约定不意味着数据中的所有重复都是采集错误。

| 子集 | 日期 | 行数 |
|---|---|---:|
| 训练 | 2022-04-09 至 2022-05-01 | 1,304,057 |
| 验证 | 2022-05-02 至 2022-05-05 | 68,080 |
| 测试 | 2022-05-06 至 2022-05-08 | 42,485 |

`user_id`、`video_id`、`tab` 分别重新编号，原始 0 是合法类别。PAD 为 0、UNK 为 1、MISSING 为 2，训练中见过的类别从 3 开始。只有训练集用于拟合词表。

视频 `tag` 按逗号拆分，最多三个标签，对有效标签的 Embedding 求均值，PAD 不进入分母；空标签编码为 MISSING。标签顺序不表示时间顺序。

`video_duration` 使用视频侧表的毫秒时长，转换为秒；空、无穷或不大于零的值生成 `duration_missing=1`，然后用训练期不同视频的时长中位数补值，再进行 `log1p` 和标准化。中位数、均值和总体标准差都只由训练期不同视频计算。本次中位数为 81.10 秒。

最终输入为：

| 输入 | 编码 | 维数 |
|---|---|---:|
| user_id | 独立 Embedding | 8 |
| video_id | 独立 Embedding | 8 |
| tab | 独立 Embedding | 8 |
| tag | 独立 Embedding 后均值池化 | 8 |
| video_duration | 补值、log1p、标准化 | 1 |
| duration_missing | 缺失标识 | 1 |

不会把 `play_time_ms` 或其他实际反馈当成特征。

## 网络的具体实现

Cross 每层都有一个完整的 34×34 权重矩阵和 34 维偏置，计算 `x = x0 * Linear(x) + x`。其中 `x0` 始终是原始 34 维编码。这是 DCNv2 的矩阵交叉组件，深层非线性由 PLE 专家提供，不是完整 DCNv2 论文各变体的复现。

每层 PLE 有一个共享专家、每个任务一个专属专家，共四个。专家都是两层 MLP，第一层专家尺寸为 34→64→64，第二层为 64→64→64，每个线性层后使用 ReLU 和 0.1 Dropout。

任务门控为单个线性层加 Softmax，在本任务专家和共享专家之间生成两个权重。第一层任务门控为 34→2，共享门控为 34→4；第二层任务门控为 64→2。第一层共享门控混合四个专家，生成下一层共享输入；最后一层不需要共享输出门控。

第二层各任务读取第一层自己的任务表示，共享专家读取第一层共享表示。三座塔分别为 64→32→1，隐藏层后有 ReLU 和 0.1 Dropout，最终输出 logits。

## 标签和训练

- `is_click`：双列页面表示点击，单列页面表示数据集定义的有效播放，不能统一解释为传统点击率。
- `long_view`：视频不超过 18 秒时要求完整播放，较长视频至少播放 18 秒。
- `is_like`：是否点赞。

三个任务分别使用全部有效二元标签。不会因为 `is_click=0` 就屏蔽长播放或点赞监督。模型输出直接交给 `BCEWithLogitsLoss`，各任务取样本均值后相加，权重均为 1。评估和预测时才使用 Sigmoid。

默认采用 AdamW，学习率 0.001，weight decay 0.00001，batch size 1024，最多 10 轮。以验证集三个任务平均 LogLoss 选择最佳 checkpoint，连续两轮不改善即停止。正式测试集只在最佳 checkpoint 确定后计算。保留自然样本比例，不做负采样和类别加权。

为减少 Windows 数据加载开销，编码数组一次性转为设备张量。当前数据和网络可放入 8 GB GPU；更大的后续数据集应改用分批加载。设置随机种子、确定性算法和 CUBLAS 配置，并记录本机实际环境；跨 PyTorch 版本和硬件不保证逐位一致。

## 输出文件和新的预测样本

每次正式运行保存 `config.json`、`data_manifest.json`、`preprocessor.json`、`environment.json`、`source_snapshot.zip`、`train.log`、`history.json`、`best_model.pt`、`metrics.json` 和 `test_predictions.csv`。

指标逐任务给出 ROC AUC、Average Precision 和 LogLoss。AP 使用 `average_precision_score`，与梯形积分的 PR AUC 有区别。子集只有一个标签类别时 AUC 和 AP 写为 null，不伪装成 0。

预测 CSV 保留原始用户、视频、场景、日期、时间、三列标签与三列预测概率。`row_id` 是两份原始标准日志合并后、去重前的零基行索引；前 1,141,112 行来自早期日志，其余来自后期日志，不是曝光事件 ID。

预测新样本时，CSV 至少含 `user_id,video_id,tab,tag,video_duration` 五列，不要求行为标签；`video_duration` 单位必须是毫秒，`tag` 多个值需要 CSV 引号，例如 `"39,68"`。

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m baseline.predict --csv outputs/baseline_seed42/inference_examples.csv --output outputs/baseline_seed42/example_predictions.csv
```

未知 ID 和标签会使用 UNK，缺失标签使用 MISSING。模型按保存的预处理参数编码，不会用新样本重新建立词表。

第一版结果属于单随机种子的离线行为概率预测，不代表线上收益、请求级 NDCG 或比较实验结论。后续再运行对照和消融。
