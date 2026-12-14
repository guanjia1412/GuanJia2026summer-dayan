# 大模型生成式推荐前沿探索（KuaiRand-Pure 预实验代码）

本仓库为大学生研究计划（项目编号：20252056）在公开数据集 **KuaiRand-Pure** 上的全部实验与可视化代码，围绕“传统特征交叉精排 → OneTrans 统一序列主干 → 协同层级 Semantic ID → CARE 大模型级联推理”三阶段主线展开。

## 目录结构
- `baseline/seq_data.py`：严格按时间戳防穿越构建用户历史行为序列缓存（含跳过/点击/长播/点赞动作码）
- `baseline/seq_model.py` & `baseline/train_seq.py`：强传统基线（`SeqDCNPle`）与轻量 OneTrans 主干（`SeqOneTransPle`）的序列 Scale-up 对照实验
- `baseline/build_semantic_ids.py` & `baseline/train_semid.py`：3 层残差 K-Means 协同 Semantic ID 量化与长尾视频分频段消融
- `baseline/care_llm_rerank.py`：基于 CARE 思路调用 DeepSeek API 的边界难样本级联推理与校准评测
- `plot_report_figures.py`：一键生成报告所需的 4 张高清分析图
- `outputs/`：各阶段完整评测指标（`metrics.json`、`care_report.json`）、训练日志与高清图表（已剔除大体积权重文件）

## 复现命令
> 请先将官方 [KuaiRand-Pure](https://github.com/chongminggao/KuaiRand) 原始压缩包放置于 `work/KuaiRand-Pure.tar.gz`。

```bash
# 1. 构建基础缓存与防穿越历史序列缓存
python -m baseline.data
python -m baseline.seq_data

# 2. 阶段一：历史序列 Scale-up 对比（以 L=20 为例）
python -m baseline.train_seq --route DCN --seq-len 20 --dim 16 --output-dir outputs/seq_dcn_L20
python -m baseline.train_seq --route ONETRANS --seq-len 20 --dim 16 --output-dir outputs/seq_onetrans_L20

# 3. 阶段二：3 层残差 K-Means 协同 Semantic ID 递进消融
python -m baseline.build_semantic_ids
python -m baseline.train_semid

# 4. 阶段三：CARE 边界难样本级联推理（需提供 DeepSeek API Key）
python -m baseline.care_llm_rerank --api-key YOUR_DEEPSEEK_API_KEY --limit 300

# 5. 一键生成报告实验图
python plot_report_figures.py
