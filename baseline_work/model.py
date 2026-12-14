from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import CATEGORY_FIELDS, TASKS, PAD


def mlp(input_dim: int, width: int, dropout: float) -> nn.Sequential:
    # 【改动2】：将传统的 ReLU 替换为 LLM 标配的 SiLU 激活函数，不仅梯度更平滑，而且写进报告极其契合“生成式大模型”主题
    return nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(), nn.Dropout(dropout),
                         nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout))


# ================= 新增模块 1：EPNet 与 SENet (你的工作，完全保留) =================

class EPNetGate(nn.Module):
    """底层个性化门控：用 Domain 特征生成 Gate 控制 Generic 特征"""
    def __init__(self, domain_dim: int, target_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(domain_dim, hidden_dim),
            nn.SiLU(), # 统一改用 SiLU
            nn.Linear(hidden_dim, target_dim),
            nn.Sigmoid()
        )

    def forward(self, domain_features):
        # 乘以 2.0 是 PEPNet 论文的经典设计，使特征权重期望保持在 1 附近
        return 2.0 * self.mlp(domain_features)


class SENet(nn.Module):
    """特征通道提权：Squeeze-and-Excitation"""
    def __init__(self, input_dim: int, reduction_ratio: int = 2):
        super().__init__()
        reduced_dim = max(1, input_dim // reduction_ratio)
        self.excitation = nn.Sequential(
            nn.Linear(input_dim, reduced_dim, bias=False),
            nn.SiLU(), # 统一改用 SiLU
            nn.Linear(reduced_dim, input_dim, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.excitation(x)

# ================= 新增模块 2：Token级交互 (呼应学长PPT路线) =================

class TokenInteraction(nn.Module):
    """
    Token-Level Self-Attention (TLSA) 模块
    将 5 个特征域 (User, Tab, Video, Tag, Dense) 视作 5 个 Token，利用多头注意力进行深层语义交互
    """
    def __init__(self, embed_dim: int, num_heads: int = 2):
        super().__init__()
        # batch_first=True 使得输入形状为 (Batch, Seq_len, Embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, token_seq):
        # token_seq 形状: [B, 5, 8]
        # Self-Attention 交互
        attn_out, _ = self.attention(token_seq, token_seq, token_seq)
        # 残差连接 + LayerNorm (Transformer 标准范式)
        out = self.norm(token_seq + attn_out)
        # 展平以便接入后续的 MLP/Cross 结构 -> 形状变回 [B, 40]
        return out.flatten(start_dim=1)

# ===================================================================


class FeatureEncoder(nn.Module):
    def __init__(self, vocab_sizes: dict, embedding_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleDict({name: nn.Embedding(size, embedding_dim, padding_idx=PAD)
                                         for name, size in vocab_sizes.items()})
        for embedding in self.embeddings.values():
            nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                embedding.weight[PAD].zero_()
        
        # 【改动1】：为了实现“Token化”，我们将原来的 2 维 dense 特征也投射到统一的 8 维 Embedding 空间
        self.dense_proj = nn.Linear(2, embedding_dim)
        
        # 记录不同特征域的维度 (每个Token都是 8 维)
        self.domain_dim = embedding_dim * 2       # user_id(8) + tab(8) = 16
        self.generic_dim = embedding_dim * 3      # video_id(8) + tag_mean(8) + dense_proj(8) = 24
        self.output_dim = self.domain_dim + self.generic_dim # 总计 40 维

    def forward(self, categorical, tags, dense):
        parts = {name: self.embeddings[name](categorical[:, i]) for i, name in enumerate(CATEGORY_FIELDS)}
        mask = tags.ne(PAD).unsqueeze(-1)
        tag_mean = (self.embeddings["tag"](tags) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        
        # 将 Dense 连续特征“Token化”
        dense_token = self.dense_proj(dense)
        
        domain_feats = torch.cat([parts["user_id"], parts["tab"]], dim=1)
        generic_feats = torch.cat([parts["video_id"], tag_mean, dense_token], dim=1)
        
        # 我们同时返回拼接好的平铺向量，以及用于 Attention 的 Token 序列格式 [B, 5, 8]
        flat_feats = torch.cat([domain_feats, generic_feats], dim=1)
        
        # 组装 5 个 Token: user, tab, video, tag, dense
        token_seq = torch.stack([parts["user_id"], parts["tab"], parts["video_id"], tag_mean, dense_token], dim=1)
        
        return flat_feats, token_seq


class MatrixCross(nn.Module):
    def __init__(self, input_dim: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(input_dim, input_dim) for _ in range(layers))

    def forward(self, x0):
        x = x0
        for linear in self.layers:
            x = x0 * linear(x) + x
        return x


class PLELayer(nn.Module):
    """每任务 1 专属专家，1 共享专家；末层不再生成共享分支。"""
    def __init__(self, input_dim: int, width: int, dropout: float, final: bool):
        super().__init__()
        self.task_experts = nn.ModuleList(mlp(input_dim, width, dropout) for _ in TASKS)
        self.shared_expert = mlp(input_dim, width, dropout)
        self.task_gates = nn.ModuleList(nn.Linear(input_dim, 2) for _ in TASKS)
        self.shared_gate = None if final else nn.Linear(input_dim, len(TASKS) + 1)

    def forward(self, branches):
        task_values = [expert(branches[i]) for i, expert in enumerate(self.task_experts)]
        shared_value = self.shared_expert(branches[-1])
        outputs = []
        for i, gate in enumerate(self.task_gates):
            weight = gate(branches[i]).softmax(dim=-1).unsqueeze(-1)
            candidates = torch.stack([task_values[i], shared_value], dim=1)
            outputs.append((candidates * weight).sum(dim=1))
        if self.shared_gate is not None:
            weight = self.shared_gate(branches[-1]).softmax(dim=-1).unsqueeze(-1)
            candidates = torch.stack(task_values + [shared_value], dim=1)
            outputs.append((candidates * weight).sum(dim=1))
        return outputs


class DCNPle(nn.Module):
    def __init__(self, vocab_sizes: dict, cfg: dict):
        super().__init__()
        if cfg["ple_layers"] < 2:
            raise ValueError("第一版使用至少两层 PLE。")
        
        self.encoder = FeatureEncoder(vocab_sizes, cfg["embedding_dim"])
        
        # 1. 引入 Token级自注意力 (完全契合学长PPT)
        self.token_interaction = TokenInteraction(embed_dim=cfg["embedding_dim"])
        
        # 2. 初始化 EPNet 与 SENet
        self.epnet = EPNetGate(domain_dim=self.encoder.domain_dim, target_dim=self.encoder.generic_dim)
        self.senet = SENet(input_dim=self.encoder.output_dim) # 现在是 40 维
        
        # 3. 原有的 Cross 与 PLE
        self.cross = MatrixCross(self.encoder.output_dim, cfg["cross_layers"])
        width = cfg["expert_width"]
        self.ple = nn.ModuleList(
            PLELayer(self.encoder.output_dim if i == 0 else width, width, cfg["dropout"], final=i == cfg["ple_layers"] - 1)
            for i in range(cfg["ple_layers"])
        )
        # 任务塔也升级了 SiLU 激活函数
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, cfg["tower_width"]), nn.SiLU(), nn.Dropout(cfg["dropout"]),
                          nn.Linear(cfg["tower_width"], 1)) for _ in TASKS
        )

    def forward(self, categorical, tags, dense):
        # 1. 从 Encoder 获取特征
        flat_base, token_seq = self.encoder(categorical, tags, dense)
        
        # 2. 进行 Token-Level Attention 预交互 (提取全局上下文)
        # 这就是你在结题里可以吹的“引入Transformer架构进行多模态信息早期融合”
        x_attn = self.token_interaction(token_seq)
        
        # 3. 剥离 Domain 与 Generic (动态适配 Scale-up 维度)
        d_dim = self.encoder.domain_dim
        domain_feats = x_attn[:, :d_dim]
        generic_feats = x_attn[:, d_dim:]
        
        # 4. EPNet 底层门控融合
        gate_weight = self.epnet(domain_feats)
        gated_generic = generic_feats * gate_weight
        
        # 将特征拼回 40 维
        x_gated = torch.cat([domain_feats, gated_generic], dim=1)
        
        # 5. SENet 特征通道提权
        x_senet = self.senet(x_gated)
        
        # 6. DCNv2 显式特征交叉
        x_cross = self.cross(x_senet)
        
        # 7. PLE 多任务分发
        branches = [x_cross] * (len(TASKS) + 1)
        for layer in self.ple:
            branches = layer(branches)
            
        return torch.cat([tower(branches[i]) for i, tower in enumerate(self.towers)], dim=1)


def multitask_loss(logits, labels):
    task_losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean(dim=0)
    return task_losses.sum(), task_losses



    # ================= 新增：Route 2 (OneTrans 模拟路线) 统一 Token 主干 =================

class UnifiedTokenBackbone(nn.Module):
    """
    模拟 OneTrans 的 S/NS 统一主干 (Sequence/Non-Sequence Unified Backbone)
    使用 Transformer Encoder 进行深层 Token 交互
    """
    def __init__(self, embed_dim: int, num_heads: int = 2, num_layers: int = 2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu", # 契合大模型
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, token_seq):
        # token_seq: [Batch, Num_Tokens(5), Embed_Dim]
        # Transformer 全局交互
        out = self.transformer(token_seq)
        # 展平以便接入多任务 PLE 塔
        return out.flatten(start_dim=1)


class TransPle(nn.Module):
    """
    Route 2 核心模型：Feature Encoder -> Transformer Token Backbone -> PLE Towers
    """
    def __init__(self, vocab_sizes: dict, cfg: dict):
        super().__init__()
        self.encoder = FeatureEncoder(vocab_sizes, cfg["embedding_dim"])
        
        # 核心替换：使用 Transformer 代替 DCNv2 Cross
        # 注意：这里我们强制要求每个 token 的维度必须能被 attention heads (默认2) 整除
        embed_dim = cfg["embedding_dim"]
        self.transformer_backbone = UnifiedTokenBackbone(
            embed_dim=embed_dim, 
            num_heads=2 if embed_dim % 2 == 0 else 1, 
            num_layers=cfg.get("trans_layers", 2)
        )
        
        width = cfg["expert_width"]
        # PLE 的输入维度是 5个token * embedding_dim
        ple_input_dim = 5 * embed_dim 
        
        self.ple = nn.ModuleList(
            PLELayer(ple_input_dim if i == 0 else width, width, cfg["dropout"], final=i == cfg["ple_layers"] - 1)
            for i in range(cfg["ple_layers"])
        )
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, cfg["tower_width"]), nn.SiLU(), nn.Dropout(cfg["dropout"]),
                          nn.Linear(cfg["tower_width"], 1)) for _ in TASKS
        )

    def forward(self, categorical, tags, dense):
        # 1. 拿到 Token 序列 (5个Token)
        _, token_seq = self.encoder(categorical, tags, dense)
        
        # 2. Transformer 统一主干交互
        x_trans = self.transformer_backbone(token_seq)
        
        # 3. PLE 多任务分发
        branches = [x_trans] * (len(TASKS) + 1)
        for layer in self.ple:
            branches = layer(branches)
            
        return torch.cat([tower(branches[i]) for i, tower in enumerate(self.towers)], dim=1)