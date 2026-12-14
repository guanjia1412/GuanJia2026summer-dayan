"""支持用户历史行为序列的双路线对比模型（核显 CPU 极速优化版）。

Route 1 (DCN): 保留你的 TokenInteraction + EPNetGate + SENet + DCNv2 + PLE，历史序列采用均值池化融合。
Route 2 (ONETRANS): 模拟 OneTrans S/NS 统一主干，将 [5个NS静态Token + L个历史行为S Token] 送入 Pre-LN Transformer 全局交互，输出接入 PLE。
"""
from __future__ import annotations

import torch
from torch import nn

from .data import CATEGORY_FIELDS, PAD, TASKS
from .model import EPNetGate, MatrixCross, PLELayer, SENet, TokenInteraction
from .seq_data import ACTION_VOCAB_SIZE


class SeqFeatureEncoder(nn.Module):
    """统一编码当前 5 个静态特征 (NS Tokens) 与 L 个历史行为特征 (S Tokens)。"""

    def __init__(self, vocab_sizes: dict, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(size, embedding_dim, padding_idx=PAD)
                for name, size in vocab_sizes.items()
            }
        )
        self.action_emb = nn.Embedding(ACTION_VOCAB_SIZE, embedding_dim, padding_idx=PAD)

        for emb in list(self.embeddings.values()) + [self.action_emb]:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[PAD].zero_()

        self.dense_proj = nn.Linear(2, embedding_dim)

    def encode_static(self, categorical: torch.Tensor, tags: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        parts = {name: self.embeddings[name](categorical[:, i]) for i, name in enumerate(CATEGORY_FIELDS)}
        mask = tags.ne(PAD).unsqueeze(-1)
        tag_mean = (self.embeddings["tag"](tags) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        dense_token = self.dense_proj(dense)
        # 5 个 NS Token: [user, tab, video, tag, dense] -> [B, 5, D]
        return torch.stack([parts["user_id"], parts["tab"], parts["video_id"], tag_mean, dense_token], dim=1)

    def encode_history(
        self,
        hist_vid: torch.Tensor,
        hist_tag: torch.Tensor,
        hist_act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 历史每个行为 Token 融合：视频语义 + 标签语义 + 历史动作类型(跳过/点击/长播/点赞)
        h_mask = hist_act.ne(PAD)  # [B, L] bool, True 表示有效历史
        h_vid = self.embeddings["video_id"](hist_vid)
        h_tag = self.embeddings["tag"](hist_tag)
        h_act = self.action_emb(hist_act)
        s_tokens = (h_vid + h_tag + h_act) * h_mask.unsqueeze(-1)
        return s_tokens, h_mask


class SeqDCNPle(nn.Module):
    """Route 1：传统深度学习路线（历史均值池化 + 你的 TokenAttn/EPNet/SENet + DCNv2 + PLE）。"""

    def __init__(self, vocab_sizes: dict, cfg: dict, seq_len: int = 0):
        super().__init__()
        self.seq_len = seq_len
        dim = cfg["embedding_dim"]
        self.encoder = SeqFeatureEncoder(vocab_sizes, dim)

        self.num_tokens = 6 if seq_len > 0 else 5
        self.domain_dim = 2 * dim  # user + tab
        self.generic_dim = (self.num_tokens - 2) * dim
        self.total_dim = self.num_tokens * dim

        num_heads = 2 if dim % 2 == 0 else 1
        self.token_interaction = TokenInteraction(embed_dim=dim, num_heads=num_heads)
        self.epnet = EPNetGate(domain_dim=self.domain_dim, target_dim=self.generic_dim)
        self.senet = SENet(input_dim=self.total_dim)
        self.cross = MatrixCross(self.total_dim, cfg["cross_layers"])

        width = cfg["expert_width"]
        self.ple = nn.ModuleList(
            PLELayer(self.total_dim if i == 0 else width, width, cfg["dropout"], final=(i == cfg["ple_layers"] - 1))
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

    def forward(self, categorical, tags, dense, hist_vid=None, hist_tag=None, hist_act=None):
        ns_tokens = self.encoder.encode_static(categorical, tags, dense)  # [B, 5, D]

        if self.seq_len > 0 and hist_vid is not None:
            s_tokens, h_mask = self.encoder.encode_history(hist_vid, hist_tag, hist_act)
            # 传统路线：对历史序列做均值池化，压缩成 1 个历史聚合 Token
            hist_pool = s_tokens.sum(dim=1) / h_mask.sum(dim=1, keepdim=True).clamp_min(1)
            token_seq = torch.cat([ns_tokens, hist_pool.unsqueeze(1)], dim=1)  # [B, 6, D]
        else:
            token_seq = ns_tokens  # [B, 5, D]

        x_attn = self.token_interaction(token_seq)
        domain_feats = x_attn[:, :self.domain_dim]
        generic_feats = x_attn[:, self.domain_dim:]
        gated_generic = generic_feats * self.epnet(domain_feats)
        x_gated = torch.cat([domain_feats, gated_generic], dim=1)
        x_senet = self.senet(x_gated)
        x_cross = self.cross(x_senet)

        branches = [x_cross] * (len(TASKS) + 1)
        for layer in self.ple:
            branches = layer(branches)
        return torch.cat([tower(branches[i]) for i, tower in enumerate(self.towers)], dim=1)


class PreLNTransformerBlock(nn.Module):
    """现代 LLM/OneTrans 风格 Pre-LN + SiLU Transformer Block（兼容 PyTorch CPU 确定性模式）。"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class SeqOneTransPle(nn.Module):
    """Route 2：轻量 OneTrans S/NS 统一主干（NS 静态 Token + S 历史行为 Token 联合自注意力）。"""

    def __init__(self, vocab_sizes: dict, cfg: dict, seq_len: int = 0):
        super().__init__()
        self.seq_len = seq_len
        dim = cfg["embedding_dim"]
        self.encoder = SeqFeatureEncoder(vocab_sizes, dim)

        # 区分 5 个 NS 特征位置 & L 个历史近期顺序（Recency Positional Embedding）
        self.ns_pos_emb = nn.Parameter(torch.randn(1, 5, dim) * 0.02)
        if seq_len > 0:
            self.s_pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        num_heads = 2 if dim % 2 == 0 else 1
        trans_layers = cfg.get("trans_layers", 1)
        self.blocks = nn.ModuleList(
            PreLNTransformerBlock(dim, num_heads=num_heads, dropout=cfg["dropout"])
            for _ in range(trans_layers)
        )
        self.final_norm = nn.LayerNorm(dim)

        # 读取经过历史全局交互后的 5 个 NS Token 送入 PLE（输出维度固定为 5*dim，便于公平 Scale-up）
        ple_input_dim = 5 * dim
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

    def forward(self, categorical, tags, dense, hist_vid=None, hist_tag=None, hist_act=None):
        ns_tokens = self.encoder.encode_static(categorical, tags, dense) + self.ns_pos_emb  # [B, 5, D]

        if self.seq_len > 0 and hist_vid is not None:
            s_tokens, h_mask = self.encoder.encode_history(hist_vid, hist_tag, hist_act)
            s_tokens = (s_tokens + self.s_pos_emb) * h_mask.unsqueeze(-1)
            x = torch.cat([ns_tokens, s_tokens], dim=1)  # [B, 5 + L, D]
            # MultiheadAttention 中 True 表示被 mask 掉的 PAD 位；前 5 个 NS Token 永远有效(False)
            ns_pad = torch.zeros((x.size(0), 5), dtype=torch.bool, device=x.device)
            s_pad = ~h_mask
            key_padding_mask = torch.cat([ns_pad, s_pad], dim=1)
        else:
            x = ns_tokens
            key_padding_mask = None

        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding_mask)
        x = self.final_norm(x)

        # 仅取出前 5 个已融合历史上下文的 NS Token 展平输入多任务 PLE
        ns_out = x[:, :5, :].flatten(start_dim=1)

        branches = [ns_out] * (len(TASKS) + 1)
        for layer in self.ple:
            branches = layer(branches)
        return torch.cat([tower(branches[i]) for i, tower in enumerate(self.towers)], dim=1)