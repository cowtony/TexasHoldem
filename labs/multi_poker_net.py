"""Stage 09B 动手题：6 人多人桌 PyTorch 模型（单值 Embedding + 变长多对手 nn.EmbeddingBag + FM + MLP）。

这是搜广推最核心的变长多值稀疏算子 `nn.EmbeddingBag(indices, offsets, mode="mean")` 的实战落地：
  - 单挑时桌上只有 1 个对手 -> 普通 `nn.Embedding` 查 1 行；
  - 6 人桌当前未弃牌的对手数量在 1~5 之间动态变化 -> 用 `nn.EmbeddingBag` 把所有在池对手的
    向量池化成 1 条 `[B, D]` 的“当前牌桌对手群体向量”，再和 10 个单值槽拼成 `[B, 11, D]` 做 FM 交互！

完成 3 处 TODO（共约 22 行 PyTorch）后运行验收：
  .venv/bin/python -B harness.py grade ex08
"""

from pathlib import Path
import torch
from torch import nn

from poker_ai.engine.holdem import NUM_ACTIONS
from poker_ai.features.multi_state_encoder import (
    MULTI_DENSE_DIM,
    MULTI_DENSE_NAMES,
    MULTI_SINGLE_SLOT_NAMES,
    MULTI_SINGLE_SLOT_SPEC,
    MULTI_SINGLE_VOCAB,
    OPP_VOCAB_SIZE,
    batch_multi_observations,
)
from poker_ai.models.poker_net import MASK_FILL_VALUE


NUM_SINGLE_SLOTS = len(MULTI_SINGLE_SLOT_NAMES)  # 10 个单值槽
TOTAL_EFFECTIVE_SLOTS = NUM_SINGLE_SLOTS + 1     # 10 个单值槽 + 1 个 EmbeddingBag 池化出的对手群体槽 = 11


def current_multi_schema():
    return {
        "single_slot_spec": [list(x) for x in MULTI_SINGLE_SLOT_SPEC],
        "opp_vocab_size": OPP_VOCAB_SIZE,
        "dense_features": list(MULTI_DENSE_NAMES),
        "num_actions": NUM_ACTIONS,
    }


class MultiPokerNet(nn.Module):
    """6-Max DeepFM Actor-Critic with `nn.EmbeddingBag` for variable-length active opponents."""

    def __init__(self, emb_dim=16, hidden_dim=64):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        # 拼接维度：11 个槽展平 (11 * D) + FM 二阶交互向量 (D) + 9 维 Dense
        mlp_in_dim = (TOTAL_EFFECTIVE_SLOTS + 1) * self.emb_dim + MULTI_DENSE_DIM

        # TODO 1: 定义 5 个核心 PyTorch 模块：
        #   1. self.slot_emb = nn.Embedding(MULTI_SINGLE_VOCAB, self.emb_dim)
        #      （用 nn.init.normal_(self.slot_emb.weight, std=0.05) 初始化）
        #   2. self.opp_bag = nn.EmbeddingBag(OPP_VOCAB_SIZE, self.emb_dim, mode="mean")
        #      （用 nn.init.normal_(self.opp_bag.weight, std=0.05) 初始化）
        #      作用：吃进一维拼接的 opp_flat_ids 和每个样本起始位置 opp_offsets，
        #      自动把每个样本 1~5 个在池对手的 Embedding 求平均，输出 [B, emb_dim]！
        #   3. self.mlp: 两层 Linear + ReLU（mlp_in_dim -> hidden_dim -> hidden_dim）
        #   4. self.policy_head = nn.Linear(self.hidden_dim, NUM_ACTIONS)
        #   5. self.value_head  = nn.Linear(self.hidden_dim, 1)
        self.slot_emb = nn.Embedding(MULTI_SINGLE_VOCAB, self.emb_dim)
        nn.init.normal_(self.slot_emb.weight, std=0.05)
        self.opp_bag = nn.EmbeddingBag(OPP_VOCAB_SIZE, self.emb_dim, mode="mean")
        nn.init.normal_(self.opp_bag.weight, std=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(self.hidden_dim, NUM_ACTIONS)
        self.value_head = nn.Linear(self.hidden_dim, 1)



    @property
    def device(self):
        return self.slot_emb.weight.device

    def forward(self, single_fids, opp_flat_ids, opp_offsets, dense, legal_mask):
        """前向传播。

        参数：
          single_fids:  LongTensor  [B, 10]      (10 个单值稀疏槽)
          opp_flat_ids: LongTensor  [TotalOpps]  (batch 内所有样本在池对手 ID 拼成的一维张量)
          opp_offsets:  LongTensor  [B]          (每个样本在 opp_flat_ids 中的起始下标)
          dense:        FloatTensor [B, 9]
          legal_mask:   BoolTensor  [B, 6]

        返回：
          `(masked_logits [B, 6], value [B])`
        """
        if not legal_mask.any(dim=1).all().item():
            raise ValueError("Every sample in legal_mask must have at least one legal action")

        # TODO 2: 单值查表 + EmbeddingBag 多对手池化 + FM 二阶交互 + MLP 双头：
        #   1. slot_embs = self.slot_emb(single_fids)                    # [B, 10, D]
        #   2. opp_vec = self.opp_bag(opp_flat_ids, opp_offsets)         # [B, D]
        #   3. all_embs = torch.cat([slot_embs, opp_vec.unsqueeze(1)], dim=1)  # [B, 11, D]
        #   4. fm_vec = 0.5 * (all_embs.sum(dim=1).pow(2) - all_embs.pow(2).sum(dim=1))  # [B, D]
        #   5. flat_embs = all_embs.reshape(all_embs.size(0), -1)        # [B, 11 * D]
        #   6. x = torch.cat([flat_embs, fm_vec, dense], dim=1)          # [B, 12 * D + 9]
        #   7. h = self.mlp(x)
        #   8. masked_logits = self.policy_head(h).masked_fill(~legal_mask, MASK_FILL_VALUE)
        #      value = self.value_head(h).squeeze(1)
        #   9. return masked_logits, value
        slot_embs = self.slot_emb(single_fids)                    # [B, 10, D]
        opp_vec = self.opp_bag(opp_flat_ids, opp_offsets)         # [B, D]
        all_embs = torch.cat([slot_embs, opp_vec.unsqueeze(1)], dim=1)  # [B, 11, D]
        fm_vec = 0.5 * (all_embs.sum(dim=1).pow(2) - all_embs.pow(2).sum(dim=1))  # [B, D]
        flat_embs = all_embs.reshape(all_embs.size(0), -1)        # [B, 11 * D]
        x = torch.cat([flat_embs, fm_vec, dense], dim=1)          # [B, 12 * D + 9]
        h = self.mlp(x)
        masked_logits = self.policy_head(h).masked_fill(~legal_mask, MASK_FILL_VALUE)
        value = self.value_head(h).squeeze(1)
        return masked_logits, value
        

    def select_action(self, encoded_obs, deterministic=False, temperature=1.0):
        """单步 6 人桌推理，返回 `(action_id: int, probs: list[float], value: float)`。"""
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        # TODO 3: 在 torch.no_grad() 下用 batch_multi_observations([encoded_obs], device=self.device)
        #   前向推理、按 temperature 缩放并重涂 MASK_FILL_VALUE、softmax 后按 deterministic 选动作返回。
        with torch.no_grad():
            sf, flat_o, offs, dense, mask = batch_multi_observations([encoded_obs], device=self.device)
            masked_logits, value = self(sf, flat_o, offs, dense, mask)
            scaled = (masked_logits / temperature).masked_fill(~mask, MASK_FILL_VALUE)
            probs = torch.softmax(scaled, dim=-1)[0]
            if deterministic:
                action_id = int(probs.argmax().item())
            else:
                action_id = int(torch.distributions.Categorical(probs=probs).sample().item())
            return action_id, probs.tolist(), float(value[0].item())

    def save_checkpoint(self, path, metadata=None):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": {"emb_dim": self.emb_dim, "hidden_dim": self.hidden_dim},
            "feature_schema": current_multi_schema(),
            "state_dict": self.state_dict(),
            "metadata": dict(metadata or {}),
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    @classmethod
    def load_checkpoint(cls, path, map_location="cpu"):
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        if payload.get("feature_schema") != current_multi_schema():
            raise ValueError("MultiPokerNet checkpoint feature_schema mismatch")
        cfg = payload["model_config"]
        model = cls(emb_dim=cfg["emb_dim"], hidden_dim=cfg["hidden_dim"])
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        return model, dict(payload.get("metadata") or {})
