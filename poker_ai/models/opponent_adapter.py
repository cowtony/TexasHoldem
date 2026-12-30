"""Stage 07 动手题：LoRA 风格在线对手适应（冻结 Base Model + 局部个性化参数 + KL 锚定）。

核心结构（和 LLM 的 Prompt Tuning + LoRA 微调一模一样）：
  - `self.base`: 冻结的通用底座 `ppo_best.pt`（22,103 参数全部 requires_grad=False）
  - `self.opp_embed`: 你专属的 16 维对手 Embedding 向量（可训练）
  - `self.policy_delta`: 零初始化的轻量残差策略头 Linear(64, 6)（可训练）
  - `self.value_delta`:  零初始化的轻量残差价值头 Linear(64, 1)（可训练）
  -> 全模型只微调 471 个参数（仅占 2.1%），开局第 0 手输出与 Base Model 严格一致！

完成 3 处 TODO（共约 22 行 PyTorch）后运行验收，然后就能直接开桌和你的 AI 单挑：
  .venv/bin/python -B harness.py grade ex07
  .venv/bin/python -B -m poker_ai.serving.cli_table --player mu_niu
"""

from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from poker_ai.engine.holdem import NUM_ACTIONS
from poker_ai.features.state_encoder import SLOT_NAMES, SLOT_OFFSETS
from poker_ai.models.poker_net import (
    MASK_FILL_VALUE,
    PokerNet,
    batch_encoded_observations,
    current_feature_schema,
)
from poker_ai.training.ppo_selfplay import RETURN_SCALE


OPP_SLOT_IDX = SLOT_NAMES.index("opponent_id")
OPP_OFFSET = SLOT_OFFSETS["opponent_id"]


class OpponentAdaptedNet(nn.Module):
    """Frozen Base `PokerNet` + tiny trainable per-opponent PEFT adapter."""

    def __init__(self, base_model, init_opp_id=0):
        super().__init__()
        self.base = base_model
        self.init_opp_id = int(init_opp_id)

        # TODO 1: 冻结 self.base 全部参数，并定义 3 个极小的可训练个性化参数：
        #   1. 遍历 self.base.parameters()，全部设置 p.requires_grad_(False)
        #   2. self.opp_embed = nn.Parameter(
        #          self.base.sparse_emb.weight[OPP_OFFSET + self.init_opp_id].detach().clone()
        #      )  # shape: [emb_dim]
        #   3. self.policy_delta = nn.Linear(self.base.hidden_dim, NUM_ACTIONS)
        #      self.value_delta  = nn.Linear(self.base.hidden_dim, 1)
        #      把 policy_delta 和 value_delta 的 weight、bias 全部零初始化（nn.init.zeros_），
        #      保证第 0 手未适应时与 base_model 输出严格一致（LoRA 零初始化思想）。
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.opp_embed = nn.Parameter(
            self.base.sparse_emb.weight[OPP_OFFSET + self.init_opp_id].detach().clone()
        )  # shape: [emb_dim]
        self.policy_delta = nn.Linear(self.base.hidden_dim, NUM_ACTIONS)
        self.value_delta = nn.Linear(self.base.hidden_dim, 1)
        nn.init.zeros_(self.policy_delta.weight)
        nn.init.zeros_(self.policy_delta.bias)
        nn.init.zeros_(self.value_delta.weight)
        nn.init.zeros_(self.value_delta.bias)

    @property
    def device(self):
        return self.base.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward_with_base(self, global_fids, dense, legal_mask):
        """同时返回 `(adapted_logits [B, 6], base_logits [B, 6], adapted_value [B])`。

        注意 `base_logits` 用于算 KL 锚定，需 `.detach()` 截断梯度。
        """
        # TODO 2: 用个人专属 `self.opp_embed` 替换 `opponent_id` 槽，过冻结主干，叠加残差头：
        #   1. embs = self.base.sparse_emb(global_fids).clone()          # [B, 11, D]
        #      embs[:, OPP_SLOT_IDX, :] = self.opp_embed.unsqueeze(0).expand(global_fids.size(0), -1)
        #   2. fm_vec = 0.5 * (embs.sum(dim=1).pow(2) - embs.pow(2).sum(dim=1))
        #      x = torch.cat([embs.reshape(global_fids.size(0), -1), fm_vec, dense], dim=1)
        #      h = self.base.mlp(x)                                      # [B, hidden_dim]
        #   3. raw_base = self.base.policy_head(h)
        #      base_logits = raw_base.masked_fill(~legal_mask, MASK_FILL_VALUE)
        #      adapted_logits = (raw_base + self.policy_delta(h)).masked_fill(~legal_mask, MASK_FILL_VALUE)
        #      value = (self.base.value_head(h) + self.value_delta(h)).squeeze(1)
        #   4. return adapted_logits, base_logits.detach(), value
        embs = self.base.sparse_emb(global_fids).clone()          # [B, 11, D]
        embs[:, OPP_SLOT_IDX, :] = self.opp_embed.unsqueeze(0).expand(global_fids.size(0), -1)
        fm_vec = 0.5 * (embs.sum(dim=1).pow(2) - embs.pow(2).sum(dim=1))
        x = torch.cat([embs.reshape(global_fids.size(0), -1), fm_vec, dense], dim=1)
        h = self.base.mlp(x)                                      # [B, hidden_dim]
        raw_base = self.base.policy_head(h)
        base_logits = raw_base.masked_fill(~legal_mask, MASK_FILL_VALUE)
        adapted_logits = (raw_base + self.policy_delta(h)).masked_fill(~legal_mask, MASK_FILL_VALUE)
        value = (self.base.value_head(h) + self.value_delta(h)).squeeze(1)
        return adapted_logits, base_logits.detach(), value

    def forward(self, global_fids, dense, legal_mask):
        adapted_logits, _, value = self.forward_with_base(global_fids, dense, legal_mask)
        return adapted_logits, value

    def select_action(self, encoded_obs, deterministic=False, temperature=1.0):
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        with torch.no_grad():
            fids, dense, mask = batch_encoded_observations([encoded_obs], device=self.device)
            ml, _, value = self.forward_with_base(fids, dense, mask)
            scaled = (ml / float(temperature)).masked_fill(~mask, MASK_FILL_VALUE)
            probs = torch.softmax(scaled, dim=-1)[0]
            if deterministic:
                act = int(probs.argmax().item())
            else:
                act = int(torch.distributions.Categorical(probs=probs).sample().item())
            return act, probs.tolist(), float(value[0].item())

    def save_adapter(self, path, metadata=None):
        """Only persist the tiny 471-float personal adapter (~few KB), never duplicating Base."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_schema": current_feature_schema(),
            "init_opp_id": self.init_opp_id,
            "opp_embed": self.opp_embed.detach().cpu(),
            "policy_delta": self.policy_delta.state_dict(),
            "value_delta": self.value_delta.state_dict(),
            "metadata": dict(metadata or {}),
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    def load_adapter(self, path):
        p = Path(path)
        if not p.exists():
            return {}
        payload = torch.load(p, map_location=self.device, weights_only=True)
        if payload.get("feature_schema") != current_feature_schema():
            raise ValueError("Adapter feature_schema mismatch")
        with torch.no_grad():
            self.opp_embed.copy_(payload["opp_embed"].to(self.device))
        self.policy_delta.load_state_dict(payload["policy_delta"])
        self.value_delta.load_state_dict(payload["value_delta"])
        return dict(payload.get("metadata") or {})


def online_adapt_step(
    adapted_net,
    optimizer,
    transitions,
    epochs=3,
    clip_eps=0.2,
    value_coef=0.5,
    kl_coef=0.05,
    max_grad_norm=1.0,
):
    """只更新个性化 Adapter 参数的 KL-锚定在线 PPO 步，防止小样本灾难性遗忘。

    返回指标字典：{"total_loss", "policy_loss", "value_loss", "kl"}
    """
    if not transitions:
        raise ValueError("transitions must be non-empty")

    device = adapted_net.device
    fids, dense, mask = batch_encoded_observations([t.encoded_obs for t in transitions], device=device)
    actions = torch.tensor([t.action for t in transitions], dtype=torch.long, device=device)
    old_lp = torch.tensor([t.old_log_prob for t in transitions], dtype=torch.float32, device=device)
    old_val = torch.tensor([t.old_value for t in transitions], dtype=torch.float32, device=device)
    returns = torch.tensor([t.return_bb / RETURN_SCALE for t in transitions], dtype=torch.float32, device=device)

    advantages = returns - old_val
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)

    trainable = adapted_net.trainable_parameters()
    last_metrics = None

    # TODO 3: 循环 `epochs` 轮，每轮执行：
    #   1. optimizer.zero_grad()
    #   2. ml, base_ml, vals = adapted_net.forward_with_base(fids, dense, mask)
    #   3. PPO 裁剪策略损失：
    #      dist = torch.distributions.Categorical(logits=ml)
    #      ratio = torch.exp(dist.log_prob(actions) - old_lp)
    #      p_loss = -torch.min(ratio * advantages, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages).mean()
    #   4. Critic 损失：v_loss = F.mse_loss(vals, returns)
    #   5. KL 锚定损失（防止偏离 Base 太远）：
    #      base_probs = torch.softmax(base_ml, dim=-1)
    #      kl = (base_probs * (torch.log_softmax(base_ml, dim=-1) - torch.log_softmax(ml, dim=-1))).sum(dim=-1).mean()
    #   6. total = p_loss + value_coef * v_loss + kl_coef * kl
    #      total.backward()
    #      nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    #      optimizer.step()
    #   7. 更新 last_metrics = {"total_loss": ..., "policy_loss": ..., "value_loss": ..., "kl": ...}
    for epoch in range(epochs):
        optimizer.zero_grad()
        ml, base_ml, vals = adapted_net.forward_with_base(fids, dense, mask)
        dist = torch.distributions.Categorical(logits=ml)
        ratio = torch.exp(dist.log_prob(actions) - old_lp)
        p_loss = -torch.min(ratio * advantages, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages).mean()
        v_loss = F.mse_loss(vals, returns)
        base_probs = torch.softmax(base_ml, dim=-1)
        kl = (base_probs * (torch.log_softmax(base_ml, dim=-1) - torch.log_softmax(ml, dim=-1))).sum(dim=-1).mean()
        total = p_loss + value_coef * v_loss + kl_coef * kl
        total.backward()
        nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        last_metrics = {
            "total_loss": float(total.item()),
            "policy_loss": float(p_loss.item()),
            "value_loss": float(v_loss.item()),
            "kl": float(kl.item()),
        }
    return last_metrics
