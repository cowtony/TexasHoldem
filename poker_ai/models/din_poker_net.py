"""Stage 09B 进阶动手题：工业级 DIN Target Attention（Q/K/V + Mask）2..10 人通用德扑模型。

外层的单值查表、FM 二阶交互、MLP、双头和 Checkpoint 已经封装好。
你只需要聚焦在最核心的 `OpponentTargetAttention`（共 2 处 TODO，约 16 行纯 PyTorch），
亲手写出同时支配搜广推 DIN 和大模型 Transformer 的 Scaled Dot-Product Attention！

完成后运行验收：
  .venv/bin/python -B harness.py grade ex09
"""

from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from poker_ai.engine.holdem import NUM_ACTIONS
from poker_ai.features.multi_state_encoder import (
    MAX_OPPS,
    MULTI_DENSE_DIM,
    MULTI_DENSE_NAMES,
    MULTI_SINGLE_SLOT_NAMES,
    MULTI_SINGLE_SLOT_SPEC,
    MULTI_SINGLE_VOCAB,
    OPP_STATE_VOCAB,
    OPP_VOCAB_SIZE,
    batch_attention_observations,
)
from poker_ai.models.poker_net import MASK_FILL_VALUE


NUM_SINGLE_SLOTS = len(MULTI_SINGLE_SLOT_NAMES)  # 10
TOTAL_EFFECTIVE_SLOTS = NUM_SINGLE_SLOTS + 1     # 10 单值槽 + 1 个 Attention 聚合出的对手向量 = 11


def current_din_schema():
    return {
        "arch": "din_target_attention_v2",
        "single_slot_spec": [list(x) for x in MULTI_SINGLE_SLOT_SPEC],
        "opp_vocab_size": OPP_VOCAB_SIZE,
        "opp_state_vocab": OPP_STATE_VOCAB,
        "max_opps": MAX_OPPS,
        "dense_features": list(MULTI_DENSE_NAMES),
        "num_actions": NUM_ACTIONS,
    }


class OpponentTargetAttention(nn.Module):
    """DIN / Scaled Dot-Product Target Attention over up to 9 opponents (2..10 player tables)."""

    def __init__(self, query_dim, emb_dim=16):
        super().__init__()
        self.query_dim = int(query_dim)
        self.emb_dim = int(emb_dim)

        # TODO 1: 定义 Target Attention 所需的 5 个子层：
        #   1. self.opp_id_emb    = nn.Embedding(OPP_VOCAB_SIZE, self.emb_dim)   # 对手身份向量
        #   2. self.opp_state_emb = nn.Embedding(OPP_STATE_VOCAB, self.emb_dim)  # 对手本手状态向量(弃牌/过牌/当前进攻者/全下)
        #      （两个 Embedding 均用 nn.init.normal_(..., std=0.05) 初始化）
        #   3. self.q_proj = nn.Linear(self.query_dim, self.emb_dim)  # 把当前牌局上下文映射成 Query
        #   4. self.k_proj = nn.Linear(self.emb_dim, self.emb_dim)    # 把每个对手特征映射成 Key
        #   5. self.v_proj = nn.Linear(self.emb_dim, self.emb_dim)    # 把每个对手特征映射成 Value
        self.opp_id_emb = nn.Embedding(OPP_VOCAB_SIZE, self.emb_dim)
        nn.init.normal_(self.opp_id_emb.weight, std=0.05)
        self.opp_state_emb = nn.Embedding(OPP_STATE_VOCAB, self.emb_dim)
        nn.init.normal_(self.opp_state_emb.weight, std=0.05)
        self.q_proj = nn.Linear(self.query_dim, self.emb_dim)
        self.k_proj = nn.Linear(self.emb_dim, self.emb_dim)
        self.v_proj = nn.Linear(self.emb_dim, self.emb_dim)



    def forward(self, query_ctx, opp_seat_ids, opp_seat_states, opp_valid_mask):
        """计算加权对手表征向量与每个座位的注意力权重。

        参数：
          query_ctx:       FloatTensor [B, query_dim]  (当前局面上下文：牌面槽汇总 + Dense)
          opp_seat_ids:    LongTensor  [B, 5]          (顺时针 5 个对手座位 ID)
          opp_seat_states: LongTensor  [B, 5]          (5 个座位的当前状态 0..5)
          opp_valid_mask:  BoolTensor  [B, 5]          (True=在池有效对手，False=已弃牌/空位)

        返回：
          `(opp_vec [B, D], attn_weights [B, 5])`
        """
        # TODO 2: 实现经典的 Scaled Dot-Product Target Attention（8 行纯 PyTorch）：
        #   1. opp_feat = self.opp_id_emb(opp_seat_ids) + self.opp_state_emb(opp_seat_states)  # [B, 5, D]
        #   2. q = self.q_proj(query_ctx).unsqueeze(1)                                         # [B, 1, D]
        #   3. k = self.k_proj(opp_feat)                                                       # [B, 5, D]
        #   4. v = self.v_proj(opp_feat)                                                       # [B, 5, D]
        #   5. scores = (q * k).sum(dim=-1) / (self.emb_dim ** 0.5)                            # [B, 5]
        #   6. scores = scores.masked_fill(~opp_valid_mask, MASK_FILL_VALUE)                   # [B, 5]
        #   7. attn_weights = torch.softmax(scores, dim=-1)                                    # [B, 5]
        #   8. opp_vec = (attn_weights.unsqueeze(-1) * v).sum(dim=1)                           # [B, D]
        #   9. return opp_vec, attn_weights
        opp_feat = self.opp_id_emb(opp_seat_ids) + self.opp_state_emb(opp_seat_states)  # [B, 5, D]
        q = self.q_proj(query_ctx).unsqueeze(1)                                         # [B, 1, D]
        k = self.k_proj(opp_feat)                                                       # [B, 5, D]
        v = self.v_proj(opp_feat)                                                       # [B, 5, D]
        scores = (q * k).sum(dim=-1) / (self.emb_dim ** 0.5)                            # [B, 5]
        scores = scores.masked_fill(~opp_valid_mask, MASK_FILL_VALUE)                   # [B, 5]
        attn_weights = torch.softmax(scores, dim=-1)                                    # [B, 5]
        opp_vec = (attn_weights.unsqueeze(-1) * v).sum(dim=1)                           # [B, D]
        return opp_vec, attn_weights


class DINPokerNet(nn.Module):
    """Unified 2..10-Player DeepFM + DIN Target Attention Actor-Critic."""

    def __init__(self, emb_dim=16, hidden_dim=64):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_emb = nn.Embedding(MULTI_SINGLE_VOCAB, self.emb_dim)
        nn.init.normal_(self.slot_emb.weight, std=0.05)

        # Query context = pooled single-slot embeddings (D) + dense features (9).
        query_dim = self.emb_dim + MULTI_DENSE_DIM
        self.opp_attn = OpponentTargetAttention(query_dim=query_dim, emb_dim=self.emb_dim)

        mlp_in_dim = (TOTAL_EFFECTIVE_SLOTS + 1) * self.emb_dim + MULTI_DENSE_DIM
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

    def forward_with_attention(self, single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask):
        if not legal_mask.any(dim=1).all().item():
            raise ValueError("Every sample in legal_mask must have at least one legal action")
        slot_embs = self.slot_emb(single_fids)                                  # [B, 10, D]
        query_ctx = torch.cat([slot_embs.mean(dim=1), dense], dim=1)            # [B, D + 9]
        opp_vec, attn_weights = self.opp_attn(query_ctx, opp_seat_ids, opp_seat_states, opp_valid_mask)
        all_embs = torch.cat([slot_embs, opp_vec.unsqueeze(1)], dim=1)          # [B, 11, D]
        fm_vec = 0.5 * (all_embs.sum(dim=1).pow(2) - all_embs.pow(2).sum(dim=1))
        flat_embs = all_embs.reshape(all_embs.size(0), -1)
        x = torch.cat([flat_embs, fm_vec, dense], dim=1)
        h = self.mlp(x)
        masked_logits = self.policy_head(h).masked_fill(~legal_mask, MASK_FILL_VALUE)
        value = self.value_head(h).squeeze(1)
        return masked_logits, value, attn_weights

    def forward(self, single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask):
        masked_logits, value, _ = self.forward_with_attention(
            single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask
        )
        return masked_logits, value

    def select_action_with_attention(self, encoded_obs, deterministic=False, temperature=1.0):
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        with torch.no_grad():
            sf, oids, osts, omask, dense, lmask = batch_attention_observations([encoded_obs], device=self.device)
            ml, val, attn = self.forward_with_attention(sf, oids, osts, omask, dense, lmask)
            scaled = (ml / float(temperature)).masked_fill(~lmask, MASK_FILL_VALUE)
            probs = torch.softmax(scaled, dim=-1)[0]
            if deterministic:
                act = int(probs.argmax().item())
            else:
                act = int(torch.distributions.Categorical(probs=probs).sample().item())
            return act, probs.tolist(), float(val[0].item()), attn[0].tolist()

    def select_action(self, encoded_obs, deterministic=False, temperature=1.0):
        act, probs, val, _ = self.select_action_with_attention(
            encoded_obs, deterministic=deterministic, temperature=temperature
        )
        return act, probs, val

    def save_checkpoint(self, path, metadata=None):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": {"emb_dim": self.emb_dim, "hidden_dim": self.hidden_dim},
            "feature_schema": current_din_schema(),
            "state_dict": self.state_dict(),
            "metadata": dict(metadata or {}),
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    @classmethod
    def load_checkpoint(cls, path, map_location="cpu"):
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        if payload.get("feature_schema") != current_din_schema():
            raise ValueError("DINPokerNet checkpoint feature_schema mismatch")
        cfg = payload["model_config"]
        model = cls(emb_dim=cfg["emb_dim"], hidden_dim=cfg["hidden_dim"])
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        return model, dict(payload.get("metadata") or {})


class DINOpponentAdapter(nn.Module):
    """Attention-Gated LoRA + Prompt-Tuning adapter for unified 2..10-player `DINPokerNet`.

    Freezes 100% of `base` (23,383 params) and trains ONLY 471 personal parameters:
      - `opp_embed`    (16):  personal opponent style embedding (initialized from `#0` prior)
      - `policy_delta` (390): zero-init residual policy head `Linear(64, 6)`
      - `value_delta`  (65):  zero-init residual value head `Linear(64, 1)`

    Multi-way safety via DIN Attention Gating:
      `w_target = sum(attn_weights * ((opp_seat_ids == target_opp_id) & opp_valid_mask))`
      `adapted_logits = base_logits + w_target * policy_delta(h)`
    -> When the human folded (`w_target == 0`), the adapter shuts off cleanly with zero
       leakage to other seats; in 2-player Heads-Up (`w_target == 1`), it degenerates
       exactly to classic Heads-Up LoRA.
    """

    def __init__(self, base_model, target_opp_id=1, init_opp_id=0):
        super().__init__()
        self.base = base_model
        self.target_opp_id = int(target_opp_id)
        self.init_opp_id = int(init_opp_id)

        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()

        self.opp_embed = nn.Parameter(
            self.base.opp_attn.opp_id_emb.weight[self.init_opp_id].detach().clone()
        )
        self.policy_delta = nn.Linear(self.base.hidden_dim, NUM_ACTIONS)
        self.value_delta = nn.Linear(self.base.hidden_dim, 1)
        nn.init.zeros_(self.policy_delta.weight)
        nn.init.zeros_(self.policy_delta.bias)
        nn.init.zeros_(self.value_delta.weight)
        nn.init.zeros_(self.value_delta.bias)

    @property
    def device(self):
        return self.opp_embed.device

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward_with_details(self, single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask):
        """Return `(adapted_logits, anchor_logits, adapted_value, attn_weights, w_target)`."""
        if not legal_mask.any(dim=1).all().item():
            raise ValueError("Every sample in legal_mask must have at least one legal action")

        slot_embs = self.base.slot_emb(single_fids)
        query_ctx = torch.cat([slot_embs.mean(dim=1), dense], dim=1)

        # Substitute personal `opp_embed` wherever `opp_seat_ids == target_opp_id`.
        id_embs = self.base.opp_attn.opp_id_emb(opp_seat_ids)
        is_target_id = opp_seat_ids == self.target_opp_id
        id_embs = torch.where(
            is_target_id.unsqueeze(-1),
            self.opp_embed.view(1, 1, -1).expand_as(id_embs),
            id_embs,
        )
        opp_feat = id_embs + self.base.opp_attn.opp_state_emb(opp_seat_states)
        q = self.base.opp_attn.q_proj(query_ctx).unsqueeze(1)
        k = self.base.opp_attn.k_proj(opp_feat)
        v = self.base.opp_attn.v_proj(opp_feat)
        scores = (q * k).sum(dim=-1) / (self.base.emb_dim ** 0.5)
        scores = scores.masked_fill(~opp_valid_mask, MASK_FILL_VALUE)
        attn_weights = torch.softmax(scores, dim=-1)
        opp_vec = (attn_weights.unsqueeze(-1) * v).sum(dim=1)

        # DIN Attention Gate for target player: strictly 0 when folded/absent, 1 in 2P HU!
        is_live_target = is_target_id & opp_valid_mask
        w_target = (attn_weights * is_live_target.float()).sum(dim=-1, keepdim=True)  # [B, 1]

        all_embs = torch.cat([slot_embs, opp_vec.unsqueeze(1)], dim=1)
        fm_vec = 0.5 * (all_embs.sum(dim=1).pow(2) - all_embs.pow(2).sum(dim=1))
        flat_embs = all_embs.reshape(all_embs.size(0), -1)
        x = torch.cat([flat_embs, fm_vec, dense], dim=1)
        h = self.base.mlp(x)

        raw_base = self.base.policy_head(h)
        adapted_logits = (raw_base + w_target * self.policy_delta(h)).masked_fill(~legal_mask, MASK_FILL_VALUE)
        adapted_value = (self.base.value_head(h) + w_target * self.value_delta(h)).squeeze(1)

        # True #0 Generalized anchor logits for KL regularization
        with torch.no_grad():
            oids_anchor = torch.where(is_target_id, torch.full_like(opp_seat_ids, self.init_opp_id), opp_seat_ids)
            anchor_logits, _ = self.base(single_fids, oids_anchor, opp_seat_states, opp_valid_mask, dense, legal_mask)

        return adapted_logits, anchor_logits.detach(), adapted_value, attn_weights, w_target.squeeze(1)

    def select_action_with_attention(self, encoded_obs, deterministic=False, temperature=1.0):
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        with torch.no_grad():
            sf, oids, osts, omask, dense, lmask = batch_attention_observations([encoded_obs], device=self.device)
            ml, _, val, attn, gate = self.forward_with_details(sf, oids, osts, omask, dense, lmask)
            scaled = (ml / float(temperature)).masked_fill(~lmask, MASK_FILL_VALUE)
            probs = torch.softmax(scaled, dim=-1)[0]
            if deterministic:
                act = int(probs.argmax().item())
            else:
                act = int(torch.distributions.Categorical(probs=probs).sample().item())
            return act, probs.tolist(), float(val[0].item()), attn[0].tolist(), float(gate[0].item())

    def delta_norm(self):
        with torch.no_grad():
            sq = (
                self.policy_delta.weight.pow(2).sum()
                + self.policy_delta.bias.pow(2).sum()
                + self.value_delta.weight.pow(2).sum()
                + self.value_delta.bias.pow(2).sum()
            )
            return float(sq.sqrt().item())

    def save_adapter(self, path, metadata=None):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "adapter_type": "din_attention_gated_lora_v1",
            "target_opp_id": self.target_opp_id,
            "init_opp_id": self.init_opp_id,
            "feature_schema": current_din_schema(),
            "opp_embed": self.opp_embed.detach().cpu(),
            "policy_delta": self.policy_delta.state_dict(),
            "value_delta": self.value_delta.state_dict(),
            "metadata": dict(metadata or {}),
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    def load_adapter(self, path):
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        if payload.get("feature_schema") != current_din_schema():
            raise ValueError("DINOpponentAdapter feature_schema mismatch")
        with torch.no_grad():
            self.opp_embed.copy_(payload["opp_embed"].to(self.device))
        self.policy_delta.load_state_dict(payload["policy_delta"])
        self.value_delta.load_state_dict(payload["value_delta"])
        return dict(payload.get("metadata") or {})


def online_adapt_din_step(
    adapter,
    optimizer,
    transitions,
    epochs=4,
    clip_eps=0.2,
    kl_coef=0.15,
    value_coef=0.5,
    max_grad_norm=1.0,
):
    """KL-anchored PPO fine-tuning of ONLY the 471 attention-gated LoRA parameters."""
    if not transitions:
        return {"loss": 0.0, "kl": 0.0}
    device = adapter.device
    encs = [t[0] for t in transitions]
    acts = torch.tensor([t[1] for t in transitions], dtype=torch.long, device=device)
    old_lp = torch.tensor([t[2] for t in transitions], dtype=torch.float32, device=device)
    rets = torch.tensor([t[3] / 10.0 for t in transitions], dtype=torch.float32, device=device)
    old_v = torch.tensor([t[4] for t in transitions], dtype=torch.float32, device=device)
    adv = rets - old_v
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)

    sf, oids, osts, omask, dense, lmask = batch_attention_observations(encs, device=device)
    last = {"loss": 0.0, "kl": 0.0}
    for _ in range(epochs):
        optimizer.zero_grad()
        ml, anc_ml, vals, _, _ = adapter.forward_with_details(sf, oids, osts, omask, dense, lmask)
        logp = F.log_softmax(ml, dim=-1)
        anc_logp = F.log_softmax(anc_ml, dim=-1)
        probs = logp.exp()
        cur_lp = logp.gather(1, acts.unsqueeze(1)).squeeze(1)
        ratio = torch.exp(cur_lp - old_lp)
        p_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
        v_loss = F.mse_loss(vals, rets)
        safe_p = torch.where(lmask, probs, torch.zeros_like(probs))
        safe_lp = torch.where(lmask, logp, torch.zeros_like(logp))
        safe_anc = torch.where(lmask, anc_logp, torch.zeros_like(logp))
        kl = (safe_p * (safe_lp - safe_anc)).sum(dim=-1).mean()
        loss = p_loss + value_coef * v_loss + kl_coef * kl
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.trainable_parameters(), max_grad_norm)
        optimizer.step()
        last = {"loss": float(loss.item()), "kl": float(kl.item())}
    return last
