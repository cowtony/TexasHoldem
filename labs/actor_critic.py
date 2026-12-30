"""Stage 05 动手题：实现 Actor-Critic 强化学习损失与训练步，让 PokerNet 真正在真德扑里学会赢钱。

核心公式（你刚才推导过的 4 行 PyTorch）：
  1. dist       = Categorical(logits=masked_logits)
  2. advantage  = returns - values.detach()          # 必须 detach，避免 policy_loss 把 Critic 训歪
     (再做标准化：adv = (advantage - advantage.mean()) / (advantage.std() + 1e-6)，稳住 100BB All-in 方差)
  3. policy_loss = -(dist.log_prob(actions) * adv).mean()
     value_loss  = F.mse_loss(values, returns)
     entropy     = dist.entropy().mean()             # 越大越爱探索，防止过早锁死成单一动作
  4. total_loss  = policy_loss + value_coef * value_loss - entropy_coef * entropy

完成 3 处 TODO 后运行验收与训练：
  .venv/bin/python -B harness.py grade ex05
  .venv/bin/python -B -m poker_ai.training.actor_critic
"""

from pathlib import Path
import time
import torch
from torch import nn
import torch.nn.functional as F

from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
from poker_ai.training.opponents import make_baseline_pool
from poker_ai.training.rollout import collect_hands, evaluate_policy


RETURN_SCALE = 10.0  # 把 BB 收益缩放到 ~[-10, +10] 区间，让 Critic 的 MSE 梯度更平稳


def compute_actor_critic_loss(
    model,
    transitions,
    value_coef=0.5,
    entropy_coef=0.05,
    normalize_advantage=True,
):
    """根据一批已完成手牌的 Transition，计算 Actor-Critic 总损失和监控指标。

    参数：
      model: PokerNet
      transitions: list[Transition]，每条含 (encoded_obs, action, return_bb)
      value_coef: Critic 损失权重
      entropy_coef: 熵正则权重（减号！鼓励保留探索随机性）
      normalize_advantage: 当 batch 样本数 > 1 时，是否对 advantage 做零均值单位方差标准化

    返回：
      (total_loss: Tensor 标量, metrics: dict[str, float])
      metrics 需包含: "total_loss", "policy_loss", "value_loss", "entropy"
    """
    if not transitions:
        raise ValueError("transitions must be non-empty")

    # 已帮你把 Transition 打包成模型所在设备上的张量：
    #   fids:    LongTensor  [B, 11]
    #   dense:   FloatTensor [B, 8]
    #   mask:    BoolTensor  [B, 6]
    #   actions: LongTensor  [B]
    #   returns: FloatTensor [B]（已除以 RETURN_SCALE）
    device = model.device
    fids, dense, mask = batch_encoded_observations([t.encoded_obs for t in transitions], device=device)
    actions = torch.tensor([t.action for t in transitions], dtype=torch.long, device=device)
    returns = torch.tensor(
        [t.return_bb / RETURN_SCALE for t in transitions],
        dtype=torch.float32,
        device=device,
    )

    # TODO 1: 计算 Actor-Critic 总损失并返回 (total_loss, metrics)：
    #   1. masked_logits, values = model(fids, dense, mask)
    #   2. dist = torch.distributions.Categorical(logits=masked_logits)
    #   3. log_probs = dist.log_prob(actions)          # shape [B]
    #      entropy = dist.entropy().mean()             # 标量
    #   4. advantage = returns - values.detach()       # shape [B]（切记 detach！）
    #      如果 normalize_advantage 且 advantage.numel() > 1：
    #        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
    #   5. policy_loss = -(log_probs * advantage).mean()
    #      value_loss = F.mse_loss(values, returns)
    #      total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    #   6. 返回 total_loss 和包含 4 个 float 键的 metrics 字典
    masked_logits, values = model(fids, dense, mask)
    dist = torch.distributions.Categorical(logits=masked_logits)
    log_probs = dist.log_prob(actions)          # shape [B]
    entropy = dist.entropy().mean()             # 标量
    advantage = returns - values.detach()       # shape [B]（切记 detach！）
    if normalize_advantage and advantage.numel() > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
    policy_loss = -(log_probs * advantage).mean()
    value_loss = F.mse_loss(values, returns)
    total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    metrics = {
        "total_loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy.item()),
        "advantage": float(advantage.mean().item()),
    }
    return total_loss, metrics
    


def train_step(
    model,
    optimizer,
    transitions,
    value_coef=0.5,
    entropy_coef=0.05,
    max_grad_norm=2.0,
    normalize_advantage=True,
):
    """执行一步完整的 PyTorch RL 参数更新（含梯度裁剪防 All-in 尖峰），返回 metrics 字典。"""
    # TODO 2: 写完整单步更新：
    #   1. optimizer.zero_grad()
    #   2. loss, metrics = compute_actor_critic_loss(...)
    #   3. loss.backward()
    #   4. grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    #   5. optimizer.step()
    #   6. 把 metrics["grad_norm"] = grad_norm 写入并返回 metrics
    optimizer.zero_grad()
    loss, metrics = compute_actor_critic_loss(
        model,
        transitions,
        value_coef=value_coef,
        entropy_coef=entropy_coef,
        normalize_advantage=normalize_advantage,
    )
    loss.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    optimizer.step()
    metrics["grad_norm"] = grad_norm
    return metrics


def train_against_pool(
    model,
    opponents,
    steps=120,
    hands_per_opp=30,
    lr=2e-3,
    value_coef=0.5,
    entropy_coef=0.05,
    seed=42,
    log_every=0,
):
    """在多风格对手池中循环采样并训练 `model`，返回最后一步的 metrics。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    last_metrics = None
    for step in range(1, steps + 1):
        # TODO 3: 对 `opponents` 中的每个对手 `bot` 采样 `hands_per_opp` 手牌，
        #   把所有 transition 合并到 `batch` 里，再调用一次 `train_step` 更新参数：
        #   提示：
        #     batch = []
        #     for idx, bot in enumerate(opponents):
        #         tr, _ = collect_hands(model, bot, bot.opponent_id, num_hands=hands_per_opp, seed=seed + step * 100 + idx)
        #         batch.extend(tr)
        #     last_metrics = train_step(model, optimizer, batch, value_coef=value_coef, entropy_coef=entropy_coef)
        batch = []
        for idx, bot in enumerate(opponents):
            tr, _ = collect_hands(model, bot, bot.opponent_id, num_hands=hands_per_opp, seed=seed + step * 100 + idx)
            batch.extend(tr)
        last_metrics = train_step(model, optimizer, batch, value_coef=value_coef, entropy_coef=entropy_coef)



        if log_every and step % log_every == 0:
            scores = {
                bot.name: round(
                    evaluate_policy(model, bot, bot.opponent_id, num_hands=200, seed=1000 + step),
                    1,
                )
                for bot in opponents
            }
            print(
                f"step {step:3d} | loss={last_metrics['total_loss']:.3f} "
                f"v_loss={last_metrics['value_loss']:.3f} ent={last_metrics['entropy']:.3f} "
                f"| BB/100={scores}"
            )
    return last_metrics


if __name__ == "__main__":
    torch.manual_seed(42)
    t0 = time.time()
    model = PokerNet(emb_dim=16, hidden_dim=64)
    pool = make_baseline_pool()

    before = {b.name: round(evaluate_policy(model, b, b.opponent_id, num_hands=300, seed=77), 1) for b in pool}
    print("训练前 BB/100:", before)

    train_against_pool(model, pool, steps=150, hands_per_opp=30, lr=2e-3, log_every=30)

    after = {b.name: round(evaluate_policy(model, b, b.opponent_id, num_hands=400, seed=88), 1) for b in pool}
    print(f"\n训练完成 ({time.time() - t0:.1f}s) | 训练后 BB/100:", after)

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "a2c_lab.pt"
    model.save_checkpoint(ckpt_path, metadata={"steps": 150, "eval_bb100": after})
    print(f"已保存生产模型 Checkpoint：{ckpt_path}")
