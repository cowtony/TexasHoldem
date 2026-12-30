"""Stage 06 动手题：生产级 PPO + 历史自我快照对手池（Self-Play）+ Best Checkpoint。

相比 Stage 05 的 `actor_critic.py`，这里只有两个核心 PyTorch 升级：
  1. 同一批牌谱反复打乱学 K=4 轮 mini-batch（样本利用率提升 4 倍）
  2. 用概率比值 `ratio = exp(new_log_probs - old_log_probs)` 加 `[1-eps, 1+eps]` 裁剪，
     彻底防住单步推偏导致的策略雪崩。

外层的历史快照对手池、混合策略评测和 Best Checkpoint 落盘已经搭好。
完成 2 处 TODO（共约 18 行 PyTorch）后运行：
  .venv/bin/python -B harness.py grade ex06
  .venv/bin/python -B -m poker_ai.training.ppo_selfplay
"""

import copy
from pathlib import Path
import random
import time
import torch
from torch import nn
import torch.nn.functional as F

from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
from poker_ai.training.opponents import OPP_UNKNOWN, make_baseline_pool
from poker_ai.training.rollout import (
    SnapshotOpponent,
    collect_ppo_hands,
    collect_selfplay_hands,
    evaluate_policy,
)


RETURN_SCALE = 10.0


def ppo_minibatch_loss(
    model,
    fids,
    dense,
    mask,
    actions,
    old_log_probs,
    advantages,
    returns,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
):
    """计算单个 mini-batch 的 PPO Clipped Surrogate + Critic + Entropy 总损失。

    返回 `(total_loss, metrics)`，其中 metrics 包含：
      "total_loss", "policy_loss", "value_loss", "entropy", "clip_frac"
    """
    # TODO 1: 实现 PPO 核心损失（约 10 行 PyTorch）：
    #   1. masked_logits, values = model(fids, dense, mask)
    #   2. dist = torch.distributions.Categorical(logits=masked_logits)
    #   3. new_log_probs = dist.log_prob(actions)
    #   4. ratio = torch.exp(new_log_probs - old_log_probs)
    #   5. surr1 = ratio * advantages
    #      surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    #      policy_loss = -torch.min(surr1, surr2).mean()
    #   6. value_loss = F.mse_loss(values, returns)
    #      entropy = dist.entropy().mean()
    #      total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    #   7. clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    #   8. 返回 (total_loss, metrics)
    masked_logits, values = model(fids, dense, mask)
    dist = torch.distributions.Categorical(logits=masked_logits)
    new_log_probs = dist.log_prob(actions)
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(values, returns)
    entropy = dist.entropy().mean()
    total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    metrics = {
        "total_loss": float(total_loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "entropy": float(entropy.item()),
        "clip_frac": clip_frac,
    }
    return total_loss, metrics


def ppo_update(
    model,
    optimizer,
    transitions,
    epochs=4,
    minibatch_size=256,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    max_grad_norm=1.0,
):
    """对同一批 `PPOTransition` 做 K 轮打乱 mini-batch 更新，返回最后一轮指标。"""
    if not transitions:
        raise ValueError("transitions must be non-empty")

    device = model.device
    fids, dense, mask = batch_encoded_observations([t.encoded_obs for t in transitions], device=device)
    actions = torch.tensor([t.action for t in transitions], dtype=torch.long, device=device)
    old_log_probs = torch.tensor([t.old_log_prob for t in transitions], dtype=torch.float32, device=device)
    old_values = torch.tensor([t.old_value for t in transitions], dtype=torch.float32, device=device)
    returns = torch.tensor(
        [t.return_bb / RETURN_SCALE for t in transitions],
        dtype=torch.float32,
        device=device,
    )
    advantages = returns - old_values
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)

    n = len(transitions)
    last_metrics = None

    # TODO 2: 外层循环 `epochs` 轮；每轮用 `perm = torch.randperm(n, device=device)` 打乱，
    #   按 `minibatch_size` 切片 `mb = perm[start:start + minibatch_size]`，
    #   依次执行：
    #     optimizer.zero_grad()
    #     loss, last_metrics = ppo_minibatch_loss(
    #         model, fids[mb], dense[mb], mask[mb], actions[mb],
    #         old_log_probs[mb], advantages[mb], returns[mb],
    #         clip_eps=clip_eps, value_coef=value_coef, entropy_coef=entropy_coef,
    #     )
    #     loss.backward()
    #     nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    #     optimizer.step()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch_size):
            mb = perm[start:start + minibatch_size]
            optimizer.zero_grad()
            loss, last_metrics = ppo_minibatch_loss(
                model, fids[mb], dense[mb], mask[mb], actions[mb],
                old_log_probs[mb], advantages[mb], returns[mb],
                clip_eps=clip_eps, value_coef=value_coef, entropy_coef=entropy_coef,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

    return last_metrics


def evaluate_against_pool(model, baselines, num_hands=300, seed=500, force_opp_id=None):
    """在混合策略（deterministic=False）下评测模型对基准对手池的 BB/100。"""
    scores = {}
    for bot in baselines:
        oid = bot.opponent_id if force_opp_id is None else int(force_opp_id)
        scores[bot.name] = round(
            evaluate_policy(
                model,
                bot,
                oid,
                num_hands=num_hands,
                seed=seed,
                deterministic=False,
            ),
            1,
        )
    avg = round(sum(scores.values()) / max(1, len(scores)), 1)
    return avg, scores


FISH_BOTS = {"random", "calling_station"}
TOUGH_BOTS = ("tight_nit", "tag", "lag_stealer")


def anti_hack_score(scores, cap_bb=120.0):
    """Prevent fish-farming reward hacking by capping per-bot BB/100 and weighting tough bots."""
    if not scores:
        return 0.0
    capped = [min(float(v), cap_bb) for v in scores.values()]
    capped_avg = sum(capped) / len(capped)
    tough_vals = [float(scores[k]) for k in TOUGH_BOTS if k in scores]
    if not tough_vals:
        return round(capped_avg, 1)
    tough_avg = sum(min(v, cap_bb) for v in tough_vals) / len(tough_vals)
    worst_tough = min(tough_vals)
    return round(0.4 * capped_avg + 0.4 * tough_avg + 0.2 * worst_tough, 1)


def train_ppo_selfplay(
    model,
    baselines=None,
    steps=160,
    hands_per_opp=60,
    lr=1.5e-3,
    epochs=4,
    minibatch_size=256,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    eval_every=40,
    max_snapshots=8,
    randomize_stacks=False,
    mirror_hands=0,
    league_hands=0,
    anonymous_prob=0.0,
    checkpoint_path=None,
    seed=42,
    verbose=True,
):
    """PPO + Mirror Self-Play + PFSP 历史联盟池主训练循环，自动保存最佳权重。"""
    baselines = list(baselines) if baselines is not None else make_baseline_pool()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    snapshots = []
    # Track recent BB/100 against each opponent to implement AlphaStar-style PFSP weighting.
    opp_ema_bb = {bot.name: 0.0 for bot in baselines}
    best_avg = float("-inf")
    best_state = copy.deepcopy(model.state_dict())
    best_scores = {}
    t0 = time.time()

    for step in range(1, steps + 1):
        batch = []
        # 1. AlphaZero-style 2-sided mirror self-play (both BTN & BB learn from each other).
        if mirror_hands > 0:
            batch.extend(
                collect_selfplay_hands(
                    model,
                    num_hands=mirror_hands,
                    opponent_id=OPP_UNKNOWN,
                    seed=seed + step * 1000 + 900,
                    randomize_stacks=randomize_stacks,
                )
            )

        # 2. Scripted diverse baselines (with optional anonymous opp_id=0 mixing to train strong universal prior).
        for idx, bot in enumerate(baselines):
            n_hands = hands_per_opp
            if league_hands > 0 and bot.name in FISH_BOTS:
                # Keep weak fish only as lightweight anti-forgetting anchors so PPO never reward-hacks them.
                n_hands = max(12, hands_per_opp // 3)
            if opp_ema_bb.get(bot.name, 0.0) < 0.0 and league_hands > 0:
                n_hands = int(round(hands_per_opp * 1.5))
            oid = OPP_UNKNOWN if (anonymous_prob > 0 and rng.random() < anonymous_prob) else bot.opponent_id
            tr, bb100 = collect_ppo_hands(
                model,
                bot,
                oid,
                num_hands=n_hands,
                seed=seed + step * 1000 + idx,
                randomize_stacks=randomize_stacks,
            )
            opp_ema_bb[bot.name] = 0.7 * opp_ema_bb.get(bot.name, 0.0) + 0.3 * bb100
            batch.extend(tr)

        # 3. Historical League Snapshots (AlphaStar Hall-of-Fame prevents strategy cycling).
        if snapshots:
            if league_hands > 0:
                chosen = [snapshots[-1]]
                if len(snapshots) >= 2:
                    weights = [
                        max(0.2, 1.0 - min(max(opp_ema_bb.get(s.name, 0.0) / 300.0, -1.0), 0.8))
                        for s in snapshots[:-1]
                    ]
                    chosen.append(rng.choices(snapshots[:-1], weights=weights, k=1)[0])
                per_snap = max(20, league_hands // len(chosen))
                for s_idx, snap in enumerate(chosen):
                    oid = OPP_UNKNOWN if (anonymous_prob > 0 and rng.random() < anonymous_prob) else snap.opponent_id
                    tr, bb100 = collect_ppo_hands(
                        model,
                        snap,
                        oid,
                        num_hands=per_snap,
                        seed=seed + step * 1000 + 500 + s_idx,
                        randomize_stacks=randomize_stacks,
                    )
                    opp_ema_bb[snap.name] = 0.7 * opp_ema_bb.get(snap.name, 0.0) + 0.3 * bb100
                    batch.extend(tr)
            else:
                snap = snapshots[-1]
                tr, _ = collect_ppo_hands(
                    model,
                    snap,
                    snap.opponent_id,
                    num_hands=hands_per_opp,
                    seed=seed + step * 1000 + 500,
                    randomize_stacks=randomize_stacks,
                )
                batch.extend(tr)

        metrics = ppo_update(
            model,
            optimizer,
            batch,
            epochs=epochs,
            minibatch_size=minibatch_size,
            clip_eps=clip_eps,
            value_coef=value_coef,
            entropy_coef=entropy_coef,
        )

        if step % eval_every == 0 or step == steps:
            snap_model = copy.deepcopy(model)
            snap_model.eval()
            snap_id = 20 + ((step // max(1, eval_every)) % 20)
            snapshots.append(SnapshotOpponent(snap_model, f"self_step{step}", opponent_id=snap_id))
            if len(snapshots) > max_snapshots:
                snapshots.pop(0)

            avg, scores = evaluate_against_pool(model, baselines, num_hands=300, seed=500)
            eval_metric = avg
            univ_avg = None
            univ_scores = None
            if anonymous_prob > 0:
                univ_avg, univ_scores = evaluate_against_pool(
                    model, baselines, num_hands=300, seed=600, force_opp_id=OPP_UNKNOWN
                )
                # Anti-fish-farming selection: cap runaway fish scores and prioritize beating tough bots!
                eval_metric = round(
                    0.35 * anti_hack_score(scores) + 0.65 * anti_hack_score(univ_scores),
                    1,
                )
            is_best = eval_metric > best_avg
            if is_best:
                best_avg = eval_metric
                best_scores = univ_scores if univ_scores is not None else scores
                best_state = copy.deepcopy(model.state_dict())
                if checkpoint_path is not None:
                    model.save_checkpoint(
                        checkpoint_path,
                        metadata={
                            "step": step,
                            "avg_bb100": avg,
                            "universal_bb100": univ_avg,
                            "anti_hack_score": eval_metric,
                            "eval_bb100": best_scores,
                        },
                    )
            if verbose:
                star = " *BEST*" if is_best else ""
                u_str = f" univ={univ_avg:6.1f} score={eval_metric:6.1f}" if univ_avg is not None else ""
                print(
                    f"step {step:3d} ({time.time() - t0:4.1f}s) | "
                    f"clip={metrics['clip_frac']:.2f} ent={metrics['entropy']:.2f} | "
                    f"avg={avg:6.1f}{u_str}{star} | {univ_scores if univ_scores is not None else scores}"
                )

    # Restore the best-validated weights onto `model` before returning.
    model.load_state_dict(best_state)
    return {"best_avg_bb100": best_avg, "best_scores": best_scores}


if __name__ == "__main__":
    torch.manual_seed(42)
    model = PokerNet(emb_dim=16, hidden_dim=64)
    ckpt = Path(__file__).resolve().parents[2] / "checkpoints" / "ppo_best.pt"
    summary = train_ppo_selfplay(
        model,
        steps=360,
        hands_per_opp=30,
        mirror_hands=180,
        league_hands=160,
        anonymous_prob=0.65,
        lr=1.2e-3,
        entropy_coef=0.015,
        eval_every=40,
        randomize_stacks=True,
        checkpoint_path=ckpt,
        seed=42,
        verbose=True,
    )
    print(f"\n最佳综合 BB/100: {summary['best_avg_bb100']} | 分对手: {summary['best_scores']}")
    print(f"已保存最佳生产 Checkpoint：{ckpt}")
