"""Unified Generalized 2..10-Player Multi-Core CPU PPO Trainer for `DINPokerNet`.

Unifies Heads-Up (2P), 6-Max (6P), and Full Ring (9P/10P) Texas Hold'em into a single `DINPokerNet`
model (`num_players=2` is handled naturally as a 1-valid-opponent mask in DIN Attention).

Run:
  .venv/bin/python -u -B -m poker_ai.training.ppo_unified --hands 500000 --workers 8
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing as mp
from pathlib import Path
import random
import time
import torch
from torch import nn
import torch.nn.functional as F

from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_150,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    NUM_ACTIONS,
)
from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
from poker_ai.features.multi_state_encoder import encode_multi_observation
from poker_ai.models.din_poker_net import DINPokerNet
from poker_ai.training.opponents import (
    MultiArchetypeBot,
    OPP_LAG,
    OPP_MANIAC,
    OPP_NIT,
    OPP_STATION,
    OPP_TAG,
    OPP_UNKNOWN,
)
from poker_ai.training.rollout import STACK_DEPTH_TIERS_BB


RETURN_SCALE = 10.0
DEFAULT_TABLE_WEIGHTS = ((2, 0.28), (4, 0.12), (6, 0.28), (9, 0.16), (10, 0.16))
CAP_BB100 = 250.0


def _sample_num_players(rng, table_weights):
    r = rng.random()
    acc = 0.0
    for n, w in table_weights:
        acc += w
        if r <= acc:
            return n
    return table_weights[-1][0]


def _sample_stacks(rng, n, bb=2, mixed_prob=0.0):
    if mixed_prob <= 0.0 or rng.random() >= mixed_prob:
        return (100 * bb,) * n
    if rng.random() < 0.65:
        chips = rng.choice(STACK_DEPTH_TIERS_BB) * bb
        return (chips,) * n
    return tuple(rng.choice(STACK_DEPTH_TIERS_BB) * bb for _ in range(n))


def _fast_select_action(model, enc):
    """Low-overhead single-observation forward pass for CPU rollout workers."""
    with torch.no_grad():
        sf = torch.tensor([enc.single_fids], dtype=torch.long)
        oids = torch.tensor([enc.opp_seat_ids], dtype=torch.long)
        osts = torch.tensor([enc.opp_seat_states], dtype=torch.long)
        omask = torch.tensor([enc.opp_valid_mask], dtype=torch.bool)
        dense = torch.tensor([enc.dense], dtype=torch.float32)
        lmask = torch.tensor([enc.legal_mask], dtype=torch.bool)
        ml, val = model(sf, oids, osts, omask, dense, lmask)
        log_probs = F.log_softmax(ml, dim=-1)[0]
        probs = log_probs.exp()
        act = int(torch.multinomial(probs, 1).item())
        return act, float(log_probs[act].item()), float(val[0].item())


def compute_seat_gae(seat_steps, terminal_ret_bb, gamma=0.99, lam=0.95):
    """Compute per-step GAE advantages and value targets for one seat's hand trajectory.

    `seat_steps`: list of `(enc, act, old_lp, old_v)` ordered chronologically in one hand.
    Returns list of compact tuples:
      `(single_fids, opp_seat_ids, opp_seat_states, opp_valid_mask, dense, legal_mask,
        act, old_lp, old_v, adv, ret_target)`.
    """
    n = len(seat_steps)
    if n == 0:
        return []
    term_r = float(terminal_ret_bb) / RETURN_SCALE
    out = [None] * n
    gae = 0.0
    next_val = 0.0
    for t in range(n - 1, -1, -1):
        enc, act, old_lp, old_v = seat_steps[t]
        r_t = term_r if t == n - 1 else 0.0
        delta = r_t + gamma * next_val - old_v
        gae = delta + gamma * lam * gae
        ret_target = gae + old_v
        out[t] = (
            enc.single_fids,
            enc.opp_seat_ids,
            enc.opp_seat_states,
            enc.opp_valid_mask,
            enc.dense,
            enc.legal_mask,
            act,
            old_lp,
            old_v,
            gae,
            ret_target,
        )
        next_val = old_v
    return out


def _make_anchor_bots():
    return {
        "tag": MultiArchetypeBot("tag", "TAG", OPP_TAG),
        "lag": MultiArchetypeBot("lag", "LAG", OPP_LAG),
        "nit": MultiArchetypeBot("nit", "Nit", OPP_NIT),
        "station": MultiArchetypeBot("station", "Station", OPP_STATION),
        "maniac": MultiArchetypeBot("maniac", "Maniac", OPP_MANIAC),
    }


def _collect_worker_chunk(
    model,
    snap_models,
    snap_weights,
    num_hands,
    seed,
    table_weights,
    mixed_stack_prob,
    gamma=0.99,
    lam=0.95,
    mirror_prob=0.50,
    league_prob=0.35,
):
    """Collect one chunk of generalized 2..6-player hands on a single CPU worker."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    envs = {
        n: MultiPlayerHoldemEnv(num_players=n, starting_stack=200, sb=1, bb=2, seed=rng.randrange(10**9))
        for n, _ in table_weights
    }
    bots = _make_anchor_bots()
    strong_pool = [bots["tag"], bots["lag"]]
    fish_pool = [bots["nit"], bots["station"], bots["maniac"]]

    samples = []
    snap_stats = {i: [0.0, 0] for i in range(len(snap_models))}  # idx -> [sum_bb, hands]

    for h in range(num_hands):
        n = _sample_num_players(rng, table_weights)
        env = envs[n]
        stacks = _sample_stacks(rng, n, bb=2, mixed_prob=mixed_stack_prob)

        mode_roll = rng.random()
        has_snaps = len(snap_models) > 0
        if mode_roll < mirror_prob or (not has_snaps and mode_roll < mirror_prob + league_prob):
            # Mode A: Pure Mirror Self-Play (all N seats controlled by live model -> N*x data)
            obs = env.reset(button=h % n, stacks=stacks, player_ids=(OPP_UNKNOWN,) * n)
            if obs is None:
                continue
            seat_steps = [[] for _ in range(n)]
            while not env.done:
                s = obs.seat
                enc = encode_multi_observation(obs)
                act, lp, val = _fast_select_action(model, enc)
                seat_steps[s].append((enc, act, lp, val))
                obs, _, _ = env.step(act)
            for s in range(n):
                if seat_steps[s]:
                    samples.extend(compute_seat_gae(seat_steps[s], env.result.deltas[s] / 2.0, gamma=gamma, lam=lam))

        elif has_snaps and mode_roll < mirror_prob + league_prob:
            # Mode B: PFSP Historical League (hero sits in 1 seat if <=3P, or 2 opposite seats if >=4P)
            hero_seats = {h % n} if n <= 3 else {h % n, (h + n // 2) % n}
            chosen_idx = rng.choices(range(len(snap_models)), weights=snap_weights, k=1)[0]
            snap = snap_models[chosen_idx]
            obs = env.reset(button=h % n, stacks=stacks, player_ids=(OPP_UNKNOWN,) * n)
            if obs is None:
                continue
            seat_steps = {s: [] for s in hero_seats}
            while not env.done:
                s = obs.seat
                enc = encode_multi_observation(obs)
                if s in hero_seats:
                    act, lp, val = _fast_select_action(model, enc)
                    seat_steps[s].append((enc, act, lp, val))
                else:
                    act, _, _ = _fast_select_action(snap, enc)
                obs, _, _ = env.step(act)
            for s in hero_seats:
                ret_bb = env.result.deltas[s] / 2.0
                snap_stats[chosen_idx][0] += ret_bb
                snap_stats[chosen_idx][1] += 1
                if seat_steps[s]:
                    samples.extend(compute_seat_gae(seat_steps[s], ret_bb, gamma=gamma, lam=lam))

        else:
            # Mode C: Tough/Diverse Anchor Table (75% TAG/LAG solid regulars, 25% anti-forgetting fish)
            hero_seats = {h % n} if n <= 3 else {h % n, (h + n // 2) % n}
            seat_bots = {}
            pids = []
            for s in range(n):
                if s in hero_seats:
                    pids.append(OPP_UNKNOWN)
                else:
                    b = rng.choice(strong_pool) if rng.random() < 0.75 else rng.choice(fish_pool)
                    seat_bots[s] = b
                    # 50% anonymous OPP_UNKNOWN to strengthen universal prior, 50% true ID for style embeddings
                    pids.append(OPP_UNKNOWN if rng.random() < 0.50 else b.opponent_id)
            obs = env.reset(button=h % n, stacks=stacks, player_ids=tuple(pids))
            if obs is None:
                continue
            seat_steps = {s: [] for s in hero_seats}
            while not env.done:
                s = obs.seat
                if s in hero_seats:
                    enc = encode_multi_observation(obs)
                    act, lp, val = _fast_select_action(model, enc)
                    seat_steps[s].append((enc, act, lp, val))
                else:
                    act = seat_bots[s](obs, rng)
                obs, _, _ = env.step(act)
            for s in hero_seats:
                if seat_steps[s]:
                    samples.extend(compute_seat_gae(seat_steps[s], env.result.deltas[s] / 2.0, gamma=gamma, lam=lam))

    return samples, snap_stats


# Persistent worker globals for zero-overhead CPU multiprocessing
_W_MODEL = None
_W_SNAPS = []


def _worker_init(emb_dim, hidden_dim):
    global _W_MODEL, _W_SNAPS
    torch.set_num_threads(1)
    _W_MODEL = DINPokerNet(emb_dim=emb_dim, hidden_dim=hidden_dim)
    _W_MODEL.eval()
    _W_SNAPS = []


def _worker_run(task):
    global _W_MODEL, _W_SNAPS
    (
        state_dict,
        snap_dicts,
        snap_weights,
        num_hands,
        seed,
        table_weights,
        mixed_stack_prob,
        gamma,
        lam,
    ) = task
    _W_MODEL.load_state_dict(state_dict)
    while len(_W_SNAPS) < len(snap_dicts):
        sm = DINPokerNet(emb_dim=_W_MODEL.emb_dim, hidden_dim=_W_MODEL.hidden_dim)
        sm.eval()
        _W_SNAPS.append(sm)
    for i, sd in enumerate(snap_dicts):
        _W_SNAPS[i].load_state_dict(sd)
    return _collect_worker_chunk(
        _W_MODEL,
        _W_SNAPS[: len(snap_dicts)],
        snap_weights,
        num_hands=num_hands,
        seed=seed,
        table_weights=table_weights,
        mixed_stack_prob=mixed_stack_prob,
        gamma=gamma,
        lam=lam,
    )


def ppo_unified_update(
    model,
    anchor_model,
    optimizer,
    samples,
    epochs=4,
    minibatch_size=512,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.02,
    kl_coef=0.025,
    max_grad_norm=1.0,
):
    """Run clipped PPO + EMA Anchor KL regularization on compact GAE sample tuples."""
    device = model.device
    sf = torch.tensor([x[0] for x in samples], dtype=torch.long, device=device)
    oids = torch.tensor([x[1] for x in samples], dtype=torch.long, device=device)
    osts = torch.tensor([x[2] for x in samples], dtype=torch.long, device=device)
    omask = torch.tensor([x[3] for x in samples], dtype=torch.bool, device=device)
    dense = torch.tensor([x[4] for x in samples], dtype=torch.float32, device=device)
    lmask = torch.tensor([x[5] for x in samples], dtype=torch.bool, device=device)
    actions = torch.tensor([x[6] for x in samples], dtype=torch.long, device=device)
    old_lp = torch.tensor([x[7] for x in samples], dtype=torch.float32, device=device)
    adv = torch.tensor([x[9] for x in samples], dtype=torch.float32, device=device)
    ret_target = torch.tensor([x[10] for x in samples], dtype=torch.float32, device=device)

    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)

    with torch.no_grad():
        anc_ml, _ = anchor_model(sf, oids, osts, omask, dense, lmask)
        anc_logp = F.log_softmax(anc_ml, dim=-1)

    n = len(samples)
    model.train()
    last = {}
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch_size):
            mb = perm[start : start + minibatch_size]
            optimizer.zero_grad()
            ml, vals = model(sf[mb], oids[mb], osts[mb], omask[mb], dense[mb], lmask[mb])
            logp = F.log_softmax(ml, dim=-1)
            probs = logp.exp()
            cur_lp = logp.gather(1, actions[mb].unsqueeze(1)).squeeze(1)

            ratio = torch.exp(cur_lp - old_lp[mb])
            p_loss = -torch.min(
                ratio * adv[mb],
                torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[mb],
            ).mean()
            v_loss = F.mse_loss(vals, ret_target[mb])

            # Masked entropy & KL(pi_theta || pi_anchor) strictly over legal actions.
            valid = lmask[mb]
            safe_lp = torch.where(valid, logp, torch.zeros_like(logp))
            safe_anc = torch.where(valid, anc_logp[mb], torch.zeros_like(logp))
            safe_p = torch.where(valid, probs, torch.zeros_like(probs))
            ent = -(safe_p * safe_lp).sum(dim=-1).mean()
            kl = (safe_p * (safe_lp - safe_anc)).sum(dim=-1).mean()

            loss = p_loss + value_coef * v_loss - entropy_coef * ent + kl_coef * kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            last = {
                "loss": float(loss.item()),
                "v_loss": float(v_loss.item()),
                "ent": float(ent.item()),
                "kl": float(kl.item()),
                "clip": float(((ratio - 1.0).abs() > clip_eps).float().mean().item()),
            }
    model.eval()
    return last


def evaluate_unified(model, snapshots=None, hands_per_eval=240, seed=777):
    """Anti-reward-hacking evaluation across BOTH 2-player HU and 6-Max strong tables + health audit."""
    model.eval()
    bots = _make_anchor_bots()

    def _run_vs_bots(num_players, bot_list, n_hands, eval_seed, anonymous=True):
        rng = random.Random(eval_seed)
        env = MultiPlayerHoldemEnv(num_players=num_players, starting_stack=200, sb=1, bb=2, seed=rng.randrange(10**9))
        total_bb = 0.0
        for h in range(n_hands):
            hero = h % num_players
            seat_bots = {}
            pids = [OPP_UNKNOWN] * num_players
            bi = 0
            for s in range(num_players):
                if s != hero:
                    b = bot_list[bi % len(bot_list)]
                    seat_bots[s] = b
                    pids[s] = OPP_UNKNOWN if anonymous else b.opponent_id
                    bi += 1
            obs = env.reset(button=(h // num_players) % num_players, stacks=(200,) * num_players, player_ids=tuple(pids))
            while not env.done:
                s = obs.seat
                if s == hero:
                    act, _, _ = _fast_select_action(model, encode_multi_observation(obs))
                else:
                    act = seat_bots[s](obs, rng)
                obs, _, _ = env.step(act)
            total_bb += env.result.deltas[hero] / 2.0
        return round((total_bb / max(1, n_hands)) * 100.0, 1)

    def _audit_selfplay(num_players, n_hands, audit_seed):
        env = MultiPlayerHoldemEnv(num_players=num_players, starting_stack=200, sb=1, bb=2, seed=audit_seed)
        pf_counts = Counter()
        reached = Counter()
        pf_allin_hands = 0
        for h in range(n_hands):
            obs = env.reset(button=h % num_players, stacks=(200,) * num_players, player_ids=(OPP_UNKNOWN,) * num_players)
            max_st = 0
            saw_pf_allin = False
            while not env.done:
                if obs.street > max_st:
                    max_st = obs.street
                act, _, _ = _fast_select_action(model, encode_multi_observation(obs))
                if obs.street == 0:
                    pf_counts[act] += 1
                    if act == ACTION_ALL_IN:
                        saw_pf_allin = True
                obs, _, _ = env.step(act)
            for st in range(1, max_st + 1):
                reached[st] += 1
            if saw_pf_allin:
                pf_allin_hands += 1
        pf_tot = max(1, sum(pf_counts.values()))
        normal_raise = pf_counts[ACTION_BET_33] + pf_counts[ACTION_BET_75] + pf_counts[ACTION_BET_150]
        return {
            "pf_fold_pct": round(pf_counts[ACTION_FOLD] / pf_tot * 100.0, 1),
            "pf_call_pct": round(pf_counts[ACTION_CHECK_CALL] / pf_tot * 100.0, 1),
            "pf_raise_pct": round(normal_raise / pf_tot * 100.0, 1),
            "pf_allin_pct": round(pf_counts[ACTION_ALL_IN] / pf_tot * 100.0, 1),
            "pf_allin_hand_pct": round(pf_allin_hands / max(1, n_hands) * 100.0, 1),
            "flop_pct": round(reached[1] / max(1, n_hands) * 100.0, 1),
            "turn_pct": round(reached[2] / max(1, n_hands) * 100.0, 1),
            "river_pct": round(reached[3] / max(1, n_hands) * 100.0, 1),
        }

    # Strong benchmarks (zero Maniac/Station fish-farming!)
    hu_tag = _run_vs_bots(2, [bots["tag"]], hands_per_eval, seed + 1, anonymous=True)
    hu_lag = _run_vs_bots(2, [bots["lag"]], hands_per_eval, seed + 2, anonymous=True)
    six_strong = _run_vs_bots(
        6, [bots["tag"], bots["lag"], bots["tag"], bots["lag"], bots["tag"]], hands_per_eval, seed + 3, anonymous=True
    )
    ten_strong = _run_vs_bots(
        10, [bots["tag"], bots["lag"]], hands_per_eval, seed + 5, anonymous=True
    )

    league_bb = 0.0
    if snapshots:
        rng = random.Random(seed + 4)
        env = MultiPlayerHoldemEnv(num_players=6, starting_stack=200, sb=1, bb=2, seed=rng.randrange(10**9))
        ref_snap = snapshots[0]
        tot = 0.0
        n_lh = max(80, hands_per_eval // 2)
        for h in range(n_lh):
            hero_seats = {h % 6, (h + 3) % 6}
            obs = env.reset(button=h % 6, stacks=(200,) * 6, player_ids=(OPP_UNKNOWN,) * 6)
            while not env.done:
                s = obs.seat
                enc = encode_multi_observation(obs)
                act, _, _ = _fast_select_action(model if s in hero_seats else ref_snap, enc)
                obs, _, _ = env.step(act)
            for s in hero_seats:
                tot += env.result.deltas[s] / 2.0
        league_bb = round((tot / (n_lh * 2)) * 100.0, 1)

    audit_2p = _audit_selfplay(2, max(120, hands_per_eval // 2), seed + 10)
    audit_6p = _audit_selfplay(6, max(120, hands_per_eval // 2), seed + 11)
    audit_10p = _audit_selfplay(10, max(100, hands_per_eval // 3), seed + 12)

    hu_capped = 0.5 * (min(hu_tag, CAP_BB100) + min(hu_lag, CAP_BB100))
    six_capped = min(six_strong, CAP_BB100)
    ten_capped = min(ten_strong, CAP_BB100)
    collapse_penalty = 0.0
    if audit_6p["pf_allin_pct"] > 5.0:
        collapse_penalty += (audit_6p["pf_allin_pct"] - 5.0) * 18.0
    if audit_6p["flop_pct"] < 25.0:
        collapse_penalty += (25.0 - audit_6p["flop_pct"]) * 6.0
    if audit_10p["pf_allin_pct"] > 4.5:
        collapse_penalty += (audit_10p["pf_allin_pct"] - 4.5) * 18.0
    if audit_10p["flop_pct"] < 20.0:
        collapse_penalty += (20.0 - audit_10p["flop_pct"]) * 6.0
    if audit_2p["pf_allin_pct"] > 6.0:
        collapse_penalty += (audit_2p["pf_allin_pct"] - 6.0) * 15.0

    score = round(
        0.35 * hu_capped + 0.35 * six_capped + 0.30 * ten_capped + 0.15 * min(league_bb, CAP_BB100) - collapse_penalty,
        1,
    )
    return {
        "score": score,
        "hu_tag_bb100": hu_tag,
        "hu_lag_bb100": hu_lag,
        "sixmax_strong_bb100": six_strong,
        "tenmax_strong_bb100": ten_strong,
        "league_bb100": league_bb,
        "audit_2p": audit_2p,
        "audit_6p": audit_6p,
        "audit_10p": audit_10p,
    }


def _update_ema(anchor, model, tau=0.015):
    with torch.no_grad():
        for p_anc, p_mod in zip(anchor.parameters(), model.parameters()):
            p_anc.data.mul_(1.0 - tau).add_(p_mod.data, alpha=tau)


def train_unified_din(
    total_hands=200_000,
    hands_per_step=2400,
    workers=8,
    emb_dim=16,
    hidden_dim=64,
    checkpoint_path=None,
    resume_from=None,
    seed=42,
    eval_every=10,
    eval_hands=600,
    table_weights=DEFAULT_TABLE_WEIGHTS,
    verbose=True,
):
    """Train a unified 2..10-player `DINPokerNet` via multi-core CPU self-play league + GAE."""
    steps = max(1, int(round(total_hands / max(1, hands_per_step))))
    is_resumed = False
    prev_hands = 0
    prev_step = 0
    if resume_from is not None and Path(resume_from).exists():
        model, prev_meta = DINPokerNet.load_checkpoint(resume_from)
        emb_dim, hidden_dim = model.emb_dim, model.hidden_dim
        is_resumed = True
        prev_hands = int(prev_meta.get("hands_trained", 0))
        prev_step = int(prev_meta.get("step", 0))
    else:
        model = DINPokerNet(emb_dim=emb_dim, hidden_dim=hidden_dim)
        # Smart initial bias stops Step-0 66% preflop shove death spiral while staying 100% trainable.
        with torch.no_grad():
            model.policy_head.bias[ACTION_ALL_IN] = -1.8
            model.policy_head.bias[ACTION_FOLD] = -0.2

    # Offset seed by cumulative hands so repeated `--resume` calls always deal fresh cards.
    eff_seed = int(seed) + prev_hands
    torch.manual_seed(eff_seed)
    random.seed(eff_seed)

    anchor_model = copy.deepcopy(model)
    anchor_model.eval()

    base_lr = 4.5e-4 if is_resumed else 1.2e-3
    min_lr = 1.2e-4 if is_resumed else 3.0e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr)

    snapshots = []
    snap_models = []
    snap_ema_bb = []
    max_snapshots = 8

    best_score = float("-inf")
    best_metrics = None
    best_state = copy.deepcopy(model.state_dict())
    if is_resumed:
        # Benchmark the resumed checkpoint first so `--resume` NEVER overwrites a stronger model with a weaker one,
        # and seed the PFSP league with the loaded model right away.
        sd0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sm0 = DINPokerNet(emb_dim=emb_dim, hidden_dim=hidden_dim)
        sm0.load_state_dict(sd0)
        sm0.eval()
        snapshots.append(sd0)
        snap_models.append(sm0)
        snap_ema_bb.append(0.0)
        ev0 = evaluate_unified(model, snapshots=snap_models, hands_per_eval=eval_hands, seed=777)
        best_score = ev0["score"]
        best_metrics = ev0
        if verbose:
            print(
                f"[RESUME] Loaded {Path(resume_from).name} (prev={prev_hands}h) | "
                f"baseline score={best_score:+.1f} | HU={ev0['hu_tag_bb100']:+.0f}/{ev0['hu_lag_bb100']:+.0f} "
                f"6P={ev0['sixmax_strong_bb100']:+.0f} 10P={ev0['tenmax_strong_bb100']:+.0f}",
                flush=True,
            )

    t0 = time.time()
    seen_hands = 0

    use_pool = workers > 1
    ctx = mp.get_context("spawn") if use_pool else None
    pool = (
        ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(emb_dim, hidden_dim))
        if use_pool
        else None
    )

    try:
        for step in range(1, steps + 1):
            frac = step / float(steps)
            if is_resumed:
                mixed_stack_prob = 0.35
                ent_coef = 0.015 * (1.0 - frac) + 0.008 * frac
            else:
                # Two-stage curriculum: first 55% pure 100BB deep stacks, then mix 15..150BB
                mixed_stack_prob = 0.0 if frac <= 0.55 else min(0.45, (frac - 0.55) / 0.45 * 0.45)
                ent_coef = 0.030 * (1.0 - frac) + 0.012 * frac
            cur_lr = base_lr * (1.0 - frac) + min_lr * frac
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            snap_weights = [
                max(0.20, 1.0 - min(max(bb / 250.0, -1.0), 0.85))
                for bb in snap_ema_bb
            ]

            state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if use_pool:
                per_w = hands_per_step // workers
                rem = hands_per_step % workers
                tasks = [
                    (
                        state_cpu,
                        snapshots,
                        snap_weights,
                        per_w + (1 if wi < rem else 0),
                        eff_seed + step * 1000 + wi * 31,
                        table_weights,
                        mixed_stack_prob,
                        0.99,
                        0.95,
                    )
                    for wi in range(workers)
                    if (per_w + (1 if wi < rem else 0)) > 0
                ]
                results = list(pool.map(_worker_run, tasks))
                batch = []
                agg_snap = {i: [0.0, 0] for i in range(len(snapshots))}
                for chunk_samples, chunk_sstats in results:
                    batch.extend(chunk_samples)
                    for si, (sbb, scnt) in chunk_sstats.items():
                        agg_snap[si][0] += sbb
                        agg_snap[si][1] += scnt
            else:
                batch, agg_snap = _collect_worker_chunk(
                    model,
                    snap_models,
                    snap_weights,
                    num_hands=hands_per_step,
                    seed=eff_seed + step * 1000,
                    table_weights=table_weights,
                    mixed_stack_prob=mixed_stack_prob,
                )

            seen_hands += hands_per_step
            for si, (sbb, scnt) in agg_snap.items():
                if scnt > 0:
                    cur_bb100 = (sbb / scnt) * 100.0
                    snap_ema_bb[si] = 0.7 * snap_ema_bb[si] + 0.3 * cur_bb100

            m = ppo_unified_update(
                model,
                anchor_model,
                optimizer,
                batch,
                epochs=4,
                minibatch_size=512,
                entropy_coef=ent_coef,
                kl_coef=0.025,
            )
            _update_ema(anchor_model, model, tau=0.015)

            if step % eval_every == 0 or step == steps:
                ev = evaluate_unified(model, snapshots=snap_models, hands_per_eval=eval_hands, seed=777)
                sd_copy = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                sm_copy = DINPokerNet(emb_dim=emb_dim, hidden_dim=hidden_dim)
                sm_copy.load_state_dict(sd_copy)
                sm_copy.eval()
                snapshots.append(sd_copy)
                snap_models.append(sm_copy)
                snap_ema_bb.append(0.0)
                if len(snapshots) > max_snapshots:
                    snapshots.pop(1)
                    snap_models.pop(1)
                    snap_ema_bb.pop(1)

                # Avoid locking in an early high-variance spike on fresh runs; resumed runs can save whenever they beat baseline.
                can_save_best = is_resumed or (step >= int(steps * 0.30)) or (best_metrics is None) or (step == steps)
                is_best = can_save_best and (ev["score"] > best_score)
                if is_best:
                    best_score = ev["score"]
                    best_metrics = ev
                    best_state = copy.deepcopy(model.state_dict())
                    if checkpoint_path is not None:
                        model.save_checkpoint(
                            checkpoint_path,
                            metadata={
                                "trainer": "ppo_unified_v2_10max",
                                "table_sizes": [n for n, _ in table_weights],
                                "step": prev_step + step,
                                "hands_trained": prev_hands + seen_hands,
                                "composite_score": best_score,
                                "hu_tag_bb100": ev["hu_tag_bb100"],
                                "hu_lag_bb100": ev["hu_lag_bb100"],
                                "sixmax_strong_bb100": ev["sixmax_strong_bb100"],
                                "tenmax_strong_bb100": ev["tenmax_strong_bb100"],
                                "audit_2p": ev["audit_2p"],
                                "audit_6p": ev["audit_6p"],
                                "audit_10p": ev["audit_10p"],
                            },
                        )
                if verbose:
                    dt = time.time() - t0
                    hps = seen_hands / max(0.1, dt)
                    a6 = ev["audit_6p"]
                    a2 = ev["audit_2p"]
                    a10 = ev["audit_10p"]
                    star = " *BEST*" if is_best else ""
                    print(
                        f"step {step:3d}/{steps} ({prev_hands + seen_hands:7d}h, {dt:5.1f}s, {hps:5.0f}h/s) | "
                        f"ent={m['ent']:.2f} kl={m['kl']:.3f} | "
                        f"HU(T/L)={ev['hu_tag_bb100']:+5.0f}/{ev['hu_lag_bb100']:+5.0f} "
                        f"6P={ev['sixmax_strong_bb100']:+4.0f} 10P={ev['tenmax_strong_bb100']:+4.0f} | "
                        f"6P[R:{a6['pf_raise_pct']:.0f}% AI:{a6['pf_allin_pct']:.1f}% Fp:{a6['flop_pct']:.0f}%] "
                        f"10P[R:{a10['pf_raise_pct']:.0f}% AI:{a10['pf_allin_pct']:.1f}% Fp:{a10['flop_pct']:.0f}%] "
                        f"2P[R:{a2['pf_raise_pct']:.0f}% AI:{a2['pf_allin_pct']:.1f}%] "
                        f"score={ev['score']:+5.1f}{star}",
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    model.load_state_dict(best_state)
    return model, best_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=200_000, help="Total training hands across 2..6P tables")
    parser.add_argument("--hands-per-step", type=int, default=2400, help="Hands collected per PPO update step")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU rollout worker processes")
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-hands", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="Optional existing DIN checkpoint to continue training")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[2] / "checkpoints" / "din_unified.pt"),
        help="Output checkpoint path (defaults to checkpoints/din_unified.pt)",
    )
    args = parser.parse_args()
    _, best = train_unified_din(
        total_hands=args.hands,
        hands_per_step=args.hands_per_step,
        workers=args.workers,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        checkpoint_path=args.out,
        resume_from=args.resume,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_hands=args.eval_hands,
        verbose=True,
    )
    print(f"\nUnified 2..10P DIN-PPO 训练完成 | Best composite={best['score']:+.1f} | Saved -> {args.out}")


if __name__ == "__main__":
    main()
