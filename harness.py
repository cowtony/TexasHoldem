"""Verification and benchmark harness for poker_lab."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
import unittest

import torch
from labs import river


ROOT = Path(__file__).resolve().parent
PROGRESS_PATH = ROOT / "progress.json"
REQUIRED_PROGRESS_KEYS = {
    "schema_version",
    "updated_at",
    "preferences",
    "current",
    "roadmap",
    "mastered",
    "needs_review",
}
VALID_STAGE_STATUSES = {"completed", "in_progress", "pending"}


def validate_progress(path=PROGRESS_PATH):
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = REQUIRED_PROGRESS_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"progress.json missing keys: {sorted(missing)}")
    if not isinstance(data["roadmap"], list) or not data["roadmap"]:
        raise ValueError("roadmap must be a non-empty list")
    stages = set()
    for item in data["roadmap"]:
        if item.get("status") not in VALID_STAGE_STATUSES:
            raise ValueError(f"invalid stage status: {item}")
        stages.add(item["stage"])
    if data["current"].get("stage") not in stages:
        raise ValueError(f"current.stage not found in roadmap: {data['current']}")
    return data


def _binary_logloss(prob, label):
    p = min(max(prob, 1e-6), 1.0 - 1e-6)
    return -(label * math.log(p) + (1.0 - label) * math.log(1.0 - p))


def bench_stage01_river_adaptation(hands_per_opponent=80, seed=42):
    """Benchmark Stage 01 sparse opponent model on fixed opponent archetypes."""
    rng = random.Random(seed)
    bot = river.Agent()
    archetypes = [
        (0, "tight_folder", 0.85),
        (1, "calling_station", 0.15),
        (2, "balanced", 0.50),
    ]
    pre_losses = []
    post_losses = []
    ev_gains = []

    for opp_id, _, true_fold in archetypes:
        for step in range(hands_per_opponent):
            folded = rng.random() < true_fold
            pred = bot.probability(opp_id, river.FOLD)
            loss = _binary_logloss(pred, 1.0 if folded else 0.0)
            if step < 10:
                pre_losses.append(loss)
            elif step >= hands_per_opponent - 20:
                post_losses.append(loss)
            bot.observe(opp_id, river.FOLD, folded)

        learned_bet = bot.bet_rate(opp_id, strong=False)
        true_bluff_ev = river.bluff_ev(true_fold)
        # Compare learned bluffing rate against a naive fixed 50% bluffing rate.
        ev_gains.append((learned_bet - 0.5) * true_bluff_ev)

    folder_bet = bot.bet_rate(0, strong=False)
    station_bet = bot.bet_rate(1, strong=False)
    avg_pre = sum(pre_losses) / len(pre_losses)
    avg_post = sum(post_losses) / len(post_losses)
    avg_ev_gain = sum(ev_gains) / len(ev_gains)

    passed = (
        folder_bet > 0.80
        and station_bet < 0.20
        and avg_post < avg_pre
        and avg_ev_gain > 15.0
    )
    return {
        "name": "stage01_river_adaptation",
        "passed": passed,
        "folder_bluff_rate": round(folder_bet, 4),
        "station_bluff_rate": round(station_bet, 4),
        "early_logloss": round(avg_pre, 4),
        "late_logloss": round(avg_post, 4),
        "avg_ev_gain_vs_fixed50": round(avg_ev_gain, 2),
    }


def bench_stage02_fm_vs_lr():
    """Regression benchmark for completed Stage 02 FM vs AdditiveLR exercise."""
    from labs import ex02_fm

    torch.manual_seed(42)
    players, bets, labels = ex02_fm.make_dataset(n_per_cell=1000, seed=42)
    lr_m = ex02_fm.AdditiveLR()
    lr_loss = ex02_fm.train_model(lr_m, players, bets, labels, lr=1.0, steps=400)
    fm_m = ex02_fm.FMModel(k=2)
    fm_loss = ex02_fm.train_model(fm_m, players, bets, labels, lr=1.0, steps=400)
    with torch.no_grad():
        fm_probs = [fm_m(torch.tensor([p]), torch.tensor([b])).sigmoid().item() for p in (0, 1) for b in (0, 1)]
    targets = [0.30, 0.80, 0.70, 0.20]
    max_err = max(abs(a - b) for a, b in zip(fm_probs, targets))
    passed = lr_loss > 0.65 and fm_loss < 0.58 and max_err < 0.05
    return {
        "name": "stage02_fm_vs_lr",
        "passed": passed,
        "lr_loss": round(lr_loss, 4),
        "fm_loss": round(fm_loss, 4),
        "fm_max_err": round(max_err, 4),
    }


BENCHMARKS = [
    bench_stage01_river_adaptation,
    bench_stage02_fm_vs_lr,
]


def grade_ex02():
    """Grade the user's implementation of ex02_fm.py."""
    from labs import ex02_fm

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        # 1. Verify AdditiveLR returns raw logits with shape [B], not sigmoid probabilities.
        lr_m = ex02_fm.AdditiveLR()
        with torch.no_grad():
            lr_m.global_bias.fill_(0.5)
            lr_m.player_bias.weight.copy_(torch.tensor([[1.0], [-2.0]]))
            lr_m.bet_bias.weight.copy_(torch.tensor([[0.25], [2.0]]))
        out = lr_m(torch.tensor([0, 1]), torch.tensor([1, 0]))
        expected = torch.tensor([3.5, -1.25])
        shape_ok = tuple(out.shape) == (2,)
        val_ok = shape_ok and torch.allclose(out, expected, atol=1e-5)
        hint = "" if val_ok else " (检查 shape 是否为 [B]，以及是否误加了 sigmoid)"
        record("ex02.lr_forward", val_ok, f"got={out.tolist() if shape_ok else out.shape}, expected=[3.5, -1.25]{hint}")

        # 2. Verify FMModel forward computes linear + per-sample dot product.
        fm_m = ex02_fm.FMModel(k=2)
        with torch.no_grad():
            fm_m.global_bias.fill_(0.5)
            fm_m.player_bias.weight.copy_(torch.tensor([[1.0], [-1.0]]))
            fm_m.bet_bias.weight.copy_(torch.tensor([[0.0], [0.5]]))
            fm_m.player_vec.weight.copy_(torch.tensor([[2.0, -1.0], [-2.0, 1.0]]))
            fm_m.bet_vec.weight.copy_(torch.tensor([[1.0, 3.0], [1.0, 0.0]]))
        out_fm = fm_m(torch.tensor([0, 1]), torch.tensor([0, 1]))
        # sample 0: 0.5 + 1.0 + 0.0 + (2*1 + (-1)*3) = 0.5
        # sample 1: 0.5 - 1.0 + 0.5 + ((-2)*1 + 1*0) = -2.0
        expected_fm = torch.tensor([0.5, -2.0])
        fm_shape_ok = tuple(out_fm.shape) == (2,)
        fm_val_ok = fm_shape_ok and torch.allclose(out_fm, expected_fm, atol=1e-5)
        fm_hint = "" if fm_val_ok else " (检查点积是否沿 dim=1 求和，且未加 sigmoid)"
        record("ex02.fm_forward", fm_val_ok, f"got={out_fm.tolist() if fm_shape_ok else out_fm.shape}, expected=[0.5, -2.0]{fm_hint}")

        # 3. Train both models on the opposite-response Bob/Alice dataset.
        torch.manual_seed(42)
        players, bets, labels = ex02_fm.make_dataset(n_per_cell=1000, seed=42)
        lr_trained = ex02_fm.AdditiveLR()
        lr_loss = ex02_fm.train_model(lr_trained, players, bets, labels, lr=1.0, steps=400)
        fm_trained = ex02_fm.FMModel(k=2)
        fm_loss = ex02_fm.train_model(fm_trained, players, bets, labels, lr=1.0, steps=400)

        with torch.no_grad():
            lr_probs = [lr_trained(torch.tensor([p]), torch.tensor([b])).sigmoid().item() for p in (0, 1) for b in (0, 1)]
            fm_probs = [fm_trained(torch.tensor([p]), torch.tensor([b])).sigmoid().item() for p in (0, 1) for b in (0, 1)]

        lr_same_dir = (lr_probs[1] - lr_probs[0]) * (lr_probs[3] - lr_probs[2]) >= -1e-6
        lr_ok = isinstance(lr_loss, float) and lr_loss > 0.65 and lr_same_dir
        record("ex02.lr_limitation", lr_ok, f"loss={lr_loss:.4f}, probs={[round(x, 3) for x in lr_probs]}")

        targets = [0.30, 0.80, 0.70, 0.20]
        max_err = max(abs(a - b) for a, b in zip(fm_probs, targets))
        fm_ok = isinstance(fm_loss, float) and fm_loss < 0.58 and max_err < 0.05
        record("ex02.fm_fit", fm_ok, f"loss={fm_loss:.4f}, probs={[round(x, 3) for x in fm_probs]}, max_err={max_err:.3f}")
    except NotImplementedError as exc:
        record("ex02.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex02.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex03():
    """Grade the user's implementation of poker_ai/engine/cards.py."""
    from itertools import combinations
    from poker_ai.engine import cards as c

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        # 1. All 9 hand categories strictly ordered + Royal Flush > Steel Wheel.
        ordered_samples = [
            (c.HIGH_CARD, "As Kd 9c 6h 2s"),
            (c.ONE_PAIR, "Ah Ad Kc 8s 3d"),
            (c.TWO_PAIR, "Kh Kd 9c 9s 2d"),
            (c.THREE_OF_A_KIND, "Qh Qd Qc 7s 2h"),
            (c.STRAIGHT, "As 2d 3c 4h 5s"),
            (c.FLUSH, "As Js 8s 5s 2s"),
            (c.FULL_HOUSE, "Jh Jd Jc 4s 4h"),
            (c.FOUR_OF_A_KIND, "9h 9d 9c 9s Ah"),
            (c.STRAIGHT_FLUSH, "5s 4s 3s 2s As"),
            (c.STRAIGHT_FLUSH, "As Ks Qs Js Ts"),
        ]
        scores = [c.evaluate_5(c.parse_cards(hand)) for _, hand in ordered_samples]
        cats_ok = all(scores[i][0] == ordered_samples[i][0] for i in range(len(ordered_samples)))
        strict_ok = all(scores[i] < scores[i + 1] for i in range(len(scores) - 1))
        record(
            "ex03.categories_order",
            cats_ok and strict_ok,
            f"cats_ok={cats_ok}, strict_order={strict_ok}",
        )

        # 2. Wheel straight, kicker tie-breaks, and suit-independent split pots.
        wheel = c.evaluate_5(c.parse_cards("As 2d 3c 4h 5s"))
        six_high = c.evaluate_5(c.parse_cards("2h 3d 4c 5h 6s"))
        pair_hi = c.evaluate_5(c.parse_cards("As Ad Kh 9c 2d"))
        pair_lo = c.evaluate_5(c.parse_cards("Ac Ah Kd 8s 7c"))
        fh_a = c.evaluate_5(c.parse_cards("Th Td Tc 2s 2h"))
        fh_b = c.evaluate_5(c.parse_cards("9h 9d 9c As Ah"))
        tie_1 = c.evaluate_5(c.parse_cards("As Kd Qc 9h 4s"))
        tie_2 = c.evaluate_5(c.parse_cards("Ah Kc Qd 9s 4c"))
        detail_ok = (
            wheel == (c.STRAIGHT, 3)
            and wheel < six_high
            and pair_hi > pair_lo
            and fh_a > fh_b
            and tie_1 == tie_2
        )
        record(
            "ex03.wheel_kickers_ties",
            detail_ok,
            f"wheel={wheel}, six_high={six_high}, pair_kicker={pair_hi > pair_lo}, fh_trips_priority={fh_a > fh_b}, split_tie={tie_1 == tie_2}",
        )

        # 3. 7-card best-of-21 selection edge cases.
        board_plays_1 = c.evaluate_hand(c.parse_cards("As Ks Qs Js Ts 2c 3d"))
        board_plays_2 = c.evaluate_hand(c.parse_cards("As Ks Qs Js Ts 4h 5c"))
        six_card_flush = c.evaluate_hand(c.parse_cards("As Qs 9s 6s 3s 2s Kh"))
        hidden_wheel = c.evaluate_hand(c.parse_cards("As 2c 3d 4h 5s Kc Kd"))
        double_trips = c.evaluate_hand(c.parse_cards("Ah Ad Ac Kh Kd Kc 2s"))
        seven_ok = (
            board_plays_1 == (c.STRAIGHT_FLUSH, 12)
            and board_plays_1 == board_plays_2
            and six_card_flush == (c.FLUSH, 12, 10, 7, 4, 1)
            and hidden_wheel == (c.STRAIGHT, 3)
            and double_trips == (c.FULL_HOUSE, 12, 11)
        )
        record(
            "ex03.seven_card_eval",
            seven_ok,
            f"board_tie={board_plays_1 == board_plays_2}, flush6={six_card_flush}, wheel7={hidden_wheel}, double_trips={double_trips}",
        )

        # 4. Exhaustive verification over all C(52, 2) = 1,326 2-card hands.
        seen = set()
        order_ok = True
        for a, b in combinations(range(52), 2):
            k1 = c.canonical_preflop_key((a, b))
            k2 = c.canonical_preflop_key((b, a))
            if k1 != k2:
                order_ok = False
                break
            seen.add(k1)
        spots_ok = (
            c.canonical_preflop_key(c.parse_cards("As Ks")) == "AKs"
            and c.canonical_preflop_key(c.parse_cards("Ks As")) == "AKs"
            and c.canonical_preflop_key(c.parse_cards("Ah Kd")) == "AKo"
            and c.canonical_preflop_key(c.parse_cards("Td Ts")) == "TT"
        )
        vocab_ok = seen == set(c.PREFLOP_KEY_TO_ID.keys()) and len(seen) == 169
        record(
            "ex03.canonical_169",
            order_ok and spots_ok and vocab_ok,
            f"unique_keys={len(seen)}, order_invariant={order_ok}, spots_ok={spots_ok}, matches_vocab={vocab_ok}",
        )
    except NotImplementedError as exc:
        record("ex03.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex03.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex04():
    """Grade the user's implementation of poker_ai/models/poker_net.py."""
    from poker_ai.engine.holdem import HeadsUpHoldemEnv, NUM_ACTIONS
    from poker_ai.features.state_encoder import encode_observation
    from poker_ai.models import poker_net as pn

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        torch.manual_seed(42)
        env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=42)
        rng = random.Random(42)

        # Collect 16 real decision observations from the simulator.
        encoded_samples = []
        obs = env.reset(button=0, player_ids=(0, 3))
        while len(encoded_samples) < 16:
            if env.done:
                obs = env.reset(button=len(encoded_samples) % 2, player_ids=(0, 3))
                continue
            encoded_samples.append(encode_observation(obs))
            legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
            obs, _, _ = env.step(rng.choice(legal))

        model = pn.PokerNet(emb_dim=16, hidden_dim=64)
        fids, dense, mask = pn.batch_encoded_observations(encoded_samples)
        masked_logits, values = model(fids, dense, mask)

        # 1. Check shapes and finiteness.
        shapes_ok = (
            tuple(masked_logits.shape) == (16, NUM_ACTIONS)
            and tuple(values.shape) == (16,)
            and torch.isfinite(masked_logits).all().item()
            and torch.isfinite(values).all().item()
        )
        record(
            "ex04.shapes_and_finite",
            shapes_ok,
            f"logits={tuple(masked_logits.shape)}, value={tuple(values.shape)}",
        )

        # 2. Illegal actions must get ~0 probability after softmax, legal probs sum to 1.
        probs = torch.softmax(masked_logits, dim=-1)
        illegal_probs = probs[~mask]
        max_illegal = float(illegal_probs.max().item()) if illegal_probs.numel() > 0 else 0.0
        row_sums_ok = torch.allclose(probs.sum(dim=-1), torch.ones(16), atol=1e-5)
        mask_ok = max_illegal < 1e-7 and row_sums_ok
        record(
            "ex04.legal_action_mask",
            mask_ok,
            f"max_illegal_prob={max_illegal:.2e}, row_sums_one={row_sums_ok}",
        )

        # 3. Verify gradients flow to every parameter (sparse_emb, mlp, policy_head, value_head).
        model.zero_grad()
        legal_logits_sum = masked_logits[mask].sum()
        (legal_logits_sum + values.sum()).backward()
        missing_grads = [
            name
            for name, p in model.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all().item() or p.grad.abs().sum().item() == 0
        ]
        grad_ok = len(missing_grads) == 0
        record(
            "ex04.gradient_flow",
            grad_ok,
            "all parameters received finite non-zero gradients" if grad_ok else f"missing/zero grads: {missing_grads}",
        )

        # 4. End-to-end 30-hand simulator rollout using model.select_action.
        rollout_env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=99)
        hands_done = 0
        for h in range(30):
            o = rollout_env.reset(button=h % 2, player_ids=(0, 1))
            while not rollout_env.done:
                enc = encode_observation(o)
                action, p_list, val = model.select_action(enc, deterministic=(h % 2 == 0))
                if not (isinstance(action, int) and o.legal_mask[action]):
                    raise AssertionError(f"select_action returned illegal action {action} for mask {o.legal_mask}")
                if len(p_list) != NUM_ACTIONS or abs(sum(p_list) - 1.0) > 1e-4 or not isinstance(val, float):
                    raise AssertionError(f"invalid select_action return: probs={p_list}, val={val}")
                o, _, _ = rollout_env.step(action)
            hands_done += 1
        record("ex04.simulator_rollout", hands_done == 30, f"completed {hands_done}/30 full NLHE hands legally")

        # 5. Deep-learning sanity check: overfit the 16 real states cleanly.
        target_actions = torch.tensor(
            [next(a for a in range(NUM_ACTIONS) if e.legal_mask[a]) for e in encoded_samples],
            dtype=torch.long,
        )
        target_values = torch.linspace(-2.0, 2.0, steps=16)
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        for _ in range(80):
            opt.zero_grad()
            ml, v = model(fids, dense, mask)
            loss = (
                torch.nn.functional.cross_entropy(ml, target_actions)
                + torch.nn.functional.mse_loss(v, target_values)
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            ml, v = model(fids, dense, mask)
            acc = float((ml.argmax(dim=-1) == target_actions).float().mean().item())
            final_loss = float(
                (
                    torch.nn.functional.cross_entropy(ml, target_actions)
                    + torch.nn.functional.mse_loss(v, target_values)
                ).item()
            )
        overfit_ok = acc >= 0.90 and final_loss < 0.15
        record("ex04.overfit_sanity", overfit_ok, f"acc={acc:.1%}, loss={final_loss:.4f}")
    except NotImplementedError as exc:
        record("ex04.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex04.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex05():
    """Grade the user's implementation of labs/actor_critic.py."""
    from poker_ai.engine.holdem import HeadsUpHoldemEnv, NUM_ACTIONS
    from poker_ai.features.state_encoder import encode_observation
    from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
    from labs import actor_critic as ac
    from poker_ai.training.opponents import CallingStationBot, RandomBot, TightNitBot
    from poker_ai.training.rollout import Transition, evaluate_policy

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        torch.manual_seed(42)
        env = HeadsUpHoldemEnv(seed=7)
        obs = env.reset(button=0, player_ids=(0, 10))
        enc = encode_observation(obs)
        legal_act = next(a for a in range(NUM_ACTIONS) if enc.legal_mask[a])

        # 1. Verify values.detach() inside advantage: with value_coef=0 & entropy_coef=0,
        #    value_head MUST receive zero gradient!
        m_det = PokerNet(emb_dim=8, hidden_dim=32)
        tr_pair = [
            Transition(enc, legal_act, +10.0),
            Transition(enc, legal_act, -10.0),
        ]
        m_det.zero_grad()
        loss_det, metrics_det = ac.compute_actor_critic_loss(
            m_det, tr_pair, value_coef=0.0, entropy_coef=0.0, normalize_advantage=False
        )
        loss_det.backward()
        v_grad = m_det.value_head.weight.grad
        detach_ok = v_grad is None or float(v_grad.abs().sum().item()) == 0.0
        keys_ok = {"total_loss", "policy_loss", "value_loss", "entropy"} <= set(metrics_det.keys())
        hint = "" if detach_ok else " (value_head 在 value_coef=0 时收到了梯度，检查是否漏了 values.detach()!)"
        record(
            "ex05.advantage_detach_and_metrics",
            detach_ok and keys_ok,
            f"detach_ok={detach_ok}, keys_ok={keys_ok}{hint}",
        )

        # 2. Verify Policy Gradient sign: positive return raises p(a), negative lowers p(a).
        def _prob_of(m):
            with torch.no_grad():
                f, d, mk = batch_encoded_observations([enc], device=m.device)
                ml, _ = m(f, d, mk)
                return float(torch.softmax(ml, dim=-1)[0, legal_act].item())

        m_pos = PokerNet(emb_dim=8, hidden_dim=32)
        opt_pos = torch.optim.SGD(m_pos.parameters(), lr=0.1)
        p0 = _prob_of(m_pos)
        step_m = ac.train_step(
            m_pos,
            opt_pos,
            [Transition(enc, legal_act, +20.0)],
            value_coef=0.0,
            entropy_coef=0.0,
            normalize_advantage=False,
        )
        p1 = _prob_of(m_pos)

        m_neg = PokerNet(emb_dim=8, hidden_dim=32)
        opt_neg = torch.optim.SGD(m_neg.parameters(), lr=0.1)
        q0 = _prob_of(m_neg)
        ac.train_step(
            m_neg,
            opt_neg,
            [Transition(enc, legal_act, -20.0)],
            value_coef=0.0,
            entropy_coef=0.0,
            normalize_advantage=False,
        )
        q1 = _prob_of(m_neg)

        sign_ok = (p1 > p0) and (q1 < q0) and ("grad_norm" in step_m)
        record(
            "ex05.policy_gradient_sign",
            sign_ok,
            f"win: {p0:.4f}->{p1:.4f}, lose: {q0:.4f}->{q1:.4f}, has_grad_norm={'grad_norm' in step_m}",
        )

        # 3. End-to-end RL training against 3 baseline bots (~4s on CPU).
        torch.manual_seed(42)
        model = PokerNet(emb_dim=16, hidden_dim=64)
        pool = [RandomBot(), CallingStationBot(), TightNitBot()]
        before = [evaluate_policy(model, b, b.opponent_id, num_hands=200, seed=100) for b in pool]
        ac.train_against_pool(model, pool, steps=60, hands_per_opp=35, lr=2e-3, entropy_coef=0.04, seed=42)
        after = [evaluate_policy(model, b, b.opponent_id, num_hands=300, seed=200) for b in pool]
        avg_before = sum(before) / len(before)
        avg_after = sum(after) / len(after)
        beat_ok = avg_after > 200.0 and after[0] > 150.0 and after[1] > 150.0 and avg_after > avg_before + 400.0
        record(
            "ex05.beat_baselines",
            beat_ok,
            f"avg BB/100: {avg_before:.1f} -> {avg_after:.1f}, per_bot={[round(x, 1) for x in after]}",
        )
    except NotImplementedError as exc:
        record("ex05.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex05.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex06():
    """Grade the user's implementation of poker_ai/training/ppo_selfplay.py."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from poker_ai.engine.holdem import HeadsUpHoldemEnv, NUM_ACTIONS
    from poker_ai.features.state_encoder import encode_observation
    from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
    from poker_ai.training import ppo_selfplay as ppo
    from poker_ai.training.opponents import make_baseline_pool
    from poker_ai.training.rollout import PPOTransition

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        torch.manual_seed(42)
        env = HeadsUpHoldemEnv(seed=7)
        obs = env.reset(button=0, player_ids=(0, 10))
        enc = encode_observation(obs)
        legal_act = next(a for a in range(NUM_ACTIONS) if enc.legal_mask[a])
        fids, dense, mask = batch_encoded_observations([enc])

        # 1. Exact PPO clipping brake check: when ratio > 1 + eps and adv > 0,
        #    policy_loss must equal -(1 + eps) * adv and policy gradient must be 0.
        m = PokerNet(emb_dim=8, hidden_dim=32)
        with torch.no_grad():
            ml0, _ = m(fids, dense, mask)
            cur_lp = torch.distributions.Categorical(logits=ml0).log_prob(torch.tensor([legal_act]))
        # Construct old_lp so ratio = exp(cur_lp - old_lp) = 1.5 > 1.2!
        old_lp_hi = cur_lp - torch.log(torch.tensor([1.5]))
        adv_pos = torch.tensor([2.0])
        ret_zero = torch.tensor([0.0])
        m.zero_grad()
        loss_clip, metrics_clip = ppo.ppo_minibatch_loss(
            m,
            fids,
            dense,
            mask,
            torch.tensor([legal_act]),
            old_lp_hi,
            adv_pos,
            ret_zero,
            clip_eps=0.2,
            value_coef=0.0,
            entropy_coef=0.0,
        )
        loss_clip.backward()
        p_grad = m.policy_head.weight.grad
        grad_zero = p_grad is None or float(p_grad.abs().sum().item()) < 1e-6
        val_exact = abs(metrics_clip["policy_loss"] - (-2.4)) < 1e-4
        frac_exact = abs(metrics_clip["clip_frac"] - 1.0) < 1e-5
        clip_ok = grad_zero and val_exact and frac_exact
        record(
            "ex06.ppo_clip_brake",
            clip_ok,
            f"policy_loss={metrics_clip['policy_loss']:.4f} (expected -2.4), clip_frac={metrics_clip['clip_frac']:.2f}, clipped_grad_zero={grad_zero}",
        )

        # 2. Verify ppo_update runs K epochs without NaN and updates weights.
        m2 = PokerNet(emb_dim=8, hidden_dim=32)
        before_w = m2.policy_head.weight.detach().clone()
        opt2 = torch.optim.Adam(m2.parameters(), lr=1e-2)
        tr_list = [
            PPOTransition(enc, legal_act, float(cur_lp.item()), 0.0, 10.0),
            PPOTransition(enc, legal_act, float(cur_lp.item()), 0.0, -5.0),
        ] * 4
        upd_metrics = ppo.ppo_update(m2, opt2, tr_list, epochs=3, minibatch_size=4)
        changed = not torch.allclose(before_w, m2.policy_head.weight.detach())
        upd_ok = changed and isinstance(upd_metrics, dict) and "clip_frac" in upd_metrics
        record("ex06.ppo_update_loop", upd_ok, f"weights_updated={changed}, clip_frac={upd_metrics.get('clip_frac'):.2f}")

        # 3. End-to-end PPO + Historical Self-Play training & Best Checkpoint verification.
        torch.manual_seed(42)
        m3 = PokerNet(emb_dim=16, hidden_dim=64)
        baselines = make_baseline_pool()
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ppo_best.pt"
            summary = ppo.train_ppo_selfplay(
                m3,
                baselines=baselines,
                steps=140,
                hands_per_opp=60,
                lr=1.5e-3,
                eval_every=40,
                checkpoint_path=ckpt,
                seed=42,
                verbose=False,
            )
            ckpt_ok = ckpt.exists()
            if ckpt_ok:
                _, meta = PokerNet.load_checkpoint(ckpt)
                ckpt_ok = meta.get("avg_bb100") == summary["best_avg_bb100"]
        scores = summary["best_scores"]
        avg = summary["best_avg_bb100"]
        pos_count = sum(1 for v in scores.values() if v > 0)
        train_ok = ckpt_ok and avg > 100.0 and pos_count >= 3
        record(
            "ex06.ppo_selfplay_beats_pool",
            train_ok,
            f"best_avg={avg}, positive_bots={pos_count}/5, ckpt_ok={ckpt_ok}, scores={scores}",
        )
    except NotImplementedError as exc:
        record("ex06.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex06.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex07():
    """Grade the user's implementation of poker_ai/models/opponent_adapter.py."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from poker_ai.engine.holdem import HeadsUpHoldemEnv
    from poker_ai.features.state_encoder import encode_observation
    from poker_ai.models import opponent_adapter as oa
    from poker_ai.models.poker_net import PokerNet, batch_encoded_observations
    from poker_ai.training.opponents import CallingStationBot, ManiacBot
    from poker_ai.training.rollout import collect_ppo_hands, evaluate_policy

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        ckpt = ROOT / "checkpoints" / "ppo_best.pt"
        if ckpt.exists():
            base, _ = PokerNet.load_checkpoint(ckpt)
        else:
            torch.manual_seed(42)
            base = PokerNet(emb_dim=16, hidden_dim=64)

        adapted = oa.OpponentAdaptedNet(base, init_opp_id=14)
        base_trainable = sum(p.numel() for p in adapted.base.parameters() if p.requires_grad)
        total_trainable = sum(p.numel() for p in adapted.trainable_parameters())
        total_params = sum(p.numel() for p in adapted.parameters())

        # 1. Verify frozen base & exact zero-init equivalence to Base on Hand 0.
        env = HeadsUpHoldemEnv(seed=7)
        enc = encode_observation(env.reset(button=0, player_ids=(0, 14)))
        fids, dense, mask = batch_encoded_observations([enc])
        with torch.no_grad():
            base_l, base_v = base(fids, dense, mask)
            ad_l, ad_base_l, ad_v = adapted.forward_with_base(fids, dense, mask)
        zero_init_ok = torch.allclose(ad_l, base_l, atol=1e-5) and torch.allclose(ad_v, base_v, atol=1e-5)
        frozen_ok = base_trainable == 0 and 0 < total_trainable < 600
        record(
            "ex07.frozen_base_and_zero_init",
            frozen_ok and zero_init_ok,
            f"base_trainable={base_trainable}, adapter_trainable={total_trainable}/{total_params}, zero_init_match={zero_init_ok}",
        )

        # 2. Verify online_adapt_step updates ONLY adapter params & preserves base bit-for-bit.
        base_before = {k: v.detach().clone() for k, v in base.state_dict().items()}
        embed_before = adapted.opp_embed.detach().clone()
        opt = torch.optim.Adam(adapted.trainable_parameters(), lr=3e-3)
        tr, _ = collect_ppo_hands(adapted, ManiacBot(), opponent_id=1, num_hands=25, seed=101)
        metrics = oa.online_adapt_step(adapted, opt, tr, epochs=2, kl_coef=0.05)
        base_unchanged = all(torch.equal(base_before[k], v) for k, v in base.state_dict().items())
        adapter_moved = not torch.allclose(embed_before, adapted.opp_embed.detach())
        kl_ok = isinstance(metrics.get("kl"), float) and metrics["kl"] >= -1e-6

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "p1.pt"
            adapted.save_adapter(p, metadata={"hands": 25})
            fresh = oa.OpponentAdaptedNet(base, init_opp_id=14)
            meta_loaded = fresh.load_adapter(p)
            roundtrip_ok = meta_loaded.get("hands") == 25 and torch.allclose(fresh.opp_embed, adapted.opp_embed)

        record(
            "ex07.grad_isolation_and_save",
            base_unchanged and adapter_moved and kl_ok and roundtrip_ok,
            f"base_unchanged={base_unchanged}, adapter_moved={adapter_moved}, kl={metrics.get('kl'):.4f}, save_load={roundtrip_ok}",
        )

        # 3. Online exploitation gain on unseen opponent_id=1 vs ManiacBot & CallingStationBot.
        if ckpt.exists():
            gains = []
            kls = []
            for bot in (ManiacBot(), CallingStationBot()):
                torch.manual_seed(42)
                net = oa.OpponentAdaptedNet(base, init_opp_id=14)
                before_bb = evaluate_policy(net, bot, opponent_id=1, num_hands=400, seed=777, deterministic=False)
                o = torch.optim.Adam(net.trainable_parameters(), lr=3e-3)
                last_m = None
                for r in range(1, 26):
                    batch, _ = collect_ppo_hands(net, bot, opponent_id=1, num_hands=50, seed=9000 + r)
                    last_m = oa.online_adapt_step(net, o, batch, epochs=3, kl_coef=0.05)
                after_bb = evaluate_policy(net, bot, opponent_id=1, num_hands=400, seed=777, deterministic=False)
                gains.append((bot.name, round(before_bb, 1), round(after_bb, 1)))
                kls.append(round(last_m["kl"], 4))
            avg_gain = sum(a - b for _, b, a in gains) / len(gains)
            gain_ok = avg_gain > 150.0 and max(kls) < 0.30
            record(
                "ex07.online_exploitation_gain",
                gain_ok,
                f"avg_gain=+{avg_gain:.1f} BB/100, details={gains}, kls={kls}",
            )
        else:
            record("ex07.online_exploitation_gain", False, "Missing checkpoints/ppo_best.pt; run ppo_selfplay first")
    except NotImplementedError as exc:
        record("ex07.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex07.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex08():
    """Grade the user's 6-Max `nn.EmbeddingBag` implementation in labs/multi_poker_net.py."""
    from poker_ai.engine.holdem import NUM_ACTIONS
    from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
    from poker_ai.features.multi_state_encoder import (
        EncodedMultiObservation,
        batch_multi_observations,
        encode_multi_observation,
    )
    from labs import multi_poker_net as mpn

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        torch.manual_seed(42)
        model = mpn.MultiPokerNet(emb_dim=16, hidden_dim=64)

        # 1. Verify EmbeddingBag pools variable-length active opponent sets (1 vs 3 vs 5 opponents).
        env = MultiPlayerHoldemEnv(num_players=6, seed=7)
        rng = random.Random(7)
        samples = []
        obs = env.reset(button=0, player_ids=(10, 11, 12, 13, 14, 15))
        while len(samples) < 16:
            if env.done:
                obs = env.reset(button=len(samples) % 6, player_ids=(10, 11, 12, 13, 14, 15))
                continue
            samples.append(encode_multi_observation(obs))
            legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
            obs, _, _ = env.step(rng.choice(legal))

        # Explicit test: same state with 1 active opp vs 3 active opps must differ,
        # and opp_bag([11, 12]) must equal mean(opp_bag([11]), opp_bag([12])).
        s0 = samples[0]
        e_a = EncodedMultiObservation(s0.single_fids, (11,), s0.dense, s0.legal_mask)
        e_b = EncodedMultiObservation(s0.single_fids, (12,), s0.dense, s0.legal_mask)
        e_ab = EncodedMultiObservation(s0.single_fids, (11, 12), s0.dense, s0.legal_mask)
        _, flat_ab, off_ab, _, _ = batch_multi_observations([e_a, e_b, e_ab])
        with torch.no_grad():
            bag_out = model.opp_bag(flat_ab, off_ab)
        mean_ok = torch.allclose(bag_out[2], 0.5 * (bag_out[0] + bag_out[1]), atol=1e-5)
        record(
            "ex08.embedding_bag_mean",
            mean_ok,
            f"variable-length mean pooling exact={mean_ok}",
        )

        # 2. Shapes, illegal action mask, and gradient flow through BOTH slot_emb and opp_bag.
        fids, flat_o, offs, dense, mask = batch_multi_observations(samples)
        ml, val = model(fids, flat_o, offs, dense, mask)
        shapes_ok = tuple(ml.shape) == (16, NUM_ACTIONS) and tuple(val.shape) == (16,)
        probs = torch.softmax(ml, dim=-1)
        max_ill = float(probs[~mask].max().item()) if (~mask).any() else 0.0
        model.zero_grad()
        (ml[mask].sum() + val.sum()).backward()
        missing = [
            name
            for name, p in model.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all().item() or p.grad.abs().sum().item() == 0
        ]
        grad_ok = shapes_ok and max_ill < 1e-7 and len(missing) == 0
        record(
            "ex08.shapes_mask_and_grads",
            grad_ok,
            f"shapes_ok={shapes_ok}, max_illegal={max_ill:.2e}, missing_grads={missing}",
        )

        # 3. End-to-end 20-hand 6-Max rollout + 16-state overfit sanity check.
        r_env = MultiPlayerHoldemEnv(num_players=6, seed=99)
        for h in range(20):
            o = r_env.reset(button=h % 6, player_ids=(10, 11, 12, 13, 14, 15))
            while not r_env.done:
                act, p_list, v_out = model.select_action(encode_multi_observation(o), deterministic=(h % 2 == 0))
                if not (isinstance(act, int) and o.legal_mask[act]):
                    raise AssertionError(f"Illegal action {act} in 6-max rollout")
                o, _, _ = r_env.step(act)

        targets = torch.tensor([next(a for a in range(NUM_ACTIONS) if e.legal_mask[a]) for e in samples], dtype=torch.long)
        v_targets = torch.linspace(-2.0, 2.0, steps=16)
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        for _ in range(80):
            opt.zero_grad()
            out_l, out_v = model(fids, flat_o, offs, dense, mask)
            loss = torch.nn.functional.cross_entropy(out_l, targets) + torch.nn.functional.mse_loss(out_v, v_targets)
            loss.backward()
            opt.step()
        with torch.no_grad():
            out_l, out_v = model(fids, flat_o, offs, dense, mask)
            acc = float((out_l.argmax(dim=-1) == targets).float().mean().item())
            final_loss = float(
                (torch.nn.functional.cross_entropy(out_l, targets) + torch.nn.functional.mse_loss(out_v, v_targets)).item()
            )
        overfit_ok = acc >= 0.90 and final_loss < 0.15
        record("ex08.six_max_rollout_and_overfit", overfit_ok, f"20_hands=ok, acc={acc:.1%}, loss={final_loss:.4f}")
    except NotImplementedError as exc:
        record("ex08.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex08.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


def grade_ex09():
    """Grade the user's DIN Target Attention implementation in din_poker_net.py."""
    from poker_ai.engine.holdem import NUM_ACTIONS
    from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
    from poker_ai.features.multi_state_encoder import (
        EncodedMultiObservation,
        MAX_OPPS,
        OPP_STATE_FOLDED,
        OPP_STATE_LAST_AGGRESSOR,
        OPP_STATE_WAITING,
        batch_attention_observations,
        encode_multi_observation,
    )
    from poker_ai.models import din_poker_net as dpn

    checks = []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    try:
        torch.manual_seed(42)
        model = dpn.DINPokerNet(emb_dim=16, hidden_dim=64)

        env = MultiPlayerHoldemEnv(num_players=6, seed=17)
        rng = random.Random(17)
        samples = []
        obs = env.reset(button=0, player_ids=(10, 11, 12, 13, 14, 15))
        while len(samples) < 16:
            if env.done:
                obs = env.reset(button=len(samples) % 6, player_ids=(10, 11, 12, 13, 14, 15))
                continue
            samples.append(encode_multi_observation(obs))
            legal = [a for a in range(NUM_ACTIONS) if obs.legal_mask[a]]
            obs, _, _ = env.step(rng.choice(legal))

        # 1. Verify folded seats get ~0 attention weight AND mutating folded seats does not change output!
        s0 = samples[0]
        pad_n = MAX_OPPS - 2
        e1 = EncodedMultiObservation(
            s0.single_fids, (11, 12), s0.dense, s0.legal_mask,
            opp_seat_ids=(11, 12) + tuple(13 + i for i in range(pad_n)),
            opp_seat_states=(OPP_STATE_LAST_AGGRESSOR, OPP_STATE_WAITING) + (OPP_STATE_FOLDED,) * pad_n,
            opp_valid_mask=(True, True) + (False,) * pad_n,
        )
        e2 = EncodedMultiObservation(
            s0.single_fids, (11, 12), s0.dense, s0.legal_mask,
            opp_seat_ids=(11, 12) + tuple(50 + i for i in range(pad_n)),  # Mutated folded seats!
            opp_seat_states=(OPP_STATE_LAST_AGGRESSOR, OPP_STATE_WAITING) + (OPP_STATE_LAST_AGGRESSOR,) * pad_n,
            opp_valid_mask=(True, True) + (False,) * pad_n,
        )
        with torch.no_grad():
            l1, v1, a1 = model.forward_with_attention(*batch_attention_observations([e1]))
            l2, v2, a2 = model.forward_with_attention(*batch_attention_observations([e2]))
        folded_zero = float(a1[0, 2:].max().item()) < 1e-7
        sums_one = abs(float(a1[0].sum().item()) - 1.0) < 1e-5
        invariant = torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)
        record(
            "ex09.attention_mask_invariance",
            folded_zero and sums_one and invariant,
            f"folded_max_w={float(a1[0, 2:].max().item()):.2e}, sum={float(a1[0].sum().item()):.4f}, folded_mutation_invariant={invariant}",
        )

        # 2. Verify dynamic weights (changing aggressor state shifts weights) & full gradient flow!
        e3 = EncodedMultiObservation(
            s0.single_fids, (11, 12), s0.dense, s0.legal_mask,
            opp_seat_ids=(11, 12) + (0,) * pad_n,
            opp_seat_states=(OPP_STATE_WAITING, OPP_STATE_LAST_AGGRESSOR) + (OPP_STATE_FOLDED,) * pad_n,
            opp_valid_mask=(True, True) + (False,) * pad_n,
        )
        with torch.no_grad():
            _, _, a3 = model.forward_with_attention(*batch_attention_observations([e3]))
        dynamic_ok = not torch.allclose(a1[0, :2], a3[0, :2], atol=1e-5)

        batch_t = batch_attention_observations(samples)
        ml, val, attn = model.forward_with_attention(*batch_t)
        model.zero_grad()
        (ml[batch_t[-1]].sum() + val.sum()).backward()
        missing = [
            name for name, p in model.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all().item() or p.grad.abs().sum().item() == 0
        ]
        grad_ok = dynamic_ok and len(missing) == 0
        record(
            "ex09.dynamic_attention_and_grads",
            grad_ok,
            f"aggressor_shifts_weights={dynamic_ok}, missing_grads={missing}",
        )

        # 3. 20-hand 6-Max rollout returning live attention weights + 16-state overfit sanity check.
        r_env = MultiPlayerHoldemEnv(num_players=6, seed=101)
        for h in range(20):
            o = r_env.reset(button=h % 6, player_ids=(10, 11, 12, 13, 14, 15))
            while not r_env.done:
                act, _, _, w_list = model.select_action_with_attention(encode_multi_observation(o))
                if not (isinstance(act, int) and o.legal_mask[act] and len(w_list) == MAX_OPPS):
                    raise AssertionError("Invalid action or attention weights in 6-max rollout")
                o, _, _ = r_env.step(act)

        targets = torch.tensor([next(a for a in range(NUM_ACTIONS) if e.legal_mask[a]) for e in samples], dtype=torch.long)
        v_targets = torch.linspace(-2.0, 2.0, steps=16)
        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        for _ in range(80):
            opt.zero_grad()
            out_l, out_v = model(*batch_t)
            loss = torch.nn.functional.cross_entropy(out_l, targets) + torch.nn.functional.mse_loss(out_v, v_targets)
            loss.backward()
            opt.step()
        with torch.no_grad():
            out_l, out_v = model(*batch_t)
            acc = float((out_l.argmax(dim=-1) == targets).float().mean().item())
            final_loss = float(
                (torch.nn.functional.cross_entropy(out_l, targets) + torch.nn.functional.mse_loss(out_v, v_targets)).item()
            )
        overfit_ok = acc >= 0.90 and final_loss < 0.15
        record("ex09.six_max_rollout_and_overfit", overfit_ok, f"20_hands=ok, acc={acc:.1%}, loss={final_loss:.4f}")
    except NotImplementedError as exc:
        record("ex09.todo", False, str(exc))
        return False
    except Exception as exc:
        record("ex09.runtime", False, f"{type(exc).__name__}: {exc}")
        return False

    return all(ok for _, ok, _ in checks)


GRADERS = {
    "ex02": grade_ex02,
    "ex03": grade_ex03,
    "ex04": grade_ex04,
    "ex05": grade_ex05,
    "ex06": grade_ex06,
    "ex07": grade_ex07,
    "ex08": grade_ex08,
    "ex09": grade_ex09,
}


def run_tests():
    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT)
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


def print_status(data):
    cur = data["current"]
    active_reviews = [r["id"] for r in data["needs_review"] if r.get("status") == "active"]
    print(f"Stage: {cur['stage']} | Active Q: {cur['active_question']} ({cur['active_topic']})")
    print(f"Mastered: {len(data['mastered'])} | Active reviews: {active_reviews}")
    print(f"Next code milestone: {cur['next_code_milestone']}")


def _hand_for_13x13_cell(r_row, r_col):
    """Map 13x13 matrix coordinates (12=A .. 0=2) to a concrete 2-card tuple.

    Diagonal = pocket pair, upper triangle (r_row > r_col) = suited, lower = offsuit.
    """
    from poker_ai.engine.cards import make_card

    if r_row == r_col:
        return (make_card(r_row, 3), make_card(r_row, 2))
    if r_row > r_col:
        return (make_card(r_row, 3), make_card(r_col, 3))
    return (make_card(r_col, 3), make_card(r_row, 2))


def _deck_placing_hand(num_players, target_seat, hole_cards):
    used = list(hole_cards)
    rest = [c for c in range(52) if c not in used]
    it = iter(rest)
    dealt = []
    for s in range(num_players):
        if s == target_seat:
            dealt.extend(hole_cards)
        else:
            dealt.extend([next(it), next(it)])
    rem = list(it)
    return rem + list(reversed(dealt))


def compute_preflop_chart(mode="6max", pos="BTN", ckpt_path=None):
    """Compute 13x13 preflop action probabilities `(fold, call, raise)` for a saved checkpoint."""
    from poker_ai.engine.cards import RANKS
    from poker_ai.engine.holdem import ACTION_BET_75, ACTION_FOLD, HeadsUpHoldemEnv
    from poker_ai.engine.multi_holdem import MultiPlayerHoldemEnv
    from poker_ai.features.multi_state_encoder import encode_multi_observation
    from poker_ai.features.state_encoder import encode_observation
    from poker_ai.models.din_poker_net import DINPokerNet
    from poker_ai.models.poker_net import PokerNet

    pos = pos.upper()
    grid = []

    if mode == "6max":
        pos_map = {"UTG": (3, 0), "HJ": (4, 1), "CO": (5, 2), "BTN": (0, 3), "SB": (1, 4)}
        if pos not in pos_map:
            raise ValueError(f"6max pos must be one of {sorted(pos_map)}, got {pos!r}")
        target_seat, pre_folds = pos_map[pos]
        path = Path(ckpt_path) if ckpt_path else ROOT / "checkpoints" / "din_unified.pt"
        model, _ = DINPokerNet.load_checkpoint(path)
        for r in range(12, -1, -1):
            row = []
            for c in range(12, -1, -1):
                hc = _hand_for_13x13_cell(r, c)
                env = MultiPlayerHoldemEnv(num_players=6, seed=1)
                obs = env.reset(
                    button=0,
                    player_ids=(0,) * 6,
                    deck=_deck_placing_hand(6, target_seat, hc),
                )
                for _ in range(pre_folds):
                    obs, _, _ = env.step(ACTION_FOLD)
                _, probs, _ = model.select_action(encode_multi_observation(obs), deterministic=True)
                row.append((probs[0], probs[1], sum(probs[2:])))
            grid.append(row)
    elif mode == "hu":
        if pos not in ("BTN", "BB"):
            raise ValueError(f"hu pos must be 'BTN' (open) or 'BB' (vs raise), got {pos!r}")
        path = Path(ckpt_path) if ckpt_path else ROOT / "checkpoints" / "ppo_best.pt"
        model, _ = PokerNet.load_checkpoint(path)
        target_seat = 0 if pos == "BTN" else 1
        for r in range(12, -1, -1):
            row = []
            for c in range(12, -1, -1):
                hc = _hand_for_13x13_cell(r, c)
                env = HeadsUpHoldemEnv(seed=1)
                obs = env.reset(
                    button=0,
                    player_ids=(0, 0),
                    deck=_deck_placing_hand(2, target_seat, hc),
                )
                if pos == "BB":
                    obs, _, _ = env.step(ACTION_BET_75)
                _, probs, _ = model.select_action(encode_observation(obs), deterministic=True)
                row.append((probs[0], probs[1], sum(probs[2:])))
            grid.append(row)
    else:
        raise ValueError(f"mode must be '6max' or 'hu', got {mode!r}")

    return {"mode": mode, "pos": pos, "ranks": RANKS[::-1], "grid": grid, "ckpt": str(path)}


def print_preflop_chart(chart, color=True):
    ranks = chart["ranks"]
    r_cnt = c_cnt = f_cnt = m_cnt = 0
    gold = "\033[1;33m" if color else ""
    green = "\033[1;32m" if color else ""
    cyan = "\033[1;36m" if color else ""
    dim = "\033[2m" if color else ""
    rst = "\033[0m" if color else ""

    title = f"{chart['mode'].upper()} {chart['pos']} 13x13 翻前范围图 ({Path(chart['ckpt']).name})"
    print(f"\n=== {title} ===")
    print("图例: 上三角=同花(s)  对角线=对子  下三角=非同花(o) | R=加注>=50%  C=跟注>=50%  m=混合  .=弃牌>=50%")
    print("   " + " ".join(f"{ch:>2s}" for ch in ranks))
    for r_idx, row in enumerate(chart["grid"]):
        cells = []
        for pf, pc, pr in row:
            if pr >= 0.5:
                cells.append(f"{gold} R{rst}"); r_cnt += 1
            elif pc >= 0.5:
                cells.append(f"{green} C{rst}"); c_cnt += 1
            elif pf >= 0.5:
                cells.append(f"{dim} .{rst}"); f_cnt += 1
            else:
                cells.append(f"{cyan} m{rst}"); m_cnt += 1
        print(f" {ranks[r_idx]} " + " ".join(cells))
    print(
        f"统计(169格): Raise={r_cnt} ({r_cnt/169:.0%}) | Call={c_cnt} ({c_cnt/169:.0%}) | "
        f"Mixed={m_cnt} ({m_cnt/169:.0%}) | Fold={f_cnt} ({f_cnt/169:.0%})"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="check", choices=("check", "bench", "status", "grade", "chart"))
    parser.add_argument("exercise", nargs="?", help="Exercise ID for `grade`, e.g. ex02")
    parser.add_argument("--mode", choices=("6max", "hu"), default="6max", help="Model mode for `chart`")
    parser.add_argument("--pos", default="BTN", help="Position for `chart`: UTG/HJ/CO/BTN/SB (6max) or BTN/BB (hu)")
    parser.add_argument("--ckpt", default=None, help="Optional custom checkpoint path for `chart`")
    parser.add_argument("--html", action="store_true", help="Generate GTO-Wizard-style HTML range chart")
    parser.add_argument("--open", action="store_true", help="Open generated HTML range chart in browser")
    args = parser.parse_args(argv)

    progress = validate_progress()
    if args.command == "status":
        print_status(progress)
        return 0

    if args.command == "chart":
        if args.html:
            from poker_ai.serving.range_chart import generate_range_chart_html
            import webbrowser

            out, scenarios = generate_range_chart_html()
            print(f"已生成 {len(scenarios)} 个场景的交互式 13x13 翻前范围图：{out}")
            if args.open:
                webbrowser.open(out.resolve().as_uri())
            return 0
        chart = compute_preflop_chart(mode=args.mode, pos=args.pos, ckpt_path=args.ckpt)
        print_preflop_chart(chart, color=sys.stdout.isatty())
        return 0

    if args.command == "grade":
        if args.exercise not in GRADERS:
            print(f"Unknown exercise: {args.exercise!r}. Available: {sorted(GRADERS)}")
            return 1
        ok = GRADERS[args.exercise]()
        return 0 if ok else 1

    ok = True
    if args.command == "check":
        print("=== Progress ===")
        print_status(progress)
        print("\n=== Unit Tests ===")
        if not run_tests():
            ok = False

    print("\n=== Benchmarks ===")
    for fn in BENCHMARKS:
        res = fn()
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {json.dumps(res, ensure_ascii=False)}")
        if not res["passed"]:
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
