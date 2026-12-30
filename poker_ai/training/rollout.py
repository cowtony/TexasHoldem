"""Rollout trajectory collection and BB/100 evaluation utilities."""

from dataclasses import dataclass
import random
import torch

from poker_ai.engine.holdem import HeadsUpHoldemEnv
from poker_ai.features.state_encoder import EncodedObservation, encode_observation


@dataclass(frozen=True)
class Transition:
    """One decision step taken by the learning agent inside a completed hand."""

    encoded_obs: EncodedObservation
    action: int
    return_bb: float  # Terminal net chip return of this hand measured in big blinds.


@dataclass(frozen=True)
class PPOTransition:
    """Decision step with frozen rollout `old_log_prob` and `old_value` for PPO."""

    encoded_obs: EncodedObservation
    action: int
    old_log_prob: float
    old_value: float
    return_bb: float


# Standard stack depth tiers (in big blinds) for stack-depth domain randomization.
STACK_DEPTH_TIERS_BB = (15, 30, 60, 100, 150)


def sample_hand_stacks(rng, bb=2, default_stack=200, randomize_stacks=False):
    """Sample `(stack0, stack1)` for a hand; supports symmetric & asymmetric short/deep stacks."""
    if not randomize_stacks:
        return (default_stack, default_stack)
    if rng.random() < 0.7:
        depth = rng.choice(STACK_DEPTH_TIERS_BB)
        chips = depth * bb
        return (chips, chips)
    d0 = rng.choice(STACK_DEPTH_TIERS_BB)
    d1 = rng.choice(STACK_DEPTH_TIERS_BB)
    return (d0 * bb, d1 * bb)


class SnapshotOpponent:
    """Frozen PokerNet snapshot wrapped as a callable opponent for Self-Play pools."""

    def __init__(self, model, name, opponent_id, temperature=1.0):
        self.model = model
        self.name = name
        self.opponent_id = int(opponent_id)
        self.temperature = float(temperature)

    def __call__(self, obs, rng):
        enc = encode_observation(obs)
        action, _, _ = self.model.select_action(
            enc, deterministic=False, temperature=self.temperature
        )
        return action


def collect_ppo_hands(
    model,
    opponent_fn,
    opponent_id,
    num_hands,
    seed=None,
    starting_stack=200,
    sb=1,
    bb=2,
    temperature=1.0,
    randomize_stacks=False,
):
    """Play `num_hands` against `opponent_fn`, storing `old_log_prob` & `old_value`."""
    rng = random.Random(seed)
    env = HeadsUpHoldemEnv(starting_stack=starting_stack, sb=sb, bb=bb, seed=rng.randrange(10**9))
    transitions = []
    total_bb = 0.0

    for h in range(num_hands):
        hero_seat = h % 2
        opp_seat = 1 - hero_seat
        player_ids = [0, 0]
        player_ids[hero_seat] = 0
        player_ids[opp_seat] = int(opponent_id)

        hand_stacks = sample_hand_stacks(
            rng, bb=bb, default_stack=starting_stack, randomize_stacks=randomize_stacks
        )
        obs = env.reset(button=(h // 2) % 2, stacks=hand_stacks, player_ids=tuple(player_ids))
        hand_steps = []
        while not env.done:
            if obs.player == hero_seat:
                enc = encode_observation(obs)
                action, probs, val = model.select_action(
                    enc, deterministic=False, temperature=temperature
                )
                old_lp = float(torch.log(torch.tensor(max(probs[action], 1e-12))).item())
                hand_steps.append((enc, action, old_lp, val))
            else:
                action = opponent_fn(obs, rng)
            obs, _, _ = env.step(action)

        ret_bb = env.result.deltas[hero_seat] / float(bb)
        total_bb += ret_bb
        for enc, act, old_lp, old_v in hand_steps:
            transitions.append(
                PPOTransition(
                    encoded_obs=enc,
                    action=act,
                    old_log_prob=old_lp,
                    old_value=old_v,
                    return_bb=ret_bb,
                )
            )

    bb_per_100 = (total_bb / max(1, num_hands)) * 100.0
    return transitions, bb_per_100


def collect_selfplay_hands(
    model,
    num_hands,
    opponent_id=0,
    seed=None,
    starting_stack=200,
    sb=1,
    bb=2,
    temperature=1.0,
    randomize_stacks=False,
):
    """AlphaZero-style mirror self-play: `model` plays BOTH seats and collects both trajectories."""
    rng = random.Random(seed)
    env = HeadsUpHoldemEnv(starting_stack=starting_stack, sb=sb, bb=bb, seed=rng.randrange(10**9))
    transitions = []

    for h in range(num_hands):
        hand_stacks = sample_hand_stacks(
            rng, bb=bb, default_stack=starting_stack, randomize_stacks=randomize_stacks
        )
        obs = env.reset(
            button=h % 2,
            stacks=hand_stacks,
            player_ids=(int(opponent_id), int(opponent_id)),
        )
        seat_steps = ([], [])
        while not env.done:
            seat = obs.player
            enc = encode_observation(obs)
            action, probs, val = model.select_action(
                enc, deterministic=False, temperature=temperature
            )
            old_lp = float(torch.log(torch.tensor(max(probs[action], 1e-12))).item())
            seat_steps[seat].append((enc, action, old_lp, val))
            obs, _, _ = env.step(action)

        for seat in (0, 1):
            ret_bb = env.result.deltas[seat] / float(bb)
            for enc, act, old_lp, old_v in seat_steps[seat]:
                transitions.append(
                    PPOTransition(
                        encoded_obs=enc,
                        action=act,
                        old_log_prob=old_lp,
                        old_value=old_v,
                        return_bb=ret_bb,
                    )
                )

    return transitions


def collect_hands(
    model,
    opponent_fn,
    opponent_id,
    num_hands,
    seed=None,
    starting_stack=200,
    sb=1,
    bb=2,
    temperature=1.0,
):
    """Play `num_hands` against `opponent_fn`, alternating seats and button.

    Returns `(transitions, bb_per_100)` for `model`.
    """
    rng = random.Random(seed)
    env = HeadsUpHoldemEnv(starting_stack=starting_stack, sb=sb, bb=bb, seed=rng.randrange(10**9))
    transitions = []
    total_bb = 0.0

    for h in range(num_hands):
        hero_seat = h % 2
        opp_seat = 1 - hero_seat
        player_ids = [0, 0]
        player_ids[hero_seat] = 0
        player_ids[opp_seat] = int(opponent_id)

        obs = env.reset(button=(h // 2) % 2, player_ids=tuple(player_ids))
        hand_steps = []
        while not env.done:
            if obs.player == hero_seat:
                enc = encode_observation(obs)
                action, _, _ = model.select_action(enc, deterministic=False, temperature=temperature)
                hand_steps.append((enc, action))
            else:
                action = opponent_fn(obs, rng)
            obs, _, _ = env.step(action)

        ret_bb = env.result.deltas[hero_seat] / float(bb)
        total_bb += ret_bb
        for enc, act in hand_steps:
            transitions.append(Transition(encoded_obs=enc, action=act, return_bb=ret_bb))

    bb_per_100 = (total_bb / max(1, num_hands)) * 100.0
    return transitions, bb_per_100


def evaluate_policy(
    model,
    opponent_fn,
    opponent_id,
    num_hands=300,
    seed=12345,
    starting_stack=200,
    sb=1,
    bb=2,
    deterministic=True,
):
    """Evaluate `model` against `opponent_fn` on fixed seeds; return BB/100."""
    rng = random.Random(seed)
    env = HeadsUpHoldemEnv(starting_stack=starting_stack, sb=sb, bb=bb, seed=rng.randrange(10**9))
    total_bb = 0.0

    for h in range(num_hands):
        hero_seat = h % 2
        opp_seat = 1 - hero_seat
        player_ids = [0, 0]
        player_ids[hero_seat] = 0
        player_ids[opp_seat] = int(opponent_id)

        obs = env.reset(button=(h // 2) % 2, player_ids=tuple(player_ids))
        while not env.done:
            if obs.player == hero_seat:
                enc = encode_observation(obs)
                action, _, _ = model.select_action(enc, deterministic=deterministic)
            else:
                action = opponent_fn(obs, rng)
            obs, _, _ = env.step(action)

        total_bb += env.result.deltas[hero_seat] / float(bb)

    return (total_bb / max(1, num_hands)) * 100.0
