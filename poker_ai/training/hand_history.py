"""Model-agnostic raw Texas Hold'em hand history logger and deterministic replayer.

Stores ONLY raw game events (cards, stacks, blinds, button, actions, outcome)
with ZERO coupling to any specific feature encoder or FID schema. Any future
model/feature version can replay these JSONL logs through `HeadsUpHoldemEnv`
to regenerate fresh Observations on demand.
"""

import json
from pathlib import Path

from poker_ai.engine.cards import format_card, parse_card
from poker_ai.engine.holdem import HeadsUpHoldemEnv


RAW_SCHEMA_VERSION = 2


def build_raw_hand_record(
    *,
    player,
    hand_num,
    sb,
    bb,
    button_seat,
    human_seat,
    start_stacks,
    hole_cards_by_seat,
    board,
    history,
    result,
):
    """Build a JSON-serializable, encoder-agnostic raw hand record."""
    ai_seat = 1 - human_seat
    actions = [
        {
            "street": rec.street,
            "actor": "human" if rec.player == human_seat else "ai",
            "action": rec.action,
            "amount": rec.amount,
        }
        for rec in history
    ]
    return {
        "schema_version": RAW_SCHEMA_VERSION,
        "player": str(player),
        "hand_num": int(hand_num),
        "sb": int(sb),
        "bb": int(bb),
        "human_is_button": bool(button_seat == human_seat),
        "start_stacks": {
            "human": int(start_stacks[human_seat]),
            "ai": int(start_stacks[ai_seat]),
        },
        "human_cards": [format_card(c) for c in hole_cards_by_seat[human_seat]],
        "ai_cards": [format_card(c) for c in hole_cards_by_seat[ai_seat]],
        "board": [format_card(c) for c in board],
        "actions": actions,
        "showdown": bool(result.showdown),
        "winner": (
            "human"
            if result.winner == human_seat
            else ("ai" if result.winner == ai_seat else "split")
        ),
        "deltas": {
            "human": int(result.deltas[human_seat]),
            "ai": int(result.deltas[ai_seat]),
        },
    }


def append_raw_hand(path, record):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_raw_hands(paths):
    """Load and merge raw hand records from one or more JSONL files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    records = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("schema_version") == RAW_SCHEMA_VERSION:
                records.append(rec)
    return records


def replay_raw_hand(record, human_opp_id=1):
    """Deterministically replay a raw hand record into fresh player-local Observations.

    Returns list of dicts: {"actor": "human"|"ai", "obs": Observation, "action": int, "delta_bb": float}.
    """
    human_cards = tuple(parse_card(c) for c in record["human_cards"])
    ai_cards = tuple(parse_card(c) for c in record["ai_cards"])
    board_cards = tuple(parse_card(c) for c in record["board"])
    used = list(human_cards) + list(ai_cards) + list(board_cards)
    rest = [c for c in range(52) if c not in used]
    # HeadsUpHoldemEnv pops from end: seat 0 cards, seat 1 cards, then board cards.
    deck = rest + list(reversed(used))

    sb = int(record["sb"])
    bb = int(record["bb"])
    s_h = int(record["start_stacks"]["human"])
    s_a = int(record["start_stacks"]["ai"])
    env = HeadsUpHoldemEnv(starting_stack=max(s_h, s_a, bb + 1), sb=sb, bb=bb, seed=0)
    button = 0 if record["human_is_button"] else 1
    obs = env.reset(button=button, stacks=(s_h, s_a), player_ids=(human_opp_id, 0), deck=deck)

    step_out = []
    for act_rec in record["actions"]:
        actor = "human" if obs.player == 0 else "ai"
        if actor != act_rec["actor"]:
            raise ValueError(f"Replay actor mismatch: expected {act_rec['actor']}, got {actor}")
        action = int(act_rec["action"])
        delta_bb = float(record["deltas"][actor]) / float(bb)
        step_out.append({"actor": actor, "obs": obs, "action": action, "delta_bb": delta_bb})
        obs, _, _ = env.step(action)

    if not env.done:
        raise ValueError("Raw hand replay ended before terminal state")
    return step_out
