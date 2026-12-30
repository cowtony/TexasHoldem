"""Multi-Player (2 to 10 seats) No-Limit Texas Hold'em simulator with Side Pots.

Implements exact multi-way Hold'em rules:
  - Button rotates clockwise; for N >= 3, SB = button+1, BB = button+2.
  - Preflop first actor is UTG = (button+3) % N (or button when N == 2).
  - Postflop first actor is the first live non-all-in player clockwise from button+1.
  - Exact layered Main Pot + Side Pots calculation for arbitrary unequal all-ins,
    with WSOP clockwise odd-chip distribution on multi-way split pots.
  - Strictly player-local `MultiObservation` with zero hidden opponent info.
"""

from dataclasses import dataclass
import random

from poker_ai.engine.cards import evaluate_hand
from poker_ai.engine.holdem import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_150,
    ACTION_CHECK_CALL,
    ACTION_FOLD,
    ActionRecord,
    FLOP,
    NUM_ACTIONS,
    POT_FRACTIONS,
    PREFLOP,
    RIVER,
    SHOWDOWN,
    TURN,
)


MAX_PLAYERS = 10

# Canonical full-ring position indices (0..9)
POS_SB = 0
POS_BB = 1
POS_UTG = 2
POS_UTG1 = 3
POS_UTG2 = 4
POS_MP = 5
POS_LJ = 6
POS_HJ = 7
POS_CO = 8
POS_BTN = 9
POSITION_NAMES = ("SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "LJ", "HJ", "CO", "BTN")

_POS_TABLES = {
    2: (POS_BTN, POS_BB),
    3: (POS_BTN, POS_SB, POS_BB),
    4: (POS_BTN, POS_SB, POS_BB, POS_CO),
    5: (POS_BTN, POS_SB, POS_BB, POS_HJ, POS_CO),
    6: (POS_BTN, POS_SB, POS_BB, POS_UTG, POS_HJ, POS_CO),
    7: (POS_BTN, POS_SB, POS_BB, POS_UTG, POS_LJ, POS_HJ, POS_CO),
    8: (POS_BTN, POS_SB, POS_BB, POS_UTG, POS_UTG1, POS_LJ, POS_HJ, POS_CO),
    9: (POS_BTN, POS_SB, POS_BB, POS_UTG, POS_UTG1, POS_MP, POS_LJ, POS_HJ, POS_CO),
    10: (POS_BTN, POS_SB, POS_BB, POS_UTG, POS_UTG1, POS_UTG2, POS_MP, POS_LJ, POS_HJ, POS_CO),
}


def seat_position_id(seat, button, num_players):
    """Map any seat in a 2..10 player table to canonical full-ring position id (0..9)."""
    n = int(num_players)
    if n not in _POS_TABLES:
        raise ValueError(f"num_players must be in 2..{MAX_PLAYERS}, got {num_players}")
    rel = (int(seat) - int(button)) % n
    return _POS_TABLES[n][rel]


@dataclass(frozen=True)
class MultiObservation:
    """Strictly player-local view of a 2..10 player Hold'em table."""

    seat: int
    num_players: int
    position_id: int              # 0..9 (SB, BB, UTG, UTG+1, UTG+2, MP, LJ, HJ, CO, BTN)
    active_opponent_ids: tuple    # Variable-length (1..9) IDs of non-folded opponents
    num_active_players: int       # Count of all non-folded players including self (2..10)
    street: int
    hole_cards: tuple
    board: tuple
    pot: int
    my_stack: int
    max_opp_stack: int            # Effective max stack among non-folded opponents
    all_stacks: tuple             # Public stack snapshot for all seats
    all_folded: tuple             # Public folded flags for all seats
    all_street_contrib: tuple     # Public current-street contributions for all seats
    my_street_contrib: int
    to_call: int
    bb: int
    legal_mask: tuple
    action_amounts: tuple
    history: tuple


@dataclass(frozen=True)
class MultiHandResult:
    winners: tuple                # Tuple of winning seat indices (across main/side pots)
    showdown: bool
    deltas: tuple                 # Per-seat net chip deltas, strictly sums to 0
    board: tuple
    revealed_hands: dict          # {seat: (c1, c2)} ONLY populated for live players on showdown
    side_pots: tuple              # Tuple of (amount, eligible_seats, pot_winners)


class MultiPlayerHoldemEnv:
    """2-to-10 player No-Limit Texas Hold'em environment with exact Side Pots."""

    def __init__(
        self,
        num_players=6,
        starting_stack=200,
        sb=1,
        bb=2,
        max_raises_per_street=4,
        seed=None,
    ):
        if not (2 <= int(num_players) <= MAX_PLAYERS):
            raise ValueError(f"num_players must be in 2..{MAX_PLAYERS}, got {num_players}")
        if starting_stack <= bb or sb <= 0 or bb <= sb:
            raise ValueError("Require 0 < sb < bb < starting_stack")
        self.num_players = int(num_players)
        self.default_stack = int(starting_stack)
        self.sb = int(sb)
        self.bb = int(bb)
        self.max_raises_per_street = int(max_raises_per_street)
        self.rng = random.Random(seed)

        self.button = 0
        self.player_ids = tuple(range(self.num_players))
        self.done = True
        self.result = None
        self._reset_fields()

    def _reset_fields(self):
        n = self.num_players
        self._deck = []
        self._hole_cards = tuple(() for _ in range(n))
        self.board = ()
        self.street = PREFLOP
        self.start_stacks = [self.default_stack] * n
        self.stacks = [self.default_stack] * n
        self.folded = [False] * n
        self.total_contrib = [0] * n
        self.street_contrib = [0] * n
        self.acted_this_street = [False] * n
        self.can_raise_this_street = [True] * n
        self.pot = 0
        self.current_player = 0
        self.raises_this_street = 0
        self.last_raise_size = self.bb
        self.last_full_bet = 0
        self.history = []

    def _live_seats(self):
        return [s for s in range(self.num_players) if not self.folded[s]]

    def _can_act_seats(self):
        return [s for s in range(self.num_players) if not self.folded[s] and self.stacks[s] > 0]

    def _next_actor_from(self, start_seat):
        n = self.num_players
        max_bet = max(self.street_contrib)
        for offset in range(n):
            s = (start_seat + offset) % n
            if self.folded[s] or self.stacks[s] == 0:
                continue
            if (not self.acted_this_street[s]) or (self.street_contrib[s] < max_bet):
                return s
        return None

    def reset(self, button=None, stacks=None, player_ids=None, deck=None):
        self._reset_fields()
        n = self.num_players
        self.done = False
        self.result = None
        self.player_ids = tuple(range(n)) if player_ids is None else tuple(int(x) for x in player_ids)
        if len(self.player_ids) != n:
            raise ValueError(f"Expected {n} player_ids, got {len(self.player_ids)}")
        self.button = self.rng.randrange(n) if button is None else int(button) % n

        if stacks is not None:
            if len(stacks) != n or any(int(s) <= 0 for s in stacks):
                raise ValueError(f"Expected {n} positive stacks, got {stacks!r}")
            self.start_stacks = [int(s) for s in stacks]
            self.stacks = [int(s) for s in stacks]

        if deck is not None:
            if len(deck) != 52 or len(set(deck)) != 52:
                raise ValueError("Custom deck must contain all 52 distinct cards")
            self._deck = list(deck)
        else:
            self._deck = list(range(52))
            self.rng.shuffle(self._deck)

        self._hole_cards = tuple((self._deck.pop(), self._deck.pop()) for _ in range(n))

        sb_seat = self.button if n == 2 else (self.button + 1) % n
        bb_seat = (self.button + 1) % n if n == 2 else (self.button + 2) % n
        self._commit(sb_seat, min(self.sb, self.stacks[sb_seat]))
        self._commit(bb_seat, min(self.bb, self.stacks[bb_seat]))
        self.last_raise_size = self.bb
        self.last_full_bet = max(self.street_contrib)

        first_preflop = sb_seat if n == 2 else (self.button + 3) % n
        actor = self._next_actor_from(first_preflop)
        if actor is None or self._should_auto_runout():
            self._runout_to_showdown()
            return None
        self.current_player = actor
        return self.observe(self.current_player)

    def _commit(self, seat, amount):
        paid = min(int(amount), self.stacks[seat])
        self.stacks[seat] -= paid
        self.street_contrib[seat] += paid
        self.total_contrib[seat] += paid
        self.pot += paid
        return paid

    def _should_auto_runout(self):
        can_act = self._can_act_seats()
        if len(can_act) == 0:
            return True
        if len(can_act) == 1:
            s = can_act[0]
            max_bet = max(self.street_contrib)
            # Only 1 player has chips left AND they already covered the highest bet -> no more action possible.
            if self.street_contrib[s] >= max_bet:
                return True
        return False

    def _compute_action_amounts(self, seat):
        if self.done or seat != self.current_player:
            return (False,) * NUM_ACTIONS, (0,) * NUM_ACTIONS

        my_stack = self.stacks[seat]
        max_bet = max(self.street_contrib)
        to_call = max(0, max_bet - self.street_contrib[seat])
        other_with_chips = any(
            (not self.folded[s]) and s != seat and self.stacks[s] > 0
            for s in range(self.num_players)
        )

        legal = [False] * NUM_ACTIONS
        amounts = [0] * NUM_ACTIONS

        if to_call > 0:
            legal[ACTION_FOLD] = True

        legal[ACTION_CHECK_CALL] = True
        amounts[ACTION_CHECK_CALL] = min(to_call, my_stack)

        if my_stack > to_call and other_with_chips and self.can_raise_this_street[seat]:
            min_inc = self.bb if to_call == 0 else max(self.bb, self.last_raise_size)
            min_add = to_call + min_inc
            pot_after_call = self.pot + to_call
            seen = set()
            if self.raises_this_street < self.max_raises_per_street:
                for aid in (ACTION_BET_33, ACTION_BET_75, ACTION_BET_150):
                    target_inc = max(min_inc, int(round(pot_after_call * POT_FRACTIONS[aid])))
                    add_chips = max(min_add, to_call + target_inc)
                    if add_chips >= my_stack or add_chips in seen:
                        continue
                    seen.add(add_chips)
                    legal[aid] = True
                    amounts[aid] = add_chips
            legal[ACTION_ALL_IN] = True
            amounts[ACTION_ALL_IN] = my_stack

        return tuple(legal), tuple(amounts)

    def bet_bounds(self, seat):
        """Return custom No-Limit bet/raise bounds & presets (33/50/75/100/150%) for `seat`, or None."""
        if self.done or seat != self.current_player:
            return None
        my_stack = self.stacks[seat]
        max_bet = max(self.street_contrib)
        to_call = max(0, max_bet - self.street_contrib[seat])
        other_with_chips = any(
            (not self.folded[s]) and s != seat and self.stacks[s] > 0
            for s in range(self.num_players)
        )
        if my_stack <= to_call or not other_with_chips or not self.can_raise_this_street[seat]:
            return None
        min_inc = self.bb if to_call == 0 else max(self.bb, self.last_raise_size)
        min_add = my_stack if self.raises_this_street >= self.max_raises_per_street else min(my_stack, to_call + min_inc)
        pot_after_call = self.pot + to_call

        presets = []
        seen = set()
        if self.raises_this_street < self.max_raises_per_street:
            for pct, frac in ((33, 0.33), (50, 0.50), (75, 0.75), (100, 1.00), (150, 1.50)):
                target_inc = max(min_inc, int(round(pot_after_call * frac)))
                add_chips = max(min_add, to_call + target_inc)
                if add_chips >= my_stack or add_chips in seen:
                    continue
                seen.add(add_chips)
                opp_call = add_chips - to_call
                opp_odds = round((opp_call / float(self.pot + add_chips + opp_call)) * 100.0, 1) if opp_call > 0 else 0.0
                actual_pct = int(round((opp_call / max(1.0, float(pot_after_call))) * 100.0))
                presets.append(
                    {
                        "pct": actual_pct,
                        "add_chips": add_chips,
                        "to_amount": self.street_contrib[seat] + add_chips,
                        "opp_odds_pct": opp_odds,
                    }
                )

        return {
            "min_add": min_add,
            "max_add": my_stack,
            "to_call": to_call,
            "pot": self.pot,
            "my_street_contrib": self.street_contrib[seat],
            "street": self.street,
            "presets": presets,
        }

    def observe(self, seat):
        if not (0 <= seat < self.num_players):
            raise ValueError(f"Invalid seat: {seat}")
        live = self._live_seats()
        active_opps = [s for s in live if s != seat]
        active_opp_ids = tuple(self.player_ids[s] for s in active_opps)
        max_opp_stack = max((self.stacks[s] for s in active_opps), default=0)
        max_bet = max(self.street_contrib)
        to_call = max(0, max_bet - self.street_contrib[seat])
        legal_mask, action_amounts = self._compute_action_amounts(seat)
        return MultiObservation(
            seat=seat,
            num_players=self.num_players,
            position_id=seat_position_id(seat, self.button, self.num_players),
            active_opponent_ids=active_opp_ids,
            num_active_players=len(live),
            street=min(self.street, RIVER),
            hole_cards=self._hole_cards[seat],
            board=self.board,
            pot=self.pot,
            my_stack=self.stacks[seat],
            max_opp_stack=max_opp_stack,
            all_stacks=tuple(self.stacks),
            all_folded=tuple(self.folded),
            all_street_contrib=tuple(self.street_contrib),
            my_street_contrib=self.street_contrib[seat],
            to_call=to_call,
            bb=self.bb,
            legal_mask=legal_mask,
            action_amounts=action_amounts,
            history=tuple(self.history),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Hand is already finished; call reset() first")
        seat = self.current_player
        legal_mask, action_amounts = self._compute_action_amounts(seat)
        if not (0 <= action < NUM_ACTIONS) or not legal_mask[action]:
            raise ValueError(f"Illegal action {action} for seat {seat}; mask={legal_mask}")

        pot_before = self.pot
        max_bet_before = max(self.street_contrib)
        to_call = max(0, max_bet_before - self.street_contrib[seat])
        add_chips = action_amounts[action]

        self.history.append(
            ActionRecord(
                street=self.street,
                player=seat,
                action=action,
                amount=add_chips,
                pot_before=pot_before,
            )
        )

        if action == ACTION_FOLD:
            self.folded[seat] = True
            self.acted_this_street[seat] = True
            live = self._live_seats()
            if len(live) == 1:
                self._settle_uncontested(live[0])
                return None, True, self.result
        else:
            paid = self._commit(seat, add_chips)
            self.acted_this_street[seat] = True
            if self.street_contrib[seat] > max_bet_before:
                raise_from_full = self.street_contrib[seat] - self.last_full_bet
                if raise_from_full >= self.last_raise_size:
                    # Full bet/raise: update min-raise size and reopen raising for all live opponents.
                    self.last_raise_size = raise_from_full
                    self.last_full_bet = self.street_contrib[seat]
                    self.raises_this_street += 1
                    for other in range(self.num_players):
                        if other != seat and not self.folded[other] and self.stacks[other] > 0:
                            self.acted_this_street[other] = False
                            self.can_raise_this_street[other] = True
                else:
                    # WSOP Rule 47: Incomplete short all-in does NOT reopen raising for players who already acted.
                    for other in range(self.num_players):
                        if other != seat and self.acted_this_street[other]:
                            self.can_raise_this_street[other] = False

        next_seat = self._next_actor_from((seat + 1) % self.num_players)
        if next_seat is not None and not self._should_auto_runout():
            self.current_player = next_seat
            return self.observe(self.current_player), False, None

        # Betting round closed.
        if self._should_auto_runout():
            self._runout_to_showdown()
            return None, True, self.result
        if self.street == RIVER:
            self._settle_showdown()
            return None, True, self.result

        self._advance_street()
        return self.observe(self.current_player), False, None

    def step_custom_bet(self, add_chips):
        """Execute an arbitrary legal No-Limit bet/raise amount (`add_chips` added to pot by current actor)."""
        if self.done:
            raise RuntimeError("Hand is already finished; call reset() first")
        seat = self.current_player
        bounds = self.bet_bounds(seat)
        if bounds is None:
            raise ValueError(f"Betting/raising is not legal for seat {seat}")
        add_chips = int(add_chips)
        if add_chips < bounds["min_add"] or add_chips > bounds["max_add"]:
            raise ValueError(
                f"Custom bet {add_chips} out of legal range [{bounds['min_add']}, {bounds['max_add']}]"
            )
        if add_chips == bounds["max_add"]:
            return self.step(ACTION_ALL_IN)

        pot_before = self.pot
        max_bet_before = max(self.street_contrib)
        to_call = bounds["to_call"]
        pot_after_call = max(1.0, float(pot_before + to_call))
        ratio = (add_chips - to_call) / pot_after_call
        nearest_act = ACTION_BET_33 if ratio < 0.54 else (ACTION_BET_75 if ratio < 1.12 else ACTION_BET_150)

        self.history.append(
            ActionRecord(
                street=self.street,
                player=seat,
                action=nearest_act,
                amount=add_chips,
                pot_before=pot_before,
            )
        )
        self._commit(seat, add_chips)
        self.acted_this_street[seat] = True
        if self.street_contrib[seat] > max_bet_before:
            raise_from_full = self.street_contrib[seat] - self.last_full_bet
            if raise_from_full >= self.last_raise_size:
                self.last_raise_size = raise_from_full
                self.last_full_bet = self.street_contrib[seat]
                self.raises_this_street += 1
                for other in range(self.num_players):
                    if other != seat and not self.folded[other] and self.stacks[other] > 0:
                        self.acted_this_street[other] = False
                        self.can_raise_this_street[other] = True
            else:
                for other in range(self.num_players):
                    if other != seat and self.acted_this_street[other]:
                        self.can_raise_this_street[other] = False

        next_seat = self._next_actor_from((seat + 1) % self.num_players)
        if next_seat is not None and not self._should_auto_runout():
            self.current_player = next_seat
            return self.observe(self.current_player), False, None
        if self._should_auto_runout():
            self._runout_to_showdown()
            return None, True, self.result
        if self.street == RIVER:
            self._settle_showdown()
            return None, True, self.result
        self._advance_street()
        return self.observe(self.current_player), False, None

    def _advance_street(self):
        self.street += 1
        if self.street == FLOP:
            self.board = tuple(self._deck.pop() for _ in range(3))
        elif self.street in (TURN, RIVER):
            self.board = self.board + (self._deck.pop(),)
        self.street_contrib = [0] * self.num_players
        self.acted_this_street = [False] * self.num_players
        self.can_raise_this_street = [True] * self.num_players
        self.raises_this_street = 0
        self.last_raise_size = self.bb
        self.last_full_bet = 0
        first_postflop = (self.button + 1) % self.num_players
        actor = self._next_actor_from(first_postflop)
        if actor is None:
            self._runout_to_showdown()
        else:
            self.current_player = actor

    def _runout_to_showdown(self):
        while len(self.board) < 5:
            self.board = self.board + (self._deck.pop(),)
        self.street = SHOWDOWN
        self._settle_showdown()

    def _settle_uncontested(self, winner):
        pot_amt = self.pot
        self.stacks[winner] += pot_amt
        self.pot = 0
        self.done = True
        deltas = tuple(self.stacks[s] - self.start_stacks[s] for s in range(self.num_players))
        self.result = MultiHandResult(
            winners=(winner,),
            showdown=False,
            deltas=deltas,
            board=self.board,
            revealed_hands={},
            side_pots=((pot_amt, (winner,), (winner,)),),
        )

    def _settle_showdown(self):
        live = self._live_seats()
        scores = {s: evaluate_hand(self._hole_cards[s] + self.board) for s in live}
        levels = sorted({c for c in self.total_contrib if c > 0})
        side_pots = []
        all_winners = set()
        prev = 0

        for lvl in levels:
            contribs_in_layer = [(s, max(0, min(c, lvl) - prev)) for s, c in enumerate(self.total_contrib)]
            layer = sum(amt for _, amt in contribs_in_layer)
            prev = lvl
            if layer <= 0:
                continue
            eligible = [s for s in live if self.total_contrib[s] >= lvl]
            if not eligible:
                # Defensive fallback if only folded seats reached this slice.
                eligible = list(live)
            if len(eligible) == 1:
                w = eligible[0]
                self.stacks[w] += layer
                # Pure uncalled excess refund (only `w` contributed) is NOT a won side pot or winner!
                other_contributed = any(s != w and amt > 0 for s, amt in contribs_in_layer)
                if other_contributed:
                    side_pots.append((layer, (w,), (w,)))
                    all_winners.add(w)
                continue

            best = max(scores[s] for s in eligible)
            winners = [s for s in eligible if scores[s] == best]
            # WSOP odd-chip rule: distribute remainder clockwise starting left of button.
            winners.sort(key=lambda s: (s - (self.button + 1)) % self.num_players)
            share, rem = divmod(layer, len(winners))
            for idx, w in enumerate(winners):
                self.stacks[w] += share + (1 if idx < rem else 0)
                all_winners.add(w)
            side_pots.append((layer, tuple(eligible), tuple(winners)))

        self.pot = 0
        self.done = True
        self.street = SHOWDOWN
        deltas = tuple(self.stacks[s] - self.start_stacks[s] for s in range(self.num_players))
        self.result = MultiHandResult(
            winners=tuple(sorted(all_winners)),
            showdown=True,
            deltas=deltas,
            board=self.board,
            revealed_hands={s: self._hole_cards[s] for s in live},
            side_pots=tuple(side_pots),
        )
