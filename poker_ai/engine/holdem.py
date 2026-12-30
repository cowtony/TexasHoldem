"""Heads-Up No-Limit Texas Hold'em simulator with strict Observation isolation.

Rules implemented (standard Heads-Up NLHE):
  - Button (seat `button`) posts Small Blind (`sb`) and acts FIRST preflop.
  - Non-button posts Big Blind (`bb`) and acts FIRST on Flop/Turn/River.
  - 6 discrete pot-relative actions:
      0: FOLD          (illegal when to_call == 0)
      1: CHECK / CALL
      2: BET / RAISE ~33% pot
      3: BET / RAISE ~75% pot
      4: BET / RAISE ~150% pot
      5: ALL-IN
  - Exact chip conservation, uncalled all-in excess refunds, automatic runout
    when a player is all-in, and split pots on exact hand ties.
"""

from dataclasses import dataclass
import random

from poker_ai.engine.cards import evaluate_hand


PREFLOP = 0
FLOP = 1
TURN = 2
RIVER = 3
SHOWDOWN = 4

STREET_NAMES = ("Preflop", "Flop", "Turn", "River", "Showdown")

ACTION_FOLD = 0
ACTION_CHECK_CALL = 1
ACTION_BET_33 = 2
ACTION_BET_75 = 3
ACTION_BET_150 = 4
ACTION_ALL_IN = 5
NUM_ACTIONS = 6

ACTION_NAMES = (
    "Fold",
    "Check/Call",
    "Bet 33%",
    "Bet 75%",
    "Bet 150%",
    "All-in",
)

POT_FRACTIONS = {
    ACTION_BET_33: 0.33,
    ACTION_BET_75: 0.75,
    ACTION_BET_150: 1.50,
}


@dataclass(frozen=True)
class ActionRecord:
    street: int
    player: int
    action: int
    amount: int
    pot_before: int


@dataclass(frozen=True)
class Observation:
    """Strictly player-local view of the table. Contains zero hidden opponent info."""

    player: int
    opponent_id: int
    is_button: bool
    street: int
    hole_cards: tuple
    board: tuple
    pot: int
    my_stack: int
    opp_stack: int
    my_street_contrib: int
    opp_street_contrib: int
    to_call: int
    bb: int
    legal_mask: tuple
    action_amounts: tuple
    history: tuple


@dataclass(frozen=True)
class HandResult:
    """Terminal hand summary."""

    winner: int  # 0, 1, or -1 for split pot
    showdown: bool
    deltas: tuple  # (p0_chip_delta, p1_chip_delta), sums to 0
    board: tuple
    revealed_hands: dict  # {player: (c1, c2)} only populated on showdown


class HeadsUpHoldemEnv:
    """Deterministic-seedable Heads-Up No-Limit Texas Hold'em environment."""

    def __init__(
        self,
        starting_stack=200,
        sb=1,
        bb=2,
        max_raises_per_street=4,
        seed=None,
    ):
        if starting_stack <= bb or sb <= 0 or bb <= sb:
            raise ValueError("Require 0 < sb < bb < starting_stack")
        self.default_stack = int(starting_stack)
        self.sb = int(sb)
        self.bb = int(bb)
        self.max_raises_per_street = int(max_raises_per_street)
        self.rng = random.Random(seed)

        self.button = 0
        self.player_ids = (0, 1)
        self.done = True
        self.result = None
        self._reset_fields()

    def _reset_fields(self):
        self._deck = []
        self._hole_cards = ((), ())
        self.board = ()
        self.street = PREFLOP
        self.start_stacks = [self.default_stack, self.default_stack]
        self.stacks = [self.default_stack, self.default_stack]
        self.total_contrib = [0, 0]
        self.street_contrib = [0, 0]
        self.pot = 0
        self.current_player = 0
        self.acted_this_street = [False, False]
        self.raises_this_street = 0
        self.last_raise_size = self.bb
        self.history = []

    def reset(self, button=None, stacks=None, player_ids=(0, 1), deck=None):
        """Deal a fresh hand and return the initial Observation for current_player."""
        self._reset_fields()
        self.done = False
        self.result = None
        self.player_ids = (int(player_ids[0]), int(player_ids[1]))
        self.button = self.rng.randrange(2) if button is None else int(button) % 2

        if stacks is not None:
            s0, s1 = int(stacks[0]), int(stacks[1])
            if s0 <= 0 or s1 <= 0:
                raise ValueError(f"Both stacks must be positive, got {stacks!r}")
            self.start_stacks = [s0, s1]
            self.stacks = [s0, s1]

        if deck is not None:
            if len(deck) != 52 or len(set(deck)) != 52:
                raise ValueError("Custom deck must contain all 52 distinct cards")
            self._deck = list(deck)
        else:
            self._deck = list(range(52))
            self.rng.shuffle(self._deck)

        c0 = (self._deck.pop(), self._deck.pop())
        c1 = (self._deck.pop(), self._deck.pop())
        self._hole_cards = (c0, c1)

        sb_seat = self.button
        bb_seat = 1 - self.button
        self._commit(sb_seat, min(self.sb, self.stacks[sb_seat]))
        self._commit(bb_seat, min(self.bb, self.stacks[bb_seat]))
        self.last_raise_size = self.bb
        self.current_player = sb_seat

        # If posting blinds already put one player all-in with no action left to take.
        if self.stacks[sb_seat] == 0 and self.street_contrib[sb_seat] <= self.street_contrib[bb_seat]:
            self._runout_to_showdown()
            return None
        if self.stacks[bb_seat] == 0 and self.street_contrib[sb_seat] >= self.street_contrib[bb_seat]:
            self._runout_to_showdown()
            return None

        return self.observe(self.current_player)

    def _commit(self, seat, amount):
        paid = min(int(amount), self.stacks[seat])
        self.stacks[seat] -= paid
        self.street_contrib[seat] += paid
        self.total_contrib[seat] += paid
        self.pot += paid
        return paid

    def _compute_action_amounts(self, seat):
        """Return (legal_mask, action_amounts) for `seat` at the current decision point."""
        if self.done or seat != self.current_player:
            return (False,) * NUM_ACTIONS, (0,) * NUM_ACTIONS

        opp = 1 - seat
        my_stack = self.stacks[seat]
        opp_stack = self.stacks[opp]
        to_call = max(0, self.street_contrib[opp] - self.street_contrib[seat])

        legal = [False] * NUM_ACTIONS
        amounts = [0] * NUM_ACTIONS

        # Never allow folding when checking is free.
        if to_call > 0:
            legal[ACTION_FOLD] = True

        # Check (amount 0) or Call (up to my_stack).
        legal[ACTION_CHECK_CALL] = True
        amounts[ACTION_CHECK_CALL] = min(to_call, my_stack)

        # Betting / raising is only meaningful if both players still have chips beyond calling.
        can_raise = my_stack > to_call and opp_stack > 0
        if can_raise:
            min_inc = self.bb if to_call == 0 else max(self.bb, self.last_raise_size)
            min_add = to_call + min_inc
            # Maximum effective addition we can ever get called for is limited by opp_stack + to_call,
            # but in NLHE you may shove your whole stack (excess refunded on showdown).
            pot_after_call = self.pot + to_call

            seen_raise_amounts = set()
            if self.raises_this_street < self.max_raises_per_street:
                for action_id in (ACTION_BET_33, ACTION_BET_75, ACTION_BET_150):
                    frac = POT_FRACTIONS[action_id]
                    target_inc = max(min_inc, int(round(pot_after_call * frac)))
                    add_chips = to_call + target_inc
                    # If this bucket reaches or exceeds all-in, fold it into ACTION_ALL_IN.
                    if add_chips >= my_stack:
                        continue
                    if add_chips < min_add:
                        add_chips = min_add
                    if add_chips >= my_stack or add_chips in seen_raise_amounts:
                        continue
                    seen_raise_amounts.add(add_chips)
                    legal[action_id] = True
                    amounts[action_id] = add_chips

            legal[ACTION_ALL_IN] = True
            amounts[ACTION_ALL_IN] = my_stack

        return tuple(legal), tuple(amounts)

    def observe(self, seat):
        """Build a strictly local Observation for `seat` with no opponent private data."""
        if seat not in (0, 1):
            raise ValueError(f"Invalid seat: {seat}")
        opp = 1 - seat
        legal_mask, action_amounts = self._compute_action_amounts(seat)
        to_call = max(0, self.street_contrib[opp] - self.street_contrib[seat])
        return Observation(
            player=seat,
            opponent_id=self.player_ids[opp],
            is_button=(seat == self.button),
            street=min(self.street, RIVER),
            hole_cards=self._hole_cards[seat],
            board=self.board,
            pot=self.pot,
            my_stack=self.stacks[seat],
            opp_stack=self.stacks[opp],
            my_street_contrib=self.street_contrib[seat],
            opp_street_contrib=self.street_contrib[opp],
            to_call=to_call,
            bb=self.bb,
            legal_mask=legal_mask,
            action_amounts=action_amounts,
            history=tuple(self.history),
        )

    def step(self, action):
        """Apply `action` for `current_player`. Returns (next_obs_or_None, done, result_or_None)."""
        if self.done:
            raise RuntimeError("Hand is already finished; call reset() first")
        seat = self.current_player
        opp = 1 - seat
        legal_mask, action_amounts = self._compute_action_amounts(seat)
        if not (0 <= action < NUM_ACTIONS) or not legal_mask[action]:
            raise ValueError(f"Illegal action {action} for seat {seat}; legal_mask={legal_mask}")

        pot_before = self.pot
        to_call = max(0, self.street_contrib[opp] - self.street_contrib[seat])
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
            self._settle_fold(winner=opp)
            return None, True, self.result

        paid = self._commit(seat, add_chips)
        if paid > to_call:
            raise_inc = paid - to_call
            if raise_inc >= self.last_raise_size:
                self.last_raise_size = raise_inc
            self.raises_this_street += 1
            self.acted_this_street[seat] = True
            self.acted_this_street[opp] = False
        else:
            self.acted_this_street[seat] = True

        # Check whether the betting round is closed.
        both_acted = self.acted_this_street[0] and self.acted_this_street[1]
        contrib_equal = self.street_contrib[0] == self.street_contrib[1]
        someone_all_in = self.stacks[0] == 0 or self.stacks[1] == 0

        if both_acted and (contrib_equal or someone_all_in):
            if someone_all_in:
                self._runout_to_showdown()
                return None, True, self.result
            if self.street == RIVER:
                self._settle_showdown()
                return None, True, self.result
            self._advance_street()
            return self.observe(self.current_player), False, None

        # Otherwise hand turn to opponent.
        self.current_player = opp
        return self.observe(self.current_player), False, None

    def _advance_street(self):
        self.street += 1
        if self.street == FLOP:
            self.board = tuple(self._deck.pop() for _ in range(3))
        elif self.street in (TURN, RIVER):
            self.board = self.board + (self._deck.pop(),)
        self.street_contrib = [0, 0]
        self.acted_this_street = [False, False]
        self.raises_this_street = 0
        self.last_raise_size = self.bb
        # Postflop in Heads-Up: non-button (BB) acts first.
        self.current_player = 1 - self.button

    def _runout_to_showdown(self):
        while len(self.board) < 5:
            self.board = self.board + (self._deck.pop(),)
        self.street = SHOWDOWN
        self._settle_showdown()

    def _settle_fold(self, winner):
        self.stacks[winner] += self.pot
        self.pot = 0
        self.done = True
        deltas = (
            self.stacks[0] - self.start_stacks[0],
            self.stacks[1] - self.start_stacks[1],
        )
        self.result = HandResult(
            winner=winner,
            showdown=False,
            deltas=deltas,
            board=self.board,
            revealed_hands={},
        )

    def _settle_showdown(self):
        # Refund any uncalled excess from unequal all-in first; contested pot is always 2 * matched.
        matched = min(self.total_contrib[0], self.total_contrib[1])
        for seat in (0, 1):
            excess = self.total_contrib[seat] - matched
            if excess > 0:
                self.stacks[seat] += excess
        contested = 2 * matched

        score0 = evaluate_hand(self._hole_cards[0] + self.board)
        score1 = evaluate_hand(self._hole_cards[1] + self.board)
        if score0 > score1:
            winner = 0
            self.stacks[0] += contested
        elif score1 > score0:
            winner = 1
            self.stacks[1] += contested
        else:
            winner = -1
            self.stacks[0] += matched
            self.stacks[1] += matched

        self.pot = 0
        self.done = True
        self.street = SHOWDOWN
        deltas = (
            self.stacks[0] - self.start_stacks[0],
            self.stacks[1] - self.start_stacks[1],
        )
        self.result = HandResult(
            winner=winner,
            showdown=True,
            deltas=deltas,
            board=self.board,
            revealed_hands={0: self._hole_cards[0], 1: self._hole_cards[1]},
        )
