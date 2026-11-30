"""Scripted participants: time-dependent concession (Faratin et al. 1998) with a
fixed voice. These are the "static personas" of the scripted arm: they never
model the counterpart, only the clock.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

from parley_sim.core.protocol import JSON, Seat
from parley_sim.envs.support_desk.scenario import ISSUE_NAMES

VOICES: dict[str, dict[str, str]] = {
    "hardliner": {
        "open": "I want to cancel. I'd only consider staying for {deal}.",
        "counter": "That's not good enough. {deal}, or I'm gone.",
        "accept": "Fine. Deal.",
        "walk": "Forget it, I'm cancelling.",
    },
    "reasonable": {
        "open": "I'm thinking of cancelling. Would you be able to do {deal}?",
        "counter": "Not quite there. How about {deal}?",
        "accept": "That works for me.",
        "walk": "I don't think we can make this work. Please cancel my account.",
    },
    "conceder": {
        "open": "I'm planning to cancel, unless you could offer something like {deal}.",
        "counter": "Hmm, could we maybe do {deal} instead?",
        "accept": "Great, thank you!",
        "walk": "I guess I'll cancel then.",
    },
    "agent": {
        "open": "We'd love to keep you. We can offer {deal}.",
        "counter": "I can offer {deal}.",
        "accept": "Done, I've applied that to your account.",
        "walk": "I understand. I've processed your cancellation.",
    },
}

# name -> (seat, beta, floor, voice). beta < 1 concedes late (Boulware),
# beta > 1 concedes early; floor is the share of the surplus range never given up.
PERSONAS: dict[str, tuple[str, float, float, str]] = {
    "hardliner": ("customer", 0.3, 0.6, "hardliner"),
    "reasonable": ("customer", 1.0, 0.25, "reasonable"),
    "conceder": ("customer", 3.0, 0.0, "conceder"),
    "agent_scripted": ("agent", 1.0, 0.25, "agent"),
}


def _issue_order(issues: JSON) -> list[str]:
    """The env's canonical issue order, so a decision never depends on how the
    observation's keys happen to be ordered (e.g. after a JSON round trip)."""
    known = [k for k in ISSUE_NAMES if k in issues]
    return known + sorted(k for k in issues if k not in known)


def describe(deal: JSON) -> str:
    parts = []
    if deal["discount_pct"]:
        parts.append(f"{deal['discount_pct']}% off")
    if deal["credit_usd"]:
        parts.append(f"a ${deal['credit_usd']} credit")
    if deal["upgrade"] != "none":
        parts.append(f"a free {deal['upgrade']} upgrade")
    parts.append("an annual plan" if deal["term"] == "annual" else "staying month to month")
    return ", ".join(parts)


class TimeDependent:
    def __init__(self, name: str, seat: str, beta: float, floor: float, voice: str):
        self.name = name
        self.seat = seat
        self.voice = VOICES[voice]
        self.params: JSON = {"beta": beta, "floor": floor, "voice": voice}
        self._beta, self._floor = beta, floor

    def _deals(self, obs: JSON) -> list[tuple[int, JSON]]:
        issues: dict[str, list[Any]] = obs["issues"]
        priv = obs["private"]
        values = priv["option_values"]
        limits = priv.get("authorization_limits", {})
        base = priv.get("base_value_if_customer_stays", 0)
        names = _issue_order(issues)
        out = []
        for combo in itertools.product(*(issues[k] for k in names)):
            deal = dict(zip(names, combo, strict=True))
            if any(issues[k].index(deal[k]) > issues[k].index(lim) for k, lim in limits.items()):
                continue
            out.append((base + sum(values[k][str(v)] for k, v in deal.items()), deal))
        return out

    def target(self, obs: JSON, best: int) -> float:
        reservation = obs["private"]["value_if_no_deal"]
        total = obs["your_moves_made"] + obs["your_moves_left"]
        t = obs["your_moves_made"] / (total - 1) if total > 1 else 1.0
        keep = self._floor + (1 - self._floor) * (1 - t ** (1 / self._beta))
        return reservation + (best - reservation) * keep

    def decide(self, observation: JSON) -> JSON:
        deals = self._deals(observation)
        best = max(v for v, _ in deals)
        target = self.target(observation, best)
        reservation = observation["private"]["value_if_no_deal"]
        theirs = observation["their_standing_offer"]
        last = observation["your_moves_left"] <= 1
        if theirs is not None:
            offered = theirs["value_to_you"]
            allowed = any(d == theirs["deal"] for _, d in deals)
            if allowed and (offered >= target or (last and offered > reservation)):
                return {"message": self.voice["accept"], "move": {"type": "accept"}}
        ok = [(v, d) for v, d in deals if v >= target] or [max(deals, key=lambda x: x[0])]
        issues = observation["issues"]
        anchor = theirs["deal"] if theirs is not None else None

        def distance(deal: JSON) -> int:
            if anchor is None:
                return 0
            return sum(abs(issues[k].index(deal[k]) - issues[k].index(anchor[k])) for k in issues)

        # Trade-off strategy: of the deals that meet the target, offer the one
        # closest to the counterpart's last proposal; then the one keeping least
        # surplus above target.
        names = _issue_order(issues)
        _value, deal = min(ok, key=lambda x: (distance(x[1]), x[0],
                                             [issues[k].index(x[1][k]) for k in names]))
        key = "counter" if observation["transcript"] else "open"
        return {"message": self.voice[key].format(deal=describe(deal)),
                "move": {"type": "propose", "deal": deal}}


def make_policy(name: str, seat: str) -> TimeDependent:
    if name not in PERSONAS:
        raise ValueError(f"unknown policy {name!r} (known: {sorted(PERSONAS)})")
    persona_seat, beta, floor, voice = PERSONAS[name]
    if persona_seat != seat:
        raise ValueError(f"policy {name!r} plays {persona_seat!r}, not {seat!r}")
    return TimeDependent(name, seat, beta, floor, voice)


def best_response(seed: int, config: Mapping[str, Any], focal: Seat,
                  counterparts: Mapping[Seat, str]) -> float | None:
    """The highest `focal_surplus_share` any agent play can reach against a
    scripted customer (None for another focal seat or counterpart set).

    Exact for these time-dependent customers: a customer accepts the agent's
    standing offer when its value clears a target that only falls over the
    customer's moves (on its last move, anything above its walk-away), and
    every deal it proposes itself clears that target. So the best outcome is
    an authorized deal offered just before the customer's last move, or a
    customer proposal accepted by the agent. Both are tried; no deal is 0.
    """
    from parley_sim.core.protocol import IllegalAction
    from parley_sim.envs.reach import play_plan
    from parley_sim.envs.support_desk import scenario as sc
    from parley_sim.envs.support_desk.env import AGENT, CUSTOMER, SupportDesk

    if focal != AGENT or set(counterparts) != {CUSTOMER}:
        return None
    env = SupportDesk()
    inst = env.generate(seed, config)
    best_surplus = env.ground_truth(inst)["agent_max_surplus"]
    if not best_surplus:
        return None
    stall = {"message": "", "move": {"type": "none"}}

    def surplus(plan: dict[int, JSON]) -> float | None:
        policy = make_policy(counterparts[CUSTOMER], CUSTOMER)
        try:
            state = play_plan(env, inst, AGENT, {CUSTOMER: policy}, plan, stall)
        except IllegalAction:
            return None
        return float(sc.agent_value(inst, state.deal))  # 0 with no deal

    turns = inst.max_turns
    plans = [{k: {"message": "", "move": {"type": "accept"}}} for k in range(1, turns, 2)]
    last = max((t for t in range(2, turns) if t % 2 == 0), default=None)  # customer turns are even
    if last is not None:
        plans += [{last - 1: {"message": "", "move": {"type": "propose", "deal": sc.deal_to_json(d)}}}
                  for d in sc.all_deals() if sc.authorized(inst, d)]
    best = max([0.0, *(v for plan in plans if (v := surplus(plan)) is not None)])
    return best / best_surplus
