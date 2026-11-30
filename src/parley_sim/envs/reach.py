"""Replaying a fixed focal plan against scripted counterparts, for the
environments' `best_response` ceilings (see `EnvEntry.best_response`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from parley_sim.core.protocol import JSON, Environment, Policy, Seat


def play_plan(env: Environment, instance: Any, focal: Seat, policies: Mapping[Seat, Policy],
              plan: Mapping[int, JSON], stall: JSON) -> Any:
    """The final state when the focal seat plays `plan` (turn -> action) and
    `stall` on every other turn, and each other seat plays its policy.
    Raises IllegalAction if a planned move is illegal when it is played."""
    state = env.initial_state(instance)
    while (seat := env.to_act(state)) is not None:
        if seat == focal:
            action = plan.get(env.turn(state), stall)
        else:
            action = policies[seat].decide(env.observe(state, seat))
        state, _ = env.apply(state, seat, action)
    return state
