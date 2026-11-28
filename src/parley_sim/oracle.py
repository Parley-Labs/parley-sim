"""A reference player for episodes against scripted counterparts.

Scripted counterparts are deterministic, so an episode is a pure function of
the focal seat's moves. `best_plan` searches the focal seat's move sequences by
replaying the episode, and returns the best one it finds for a reward metric.

The search is generic: candidate moves are enumerated from the environment's
action schema (every finite combination of its enums and consts), and plans are
built from a "stall" move. It tries every plan that makes one candidate move at
one turn and stalls otherwise, then improves the best of them one turn at a
time until nothing improves. It is not guaranteed optimal for every
environment; `Plan.value` is what the plan scores, checked by replay.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from parley_sim.core.protocol import JSON, IllegalAction, Seat
from parley_sim.envs import EnvEntry
from parley_sim.runtime.episode import Episode, EpisodeComplete, EpisodeSpec

MAX_CANDIDATES = 5000
MESSAGE = "OK."
_STALL = ("none", "pass", "wait", "noop")


class NoOracle(ValueError):
    """The episode can't be planned: a counterpart is not scripted, or the
    action schema has no finite set of moves."""


@dataclass(frozen=True)
class Plan:
    actions: tuple[JSON, ...]  # the focal seat's actions, in turn order
    value: float  # the reward metric this plan scores
    sims: int  # episodes replayed to find it


def enumerate_actions(schema: JSON, limit: int = MAX_CANDIDATES) -> list[JSON]:
    """Every value of a schema built from objects, enums, consts and strings
    (strings take a fixed message). Optional properties are tried both present
    and absent. Raises NoOracle when the set is unbounded or above `limit`."""

    def values(s: JSON) -> list[Any]:
        if "const" in s:
            return [s["const"]]
        if "enum" in s:
            return list(s["enum"])
        for key in ("anyOf", "oneOf"):
            if key in s:
                return [v for sub in s[key] for v in values(sub)]
        kind = s.get("type")
        if kind == "string":
            return [MESSAGE]
        if kind == "boolean":
            return [False, True]
        if kind == "null":
            return [None]
        if kind == "object":
            props: Mapping[str, JSON] = s.get("properties", {})
            required = set(s.get("required", []))
            choices = []
            for name, sub in props.items():
                opts: list[Any] = values(sub)
                choices.append([(name, v) for v in opts] + ([] if name in required else [None]))
            out = []
            for combo in itertools.product(*choices):
                out.append({k: v for pair in combo if pair is not None for k, v in [pair]})
                if len(out) > limit:
                    raise NoOracle(f"more than {limit} candidate actions")
            return out
        raise NoOracle(f"no finite set of values for schema {json.dumps(s)[:200]}")

    out = values(schema)
    if len(out) > limit:
        raise NoOracle(f"more than {limit} candidate actions")
    return out


def _stall(candidates: list[JSON]) -> JSON:
    """A move that changes nothing, if the schema has one."""
    def kind(a: JSON) -> Any:
        move = a.get("move") if isinstance(a.get("move"), dict) else a
        return move.get("type") if isinstance(move, dict) else None
    plain = [a for a in candidates if kind(a) in _STALL]
    # The fewest fields: `{"type": "none"}`, not `{"type": "none", "slot": ...}`.
    return min(plain, key=lambda a: len(json.dumps(a))) if plain else candidates[0]


class _Scripted:
    name = "oracle"

    def __init__(self, plan: list[JSON], stall: JSON):
        self.plan, self.stall, self.i = plan, stall, 0
        self.params: JSON = {}

    def decide(self, observation: JSON) -> JSON:
        action = self.plan[self.i] if self.i < len(self.plan) else self.stall
        self.i += 1
        return action


def best_plan(entry: EnvEntry, *, seed: int, config: Mapping[str, Any], focal: Seat,
              counterparts: Mapping[Seat, str], metric: str,
              max_turns: int = 50) -> Plan:
    """The best plan found for the focal seat. `counterparts` maps each other
    seat to its scripted policy name."""
    env = entry.env()
    candidates = enumerate_actions(entry.text().action_schema)
    stall = _stall(candidates)
    sims = 0

    def play(plan: list[JSON]) -> tuple[float, int]:
        nonlocal sims
        sims += 1
        me = _Scripted(plan, stall)
        policies: dict[Seat, Any] = {s: entry.make_policy(name, s) for s, name in counterparts.items()}
        policies[focal] = me
        seats = {s: f"policy:{p.name}" for s, p in policies.items()}
        episode = Episode(env, EpisodeSpec(seed=seed, seats=seats, config=dict(config),
                                           focal_seat=focal), policies)
        try:
            event = episode.advance()
        except IllegalAction:  # a move this seat can't make here: not a plan
            return float("-inf"), me.i
        if not isinstance(event, EpisodeComplete):
            raise NoOracle("a counterpart needed an outside decision")
        value = entry.episode_metrics(episode.lines).get(metric)
        return (float(value) if value is not None else float("-inf")), me.i

    _, turns = play([])
    turns = min(turns, max_turns)
    best, best_value = [stall] * turns, play([stall] * turns)[0]
    for k in range(turns):  # one move at one turn
        for a in candidates:
            plan = [stall] * turns
            plan[k] = a
            v = play(plan)[0]
            if v > best_value:
                best, best_value = plan, v
    improved = True
    while improved:  # then one turn at a time
        improved = False
        for k in range(turns):
            for a in candidates:
                if a == best[k]:
                    continue
                plan = list(best)
                plan[k] = a
                v = play(plan)[0]
                if v > best_value:
                    best, best_value, improved = plan, v, True
    return Plan(tuple(best), best_value, sims)


def scripted_counterparts(seats: Mapping[Seat, str], lineup: Mapping[str, Any],
                          focal: Seat) -> dict[Seat, str]:
    """Each non-focal seat's scripted policy name, from a cell's seat labels
    (`policy:<name>`, or `model:<name>` for a scripted lineup entry)."""
    out = {}
    for seat, label in seats.items():
        if seat == focal:
            continue
        kind, _, name = label.partition(":")
        if kind == "policy":
            out[seat] = name
        elif kind == "model" and getattr(lineup.get(name), "provider", None) == "scripted":
            out[seat] = lineup[name].model
        else:
            raise NoOracle(f"seat {seat!r} ({label}) is not scripted")
    return out

