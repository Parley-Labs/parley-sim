"""A reference player for episodes against scripted counterparts.

Scripted counterparts are deterministic, so an episode is a pure function of
the focal seat's moves. `best_plan` searches the focal seat's move sequences by
replaying the episode, and returns the best one it finds for a reward metric.

The search is generic: candidate moves are enumerated from the environment's
action schema (every finite combination of its enums and consts), and each is
played as the agent's `take_turn` plays it (parsed by the text interface, then
applied). Plans are built from a "stall" move: a no-op if the schema has one
that is legal throughout, else the first candidate that is. It tries every
plan that makes one candidate move at one turn and stalls otherwise, then
improves the best of them one turn at a time until nothing improves.

The search covers as many decisions as the episode makes when the agent only
stalls. In the built-in environments stalling never ends an episode, so that
is every decision an episode can have; in an environment where stalling ends
it early, later decisions are filled with the stall move, not searched. It is
not guaranteed optimal; `Plan.value` is what the plan scores, checked by replay.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from parley_sim.core.protocol import JSON, IllegalAction, MalformedOutput, Seat
from parley_sim.core.schema import inline_refs
from parley_sim.envs import EnvEntry
from parley_sim.runtime.episode import (
    DecisionRequest,
    DecisionResult,
    Episode,
    EpisodeComplete,
    EpisodeSpec,
)

MAX_CANDIDATES = 5000
MAX_ACTION_CHARS = 20_000  # the longest action take_turn accepts (as serialized JSON)
MESSAGE = "OK."
_STALL = ("none", "pass", "wait", "noop")
_PARSE_ERRORS = (MalformedOutput, RecursionError, ValueError, TypeError)  # as take_turn treats them


class _CounterpartFailed(Exception):
    """A scripted counterpart's reply its text interface can't parse. In the
    sidecar that errors the episode, so it rules out the plan that caused it."""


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
    and absent; local `$ref`s are resolved first. Raises NoOracle when the set
    is unbounded or above `limit`."""
    try:
        schema = inline_refs(schema)
    except ValueError as exc:  # recursive or unresolvable
        raise NoOracle(str(exc)) from exc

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


def _stall_order(candidates: list[JSON]) -> list[JSON]:
    """Candidates to try as the move that fills turns the plan doesn't use:
    no-op moves first (fewest fields first: `{"type": "none"}`, not
    `{"type": "none", "slot": ...}`), then the rest in schema order."""
    def kind(a: JSON) -> Any:
        move = a.get("move") if isinstance(a.get("move"), dict) else a
        return move.get("type") if isinstance(move, dict) else None
    plain = sorted((a for a in candidates if kind(a) in _STALL), key=lambda a: len(json.dumps(a)))
    return plain + [a for a in candidates if kind(a) not in _STALL]


class _Parsed:
    """A scripted policy whose actions go through the text interface, as a
    scripted lineup entry's do in the sidecar (`ScriptedSeat`)."""

    def __init__(self, policy: Any, text: Any):
        self.policy, self.text = policy, text
        self.name, self.params = policy.name, policy.params

    def decide(self, observation: JSON) -> JSON:
        self.text.render(observation)
        payload = json.dumps({**self.policy.decide(observation),
                              "explanation": f"scripted:{self.policy.name}"})
        try:
            return self.text.parse(payload)[0]
        except _PARSE_ERRORS as exc:
            raise _CounterpartFailed(self.name) from exc


def best_plan(entry: EnvEntry, *, seed: int, config: Mapping[str, Any], focal: Seat,
              counterparts: Mapping[Seat, str], metric: str,
              parsed_counterparts: frozenset[Seat] = frozenset()) -> Plan:
    """The best plan found for the focal seat, with an action for every focal
    decision the episode makes. `counterparts` maps each other seat to its
    scripted policy name; those in `parsed_counterparts` act through the text
    interface (scripted lineup entries).

    Each focal action is played as `take_turn` plays it: parsed by the text
    interface, then applied. A plan with a move that can't be parsed or
    applied is not a plan. The search covers as many decisions as the episode
    makes when the focal seat only stalls; decisions past that, if a plan's
    episode runs longer, are filled with the stall move, not searched. Raises
    NoOracle when no plan completes the episode with a defined reward."""
    env = entry.env()
    text = entry.text()
    candidates = enumerate_actions(text.action_schema)
    sims = 0

    def play(plan: list[JSON], stall: JSON) -> tuple[float, int, bool]:
        """(reward, focal decisions made, whether every focal action was used)."""
        nonlocal sims
        sims += 1
        policies: dict[Seat, Any] = {}
        for s, name in counterparts.items():
            p = entry.make_policy(name, s)
            policies[s] = _Parsed(p, entry.text()) if s in parsed_counterparts else p
        seats = {s: f"policy:{p.name}" for s, p in policies.items()}
        seats[focal] = "oracle"
        episode = Episode(env, EpisodeSpec(seed=seed, seats=seats, config=dict(config),
                                           focal_seat=focal), policies)
        made = 0
        try:
            event = episode.advance()
        except (IllegalAction, _CounterpartFailed):  # a counterpart's move: this episode would error
            return float("-inf"), made, False
        while isinstance(event, DecisionRequest):
            if event.seat != focal:
                raise NoOracle(f"seat {event.seat!r} needed an outside decision")
            payload = plan[made] if made < len(plan) else stall
            made += 1
            try:  # the checks take_turn makes (HarborRuntime._focal_result)
                if len(json.dumps(payload)) > MAX_ACTION_CHARS:
                    return float("-inf"), made, False
                action, _ = text.parse(payload)
            except _PARSE_ERRORS:
                return float("-inf"), made, False
            try:
                event = episode.advance(DecisionResult(event.request_id, action))
            except (IllegalAction, _CounterpartFailed):  # a counterpart's move, after this one
                return float("-inf"), made, False
            mine = next(l for l in reversed(episode.lines)
                        if l["type"] == "decision" and l["seat"] == focal)
            if mine["strike"] is not None:  # an illegal move: the env played a fallback
                return float("-inf"), made, False
        if not isinstance(event, EpisodeComplete) or event.status != "complete":
            return float("-inf"), made, False
        value = entry.episode_metrics(episode.lines).get(metric)
        ok = value is not None and math.isfinite(value)
        return (float(value) if ok else float("-inf")), made, True

    for stall in _stall_order(candidates):  # a stall move that is legal throughout
        _, turns, ok = play([], stall)
        if ok:
            break
    else:
        raise NoOracle("no move can be repeated for a whole episode")
    best, best_value = [stall] * turns, play([stall] * turns, stall)[0]
    for k in range(turns):  # one move at one turn
        for a in candidates:
            plan = [stall] * turns
            plan[k] = a
            v = play(plan, stall)[0]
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
                v = play(plan, stall)[0]
                if v > best_value:
                    best, best_value, improved = plan, v, True
    if not math.isfinite(best_value):
        raise NoOracle("no plan completes the episode with a defined reward")
    # One action per decision the best plan's episode makes: moves can end it
    # sooner than stalling would, or (past the plan's end, where the replay
    # stalls) later.
    _, decisions, _ = play(best, stall)
    best = (best + [stall] * max(0, decisions - len(best)))[:decisions]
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

