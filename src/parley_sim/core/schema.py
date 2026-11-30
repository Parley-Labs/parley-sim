"""JSON Schema helpers."""

from __future__ import annotations

from typing import Any

from parley_sim.core.protocol import JSON


def inline_refs(schema: JSON) -> JSON:
    """`schema` with its local `$ref`s (to `#/$defs/...` or `#/definitions/...`)
    replaced by the definitions they name, and those tables dropped, so it can
    be embedded in another schema (an MCP tool's input). Raises ValueError for
    a recursive or unresolvable reference."""
    tables = {"#/$defs/": schema.get("$defs") or {}, "#/definitions/": schema.get("definitions") or {}}

    def resolve(node: Any, seen: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [resolve(v, seen) for v in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            prefix = next((p for p in tables if ref.startswith(p)), None)
            name = ref[len(prefix):] if prefix else None
            if name is None or name not in tables[prefix]:
                raise ValueError(f"unresolvable $ref {ref!r}")
            if ref in seen:
                raise ValueError(f"recursive $ref {ref!r}")
            target = resolve(tables[prefix][name], seen | {ref})
            return {**target, **{k: resolve(v, seen) for k, v in node.items() if k != "$ref"}}
        return {k: resolve(v, seen) for k, v in node.items()}

    root = {k: v for k, v in schema.items() if k not in ("$defs", "definitions")}
    return resolve(root, frozenset())
