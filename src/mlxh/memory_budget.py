"""One memory budget for every model the manager runs.

Each worker plans its memory alone, so two of them can plan for more than
the machine has. MLX memory cannot be swapped out: the machine then locks up
instead of slowing down. The manager therefore keeps one budget, and one
rule: what the loaded models plan to use never adds up to more than it. A
model that has to load gets what the others' plans leave; idle models are
unloaded to make room; one that still does not fit beside the busy ones is
refused. A loaded model can then always run. Pure functions — no MLX, no
FastAPI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

RAM_SHARE = 0.8        # of the machine, when memory_limit_gb is 0
LOAD_FACTOR = 1.15     # a model in memory, against its files on disk
WORKING_ROOM = 10**9   # the least a model needs beyond its weights to answer


@dataclass
class Resident:
    """A model that is loaded, or being loaded."""
    model: str
    held: int                   # bytes it has now
    ceiling: int | None = None  # the most it plans to use; None: it does not say
    busy: bool = False          # a busy model cannot be unloaded
    idle_since: float = 0.0

    @property
    def claim(self):
        """What must stay free for it: its plan, or more if it already holds more."""
        return max(self.held, self.ceiling or 0)


@dataclass
class Room:
    left: int                                   # bytes free beside `kept`
    unload: list[str] = field(default_factory=list)
    kept: list[Resident] = field(default_factory=list)


def budget_bytes(setting_gb, ram_bytes):
    """The budget for all models: N GB, a share of the machine (0), or none (-1)."""
    if setting_gb > 0:
        return int(setting_gb * 1e9)
    if setting_gb == 0 and ram_bytes:
        return int(ram_bytes * RAM_SHARE)
    return None


def load_bytes(model_dir):
    """Roughly what a model takes once loaded, from its files on disk."""
    files = (p for p in Path(model_dir).rglob("*") if p.is_file())
    return int(sum(p.stat().st_size for p in files) * LOAD_FACTOR) + WORKING_ROOM


def make_room(want, others, budget):
    """Unload idle models, longest idle first, until `want` bytes fit."""
    kept, unload = list(others), []

    def left():
        return budget - sum(other.claim for other in kept)

    for idle in sorted((o for o in others if not o.busy), key=lambda o: o.idle_since):
        if want <= left():
            break
        kept.remove(idle)
        unload.append(idle.model)
    return Room(left(), unload, kept)


def _gb(count):
    return f"{max(count, 0) / 1e9:.1f} GB"


def refusal(model, want, room, budget):
    """Why `model` cannot load now, naming who holds the memory."""
    holders = ", ".join(
        f"{o.model} is busy and may use {_gb(o.claim)}" for o in room.kept)
    return (f"not enough memory to load '{model}' right now: it needs about "
            f"{_gb(want)}, and {_gb(room.left)} of the {_gb(budget)} limit for all "
            f"models is left ({holders}). Try again when they are idle, or set the "
            "limit with `mlxh config memory_limit_gb N`.")
