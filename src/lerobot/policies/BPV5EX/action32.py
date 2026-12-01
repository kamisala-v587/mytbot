"""Pack each source's native joints and gripper into a 32-D vector.

Empty tail positions are zeros. The returned mask is True only on the filled
positions, and the action loss ignores the rest. State uses the same field
order as the action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

WIDTH = 32


@dataclass(frozen=True)
class Field:
    key: str
    dim: int


@dataclass(frozen=True)
class ActionSpec:
    source: str
    robot: str
    action: tuple[Field, ...]
    state: tuple[Field, ...]

    @property
    def filled(self) -> int:
        return sum(field.dim for field in self.action)

    def names(self) -> tuple[str, ...]:
        return tuple(field.key for field in self.action)


def _fields(pairs: list[tuple[str, int]]) -> tuple[Field, ...]:
    return tuple(Field(key, dim) for key, dim in pairs)


def _dual(prefix_action: str, prefix_state: str, joints: int) -> tuple[tuple[Field, ...], tuple[Field, ...]]:
    action = _fields(
        [
            (f"{prefix_action}left_joint.position", joints),
            (f"{prefix_action}left_gripper.position", 1),
            (f"{prefix_action}right_joint.position", joints),
            (f"{prefix_action}right_gripper.position", 1),
        ]
    )
    state = _fields(
        [
            (f"{prefix_state}left_joint.position", joints),
            (f"{prefix_state}left_gripper.position", 1),
            (f"{prefix_state}right_joint.position", joints),
            (f"{prefix_state}right_gripper.position", 1),
        ]
    )
    return action, state


_AGIBOT_ACTION = _fields(
    [
        ("actions.joint.position", 14),
        ("actions.effector.position", 2),
        ("actions.waist.position", 2),
        ("actions.head.position", 2),
    ]
)
_AGIBOT_STATE = _fields(
    [
        ("observation.states.joint.position", 14),
        ("observation.states.effector.position", 2),
        ("observation.states.waist.position", 2),
        ("observation.states.head.position", 2),
    ]
)
_DROID_ACTION = _fields([("action.joint_position", 7), ("action.gripper_position", 1)])
_DROID_STATE = _fields(
    [("observation.state.joint_position", 7), ("observation.state.gripper_position", 1)]
)
_MOLMO_ACTION = _fields([("action", 7)])
_MOLMO_STATE = _fields([("observation.state", 7)])
_FRANKA_ACTION = _fields([("actions.joint.position", 7), ("actions.gripper.position", 1)])
_FRANKA_STATE = _fields([("states.joint.position", 7), ("states.gripper.position", 1)])

_INTERN_JOINTS = {
    "Genie-1": 7,
    "ARX Lift-2": 6,
    "AgileX Split Aloha": 6,
}


def spec_for(source: str, robot: str) -> ActionSpec:
    """Field order for one cleaned-root source and its ``robot_type``."""
    source = source.split("/", 1)[0]
    if source == "agibot":
        action, state = _AGIBOT_ACTION, _AGIBOT_STATE
    elif source == "droid":
        action, state = _DROID_ACTION, _DROID_STATE
    elif source == "molmoact":
        action, state = _MOLMO_ACTION, _MOLMO_STATE
    elif source == "interndata":
        if robot == "Franka":
            action, state = _FRANKA_ACTION, _FRANKA_STATE
        elif robot in _INTERN_JOINTS:
            action, state = _dual("actions.", "states.", _INTERN_JOINTS[robot])
        else:
            raise ValueError(f"InternData robot {robot!r} has no 32-D joint layout")
    else:
        raise ValueError(f"source {source!r} is not in the BPV5EX pretrain set")
    spec = ActionSpec(source, robot, action, state)
    if spec.filled > WIDTH or sum(field.dim for field in state) != spec.filled:
        raise ValueError(f"{source}/{robot} fills {spec.filled} dims, width is {WIDTH}")
    return spec


def pack(values: dict[str, torch.Tensor], fields: tuple[Field, ...], *, width: int = WIDTH) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate ``fields`` on the last axis and pad to ``width``.

    Each value's last dimension must equal that field's ``dim``. Leading
    dimensions must match across fields. Returns ``(packed, mask)`` with
    ``mask`` True on the filled positions.
    """
    parts: list[torch.Tensor] = []
    for field in fields:
        if field.key not in values:
            raise KeyError(field.key)
        value = values[field.key]
        if value.shape[-1] != field.dim:
            raise ValueError(f"{field.key} last dim is {value.shape[-1]}, expected {field.dim}")
        parts.append(value)
    filled = torch.cat(parts, dim=-1)
    if filled.shape[-1] > width:
        raise ValueError(f"packed width {filled.shape[-1]} exceeds {width}")
    mask = torch.zeros(*filled.shape[:-1], width, dtype=torch.bool, device=filled.device)
    mask[..., : filled.shape[-1]] = True
    packed = F.pad(filled, (0, width - filled.shape[-1]))
    return packed, mask
