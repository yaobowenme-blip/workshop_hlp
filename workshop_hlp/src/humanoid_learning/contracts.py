"""Static policy I/O contract for the Unitree G1 flat-velocity task."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

TASK_ID: str = "HLP-Velocity-Flat-G1-v0"

# 23 维受控关节顺序
CONTROLLED_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "left_elbow_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint",
    "right_elbow_roll_joint",
)

_HAND_SIDES: tuple[str, ...] = ("left", "right")
_HAND_JOINT_STEMS: tuple[str, ...] = ("five", "three", "six", "four", "zero", "one", "two")

# 14 维锁定手部关节
LOCKED_HAND_JOINT_NAMES: tuple[str, ...] = tuple(
    f"{side}_{stem}_joint" for side in _HAND_SIDES for stem in _HAND_JOINT_STEMS
)

ACTION_DTYPE: str = "float32"
ACTION_CLIP_RANGE: tuple[float, float] | None = None
ACTION_SCALE: float = 0.5
ACTION_SCALE_UNIT: str = "rad"

OBSERVATION_DTYPE: str = "float32"


def _validate_non_empty_str(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def _validate_positive_int(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_non_negative_int(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


def _normalize_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be representable as a finite float.") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be a finite number.")
    if isinstance(value, int) and int(normalized) != value:
        raise ValueError(f"{field_name} cannot be represented exactly as float64 without precision loss.")
    if normalized == 0.0:
        return 0.0
    return normalized


def _validate_unique_names(names: tuple[str, ...], field_name: str, *, allow_empty: bool = False) -> None:
    if not isinstance(names, tuple):
        raise ValueError(f"{field_name} must be a tuple of strings.")
    if not allow_empty and len(names) == 0:
        raise ValueError(f"{field_name} must not be empty.")
    for name in names:
        _validate_non_empty_str(name, f"{field_name} entry")
    if len(set(names)) != len(names):
        raise ValueError(f"{field_name} must not contain duplicate names.")


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """Static metadata describing the policy action vector."""

    dim: int
    dtype: str = ACTION_DTYPE
    clip_range: tuple[float, float] | None = ACTION_CLIP_RANGE
    scale: float = ACTION_SCALE
    scale_unit: str = ACTION_SCALE_UNIT
    semantics: str = "normalized_joint_position_offset"

    def __post_init__(self) -> None:
        _validate_positive_int(self.dim, "action.dim")
        _validate_non_empty_str(self.dtype, "action.dtype")
        if self.clip_range is not None:
            if not isinstance(self.clip_range, tuple) or len(self.clip_range) != 2:
                raise ValueError("action.clip_range must be None or a 2-tuple of (low, high).")
            low = _normalize_finite_float(self.clip_range[0], "action.clip_range[0]")
            high = _normalize_finite_float(self.clip_range[1], "action.clip_range[1]")
            if low >= high:
                raise ValueError("action.clip_range lower bound must be strictly less than upper bound.")
            object.__setattr__(self, "clip_range", (low, high))
        scale = _normalize_finite_float(self.scale, "action.scale")
        if scale <= 0.0:
            raise ValueError("action.scale must be strictly positive.")
        object.__setattr__(self, "scale", scale)
        _validate_non_empty_str(self.scale_unit, "action.scale_unit")
        _validate_non_empty_str(self.semantics, "action.semantics")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "dtype": self.dtype,
            "clip_range": None if self.clip_range is None else [self.clip_range[0], self.clip_range[1]],
            "scale": self.scale,
            "scale_unit": self.scale_unit,
            "semantics": self.semantics,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionSpec:
        clip_raw = data["clip_range"]
        if clip_raw is None:
            clip_range: tuple[float, float] | None = None
        else:
            if not isinstance(clip_raw, (list, tuple)) or len(clip_raw) != 2:
                raise ValueError("action.clip_range must be None or contain exactly two bounds.")
            clip_range = (
                _normalize_finite_float(clip_raw[0], "action.clip_range[0]"),
                _normalize_finite_float(clip_raw[1], "action.clip_range[1]"),
            )
        return cls(
            dim=data["dim"],
            dtype=data["dtype"],
            clip_range=clip_range,
            scale=_normalize_finite_float(data["scale"], "action.scale"),
            scale_unit=data["scale_unit"],
            semantics=data["semantics"],
        )


@dataclass(frozen=True, slots=True)
class ObservationField:
    """Static metadata for one contiguous block inside an observation vector."""

    name: str
    dim: int
    unit: str
    frame: str
    description: str
    uses_controlled_joint_order: bool = False

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.name, "observation field name")
        _validate_positive_int(self.dim, f"observation field '{self.name}' dim")
        _validate_non_empty_str(self.unit, f"observation field '{self.name}' unit")
        _validate_non_empty_str(self.frame, f"observation field '{self.name}' frame")
        _validate_non_empty_str(self.description, f"observation field '{self.name}' description")
        if not isinstance(self.uses_controlled_joint_order, bool):
            raise ValueError(f"observation field '{self.name}' uses_controlled_joint_order must be a bool.")

    def to_dict(self, *, start: int | None = None, stop: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "dim": self.dim,
            "unit": self.unit,
            "frame": self.frame,
            "description": self.description,
            "uses_controlled_joint_order": self.uses_controlled_joint_order,
        }
        if start is not None and stop is not None:
            payload["slice"] = [start, stop]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservationField:
        return cls(
            name=data["name"],
            dim=data["dim"],
            unit=data["unit"],
            frame=data["frame"],
            description=data["description"],
            uses_controlled_joint_order=data.get("uses_controlled_joint_order", False),
        )


@dataclass(frozen=True, slots=True)
class ObservationSpec:
    """Ordered observation vector specification with contiguous slice layout."""

    fields: tuple[ObservationField, ...]
    dtype: str = OBSERVATION_DTYPE

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.dtype, "observation.dtype")
        if not isinstance(self.fields, tuple) or len(self.fields) == 0:
            raise ValueError("observation.fields must be a non-empty tuple of ObservationField.")
        for field in self.fields:
            if not isinstance(field, ObservationField):
                raise ValueError("Each item in observation.fields must be an ObservationField.")
        names = tuple(field.name for field in self.fields)
        _validate_unique_names(names, "observation.fields names")

    @property
    def dim(self) -> int:
        return sum(field.dim for field in self.fields)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    @property
    def slices(self) -> dict[str, slice]:
        result: dict[str, slice] = {}
        offset = 0
        for field in self.fields:
            end = offset + field.dim
            result[field.name] = slice(offset, end)
            offset = end
        return result

    def field_by_name(self, name: str) -> ObservationField:
        for field in self.fields:
            if field.name == name:
                return field
        raise KeyError(f"Unknown observation field: {name!r}")

    def to_dict(self) -> dict[str, Any]:
        serialized_fields: list[dict[str, Any]] = []
        offset = 0
        for field in self.fields:
            end = offset + field.dim
            serialized_fields.append(field.to_dict(start=offset, stop=end))
            offset = end
        return {
            "dim": self.dim,
            "dtype": self.dtype,
            "fields": serialized_fields,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservationSpec:
        raw_fields = data["fields"]
        if not isinstance(raw_fields, (list, tuple)):
            raise ValueError("observation.fields must be a sequence.")
        fields = tuple(ObservationField.from_dict(item) for item in raw_fields)
        spec = cls(fields=fields, dtype=data["dtype"])
        if "dim" in data:
            _validate_positive_int(data["dim"], "observation.dim")
            if data["dim"] != spec.dim:
                raise ValueError(f"observation.dim mismatch: expected {spec.dim}, got {data['dim']}.")
        expected_slices = spec.slices
        for item, field in zip(raw_fields, fields, strict=True):
            if "slice" in item:
                sl = expected_slices[field.name]
                raw_slice = item["slice"]
                if not isinstance(raw_slice, (list, tuple)) or len(raw_slice) != 2:
                    raise ValueError(
                        f"observation field '{field.name}' slice mismatch: "
                        f"expected [{sl.start}, {sl.stop}], got {raw_slice}."
                    )
                _validate_non_negative_int(raw_slice[0], f"observation field '{field.name}' slice[0]")
                _validate_non_negative_int(raw_slice[1], f"observation field '{field.name}' slice[1]")
                if [raw_slice[0], raw_slice[1]] != [sl.start, sl.stop]:
                    raise ValueError(
                        f"observation field '{field.name}' slice mismatch: "
                        f"expected [{sl.start}, {sl.stop}], got {raw_slice}."
                    )
        return spec


@dataclass(frozen=True, slots=True)
class PolicyIOContract:
    """Serializable, fingerprinted contract for policy inputs and outputs."""

    task_id: str
    controlled_joint_names: tuple[str, ...]
    locked_hand_joint_names: tuple[str, ...]
    action: ActionSpec
    actor_observation: ObservationSpec
    critic_observation: ObservationSpec

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.task_id, "task_id")
        _validate_unique_names(self.controlled_joint_names, "controlled_joint_names")
        _validate_unique_names(self.locked_hand_joint_names, "locked_hand_joint_names", allow_empty=True)
        overlap = set(self.controlled_joint_names) & set(self.locked_hand_joint_names)
        if overlap:
            raise ValueError(f"controlled_joint_names and locked_hand_joint_names must be disjoint; overlap={overlap}")
        if not isinstance(self.action, ActionSpec):
            raise ValueError("action must be an ActionSpec.")
        if not isinstance(self.actor_observation, ObservationSpec):
            raise ValueError("actor_observation must be an ObservationSpec.")
        if not isinstance(self.critic_observation, ObservationSpec):
            raise ValueError("critic_observation must be an ObservationSpec.")

        num_joints = len(self.controlled_joint_names)
        if self.action.dim != num_joints:
            raise ValueError(f"action.dim ({self.action.dim}) must equal len(controlled_joint_names) ({num_joints}).")

        for group_name, obs_spec in (
            ("actor_observation", self.actor_observation),
            ("critic_observation", self.critic_observation),
        ):
            for field in obs_spec.fields:
                if field.uses_controlled_joint_order and field.dim != num_joints:
                    raise ValueError(
                        f"{group_name} field '{field.name}' uses controlled joint order, "
                        f"so its dim ({field.dim}) must equal {num_joints}."
                    )

        if self.critic_observation.dtype != self.actor_observation.dtype:
            raise ValueError("critic_observation.dtype must match actor_observation.dtype.")
        actor_field_count = len(self.actor_observation.fields)
        if self.critic_observation.fields[:actor_field_count] != self.actor_observation.fields:
            raise ValueError("critic_observation must start with the exact actor_observation field prefix.")

    @property
    def action_dim(self) -> int:
        return self.action.dim

    @property
    def actor_obs_dim(self) -> int:
        return self.actor_observation.dim

    @property
    def critic_obs_dim(self) -> int:
        return self.critic_observation.dim

    @property
    def critic_extra_fields(self) -> tuple[ObservationField, ...]:
        return self.critic_observation.fields[len(self.actor_observation.fields) :]

    def joint_index(self, joint_name: str) -> int:
        return self.controlled_joint_names.index(joint_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "controlled_joint_names": list(self.controlled_joint_names),
            "locked_hand_joint_names": list(self.locked_hand_joint_names),
            "action": self.action.to_dict(),
            "actor_observation": self.actor_observation.to_dict(),
            "critic_observation": self.critic_observation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolicyIOContract:
        raw_controlled = data["controlled_joint_names"]
        raw_locked = data["locked_hand_joint_names"]
        if not isinstance(raw_controlled, (list, tuple)):
            raise ValueError("controlled_joint_names must be a sequence.")
        if not isinstance(raw_locked, (list, tuple)):
            raise ValueError("locked_hand_joint_names must be a sequence.")
        return cls(
            task_id=data["task_id"],
            controlled_joint_names=tuple(raw_controlled),
            locked_hand_joint_names=tuple(raw_locked),
            action=ActionSpec.from_dict(data["action"]),
            actor_observation=ObservationSpec.from_dict(data["actor_observation"]),
            critic_observation=ObservationSpec.from_dict(data["critic_observation"]),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    @classmethod
    def from_json(cls, payload: str) -> PolicyIOContract:
        data = json.loads(payload)
        if not isinstance(data, Mapping):
            raise ValueError("PolicyIOContract JSON payload must decode to an object.")
        return cls.from_dict(data)

    def digest(self) -> str:
        """Return a stable lowercase SHA-256 hex digest of the canonical JSON contract."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


ACTOR_OBSERVATION_FIELDS: tuple[ObservationField, ...] = (
    ObservationField(
        name="base_ang_vel",
        dim=3,
        unit="rad/s",
        frame="base",
        description="Base angular velocity in body frame.",
    ),
    ObservationField(
        name="projected_gravity",
        dim=3,
        unit="dimensionless",
        frame="base",
        description="Gravity direction projected into body frame.",
    ),
    ObservationField(
        name="velocity_commands",
        dim=3,
        unit="m/s, m/s, rad/s",
        frame="yaw_aligned_base",
        description="Commanded [vx, vy, wz] in yaw-aligned base frame.",
    ),
    ObservationField(
        name="joint_pos_rel",
        dim=len(CONTROLLED_JOINT_NAMES),
        unit="rad",
        frame="joint",
        description="Controlled joint positions relative to default joint positions.",
        uses_controlled_joint_order=True,
    ),
    ObservationField(
        name="joint_vel_rel",
        dim=len(CONTROLLED_JOINT_NAMES),
        unit="rad/s",
        frame="joint",
        description="Controlled joint velocities relative to default joint velocities.",
        uses_controlled_joint_order=True,
    ),
    ObservationField(
        name="last_action",
        dim=len(CONTROLLED_JOINT_NAMES),
        unit="dimensionless",
        frame="joint",
        description="Previous policy step action (clipped when action.clip_range is set).",
        uses_controlled_joint_order=True,
    ),
)

CRITIC_EXTRA_OBSERVATION_FIELDS: tuple[ObservationField, ...] = (
    ObservationField(
        name="base_lin_vel",
        dim=3,
        unit="m/s",
        frame="base",
        description="Base linear velocity in body frame.",
    ),
)

CRITIC_OBSERVATION_FIELDS: tuple[ObservationField, ...] = ACTOR_OBSERVATION_FIELDS + CRITIC_EXTRA_OBSERVATION_FIELDS

G1_FLAT_ACTION_SPEC: ActionSpec = ActionSpec(
    dim=len(CONTROLLED_JOINT_NAMES),
    dtype=ACTION_DTYPE,
    clip_range=ACTION_CLIP_RANGE,
    scale=ACTION_SCALE,
    scale_unit=ACTION_SCALE_UNIT,
)

G1_FLAT_ACTOR_OBSERVATION_SPEC: ObservationSpec = ObservationSpec(
    fields=ACTOR_OBSERVATION_FIELDS,
    dtype=OBSERVATION_DTYPE,
)

G1_FLAT_CRITIC_OBSERVATION_SPEC: ObservationSpec = ObservationSpec(
    fields=CRITIC_OBSERVATION_FIELDS,
    dtype=OBSERVATION_DTYPE,
)


def build_g1_flat_policy_io_contract(
    *,
    action_clip_range: tuple[float, float] | None = ACTION_CLIP_RANGE,
) -> PolicyIOContract:
    """Construct the canonical Unitree G1 flat-velocity policy I/O contract."""
    action_spec = ActionSpec(
        dim=len(CONTROLLED_JOINT_NAMES),
        dtype=ACTION_DTYPE,
        clip_range=action_clip_range,
        scale=ACTION_SCALE,
        scale_unit=ACTION_SCALE_UNIT,
    )
    return PolicyIOContract(
        task_id=TASK_ID,
        controlled_joint_names=CONTROLLED_JOINT_NAMES,
        locked_hand_joint_names=LOCKED_HAND_JOINT_NAMES,
        action=action_spec,
        actor_observation=G1_FLAT_ACTOR_OBSERVATION_SPEC,
        critic_observation=G1_FLAT_CRITIC_OBSERVATION_SPEC,
    )


G1_FLAT_POLICY_IO_CONTRACT: PolicyIOContract = build_g1_flat_policy_io_contract()

__all__ = [
    "ACTION_CLIP_RANGE",
    "ACTION_DTYPE",
    "ACTION_SCALE",
    "ACTION_SCALE_UNIT",
    "ACTOR_OBSERVATION_FIELDS",
    "CONTROLLED_JOINT_NAMES",
    "CRITIC_EXTRA_OBSERVATION_FIELDS",
    "CRITIC_OBSERVATION_FIELDS",
    "G1_FLAT_ACTION_SPEC",
    "G1_FLAT_ACTOR_OBSERVATION_SPEC",
    "G1_FLAT_CRITIC_OBSERVATION_SPEC",
    "G1_FLAT_POLICY_IO_CONTRACT",
    "LOCKED_HAND_JOINT_NAMES",
    "OBSERVATION_DTYPE",
    "TASK_ID",
    "ActionSpec",
    "ObservationField",
    "ObservationSpec",
    "PolicyIOContract",
    "build_g1_flat_policy_io_contract",
]
