from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import replace

import pytest

from humanoid_learning.contracts import (
    ACTION_CLIP_RANGE,
    CONTROLLED_JOINT_NAMES,
    G1_FLAT_POLICY_IO_CONTRACT,
    LOCKED_HAND_JOINT_NAMES,
    TASK_ID,
    ActionSpec,
    ObservationField,
    ObservationSpec,
    PolicyIOContract,
    build_g1_flat_policy_io_contract,
)

# Independent expectations derived directly from the G1 flat-velocity specification.
EXPECTED_TASK_ID = "HLP-Velocity-Flat-G1-v0"

EXPECTED_CONTROLLED_JOINTS = (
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

EXPECTED_LOCKED_HAND_JOINTS = (
    "left_five_joint",
    "left_three_joint",
    "left_six_joint",
    "left_four_joint",
    "left_zero_joint",
    "left_one_joint",
    "left_two_joint",
    "right_five_joint",
    "right_three_joint",
    "right_six_joint",
    "right_four_joint",
    "right_zero_joint",
    "right_one_joint",
    "right_two_joint",
)

EXPECTED_ACTOR_LAYOUT = (
    ("base_ang_vel", 3, slice(0, 3), "rad/s", "base", False),
    ("projected_gravity", 3, slice(3, 6), "dimensionless", "base", False),
    ("velocity_commands", 3, slice(6, 9), "m/s, m/s, rad/s", "yaw_aligned_base", False),
    ("joint_pos_rel", 23, slice(9, 32), "rad", "joint", True),
    ("joint_vel_rel", 23, slice(32, 55), "rad/s", "joint", True),
    ("last_action", 23, slice(55, 78), "dimensionless", "joint", True),
)

EXPECTED_CRITIC_EXTRA = ("base_lin_vel", 3, slice(78, 81), "m/s", "base", False)

EXPECTED_DEFAULT_DIGEST = "bb3c5a901a16ad3a7cbfb945d040bac47207bee6f8433cc5170d4f281a54a1a3"

EXPECTED_FIELD_DESCRIPTIONS = {
    "base_ang_vel": "Base angular velocity in body frame.",
    "projected_gravity": "Gravity direction projected into body frame.",
    "velocity_commands": "Commanded [vx, vy, wz] in yaw-aligned base frame.",
    "joint_pos_rel": "Controlled joint positions relative to default joint positions.",
    "joint_vel_rel": "Controlled joint velocities relative to default joint velocities.",
    "last_action": "Previous policy step action (clipped when action.clip_range is set).",
    "base_lin_vel": "Base linear velocity in body frame.",
}


def _build_independent_expected_payload() -> dict:
    actor_fields = [
        {
            "name": name,
            "dim": dim,
            "unit": unit,
            "frame": frame,
            "description": EXPECTED_FIELD_DESCRIPTIONS[name],
            "uses_controlled_joint_order": uses_joint_order,
            "slice": [sl.start, sl.stop],
        }
        for name, dim, sl, unit, frame, uses_joint_order in EXPECTED_ACTOR_LAYOUT
    ]
    extra_name, extra_dim, extra_sl, extra_unit, extra_frame, extra_joint_order = EXPECTED_CRITIC_EXTRA
    critic_fields = [
        *actor_fields,
        {
            "name": extra_name,
            "dim": extra_dim,
            "unit": extra_unit,
            "frame": extra_frame,
            "description": EXPECTED_FIELD_DESCRIPTIONS[extra_name],
            "uses_controlled_joint_order": extra_joint_order,
            "slice": [extra_sl.start, extra_sl.stop],
        },
    ]
    return {
        "task_id": EXPECTED_TASK_ID,
        "controlled_joint_names": list(EXPECTED_CONTROLLED_JOINTS),
        "locked_hand_joint_names": list(EXPECTED_LOCKED_HAND_JOINTS),
        "action": {
            "dim": 23,
            "dtype": "float32",
            "clip_range": None,
            "scale": 0.5,
            "scale_unit": "rad",
            "semantics": "normalized_joint_position_offset",
        },
        "actor_observation": {
            "dim": 78,
            "dtype": "float32",
            "fields": actor_fields,
        },
        "critic_observation": {
            "dim": 81,
            "dtype": "float32",
            "fields": critic_fields,
        },
    }


def _swap_tuple(items: tuple, i: int, j: int) -> tuple:
    mutable = list(items)
    mutable[i], mutable[j] = mutable[j], mutable[i]
    return tuple(mutable)


def test_task_id_and_action_metadata() -> None:
    contract = G1_FLAT_POLICY_IO_CONTRACT
    assert TASK_ID == EXPECTED_TASK_ID
    assert contract.task_id == EXPECTED_TASK_ID

    assert contract.action_dim == 23
    assert contract.action.dim == 23
    assert contract.action.dtype == "float32"
    assert ACTION_CLIP_RANGE is None
    assert contract.action.clip_range is None
    assert contract.action.scale == 0.5
    assert contract.action.scale_unit == "rad"


def test_controlled_and_locked_hand_joints_order_uniqueness_and_disjointness() -> None:
    contract = G1_FLAT_POLICY_IO_CONTRACT

    assert len(CONTROLLED_JOINT_NAMES) == 23
    assert len(set(CONTROLLED_JOINT_NAMES)) == 23
    assert CONTROLLED_JOINT_NAMES == EXPECTED_CONTROLLED_JOINTS
    assert contract.controlled_joint_names == EXPECTED_CONTROLLED_JOINTS

    assert contract.joint_index("left_hip_pitch_joint") == 0
    assert contract.joint_index("left_knee_joint") == 3
    assert contract.joint_index("right_hip_pitch_joint") == 6
    assert contract.joint_index("right_knee_joint") == 9
    assert contract.joint_index("torso_joint") == 12
    assert contract.joint_index("left_shoulder_pitch_joint") == 13
    assert contract.joint_index("right_shoulder_pitch_joint") == 18
    assert contract.joint_index("right_elbow_roll_joint") == 22

    assert len(LOCKED_HAND_JOINT_NAMES) == 14
    assert len(set(LOCKED_HAND_JOINT_NAMES)) == 14
    assert LOCKED_HAND_JOINT_NAMES == EXPECTED_LOCKED_HAND_JOINTS
    assert contract.locked_hand_joint_names == EXPECTED_LOCKED_HAND_JOINTS

    assert set(contract.controlled_joint_names).isdisjoint(contract.locked_hand_joint_names)


def test_actor_observation_layout_and_slices() -> None:
    contract = G1_FLAT_POLICY_IO_CONTRACT
    actor = contract.actor_observation

    assert contract.actor_obs_dim == 78
    assert actor.dim == 78
    assert actor.dtype == "float32"

    actual_layout = tuple(
        (
            field.name,
            field.dim,
            actor.slices[field.name],
            field.unit,
            field.frame,
            field.uses_controlled_joint_order,
        )
        for field in actor.fields
    )
    assert actual_layout == EXPECTED_ACTOR_LAYOUT


def test_critic_observation_actor_prefix_and_base_lin_vel_tail() -> None:
    contract = G1_FLAT_POLICY_IO_CONTRACT
    actor = contract.actor_observation
    critic = contract.critic_observation

    assert contract.critic_obs_dim == 81
    assert critic.dim == 81
    assert critic.dtype == "float32"

    # First 78 dimensions must match Actor fields and slices identically.
    assert critic.fields[: len(actor.fields)] == actor.fields
    for field in actor.fields:
        assert critic.slices[field.name] == actor.slices[field.name]

    # Trailing 3 dimensions must be base_lin_vel [78:81] in body frame (m/s).
    assert len(contract.critic_extra_fields) == 1
    extra = contract.critic_extra_fields[0]
    actual_extra = (
        extra.name,
        extra.dim,
        critic.slices[extra.name],
        extra.unit,
        extra.frame,
        extra.uses_controlled_joint_order,
    )
    assert actual_extra == EXPECTED_CRITIC_EXTRA


def test_serialization_round_trip_and_digest_stability() -> None:
    contract = G1_FLAT_POLICY_IO_CONTRACT
    digest = contract.digest()
    assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None

    # Pin both the canonical JSON payload and the SHA-256 algorithm independently of production digest().
    independent_payload = _build_independent_expected_payload()
    independent_json = json.dumps(independent_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    independent_digest = hashlib.sha256(independent_json.encode("utf-8")).hexdigest()
    assert independent_digest == EXPECTED_DEFAULT_DIGEST
    assert contract.to_dict() == independent_payload
    assert contract.to_json() == independent_json
    assert digest == EXPECTED_DEFAULT_DIGEST

    rebuilt = build_g1_flat_policy_io_contract()
    assert rebuilt == contract
    assert rebuilt.digest() == digest

    from_dict = PolicyIOContract.from_dict(contract.to_dict())
    assert from_dict == contract
    assert from_dict.digest() == digest
    assert from_dict.action.clip_range is None

    from_json = PolicyIOContract.from_json(contract.to_json())
    assert from_json == contract
    assert from_json.digest() == digest

    # Explicit clip_range variants must round-trip cleanly and canonicalize int/float/-0.0 bounds.
    clipped_float = build_g1_flat_policy_io_contract(action_clip_range=(-1.0, 1.0))
    clipped_int = build_g1_flat_policy_io_contract(action_clip_range=(-1, 1))  # type: ignore[arg-type]
    assert clipped_int == clipped_float
    assert clipped_int.digest() == clipped_float.digest()
    assert PolicyIOContract.from_json(clipped_float.to_json()) == clipped_float

    neg_zero_clip = build_g1_flat_policy_io_contract(action_clip_range=(-0.0, 1.0))
    pos_zero_clip = build_g1_flat_policy_io_contract(action_clip_range=(0.0, 1.0))
    assert neg_zero_clip == pos_zero_clip
    assert neg_zero_clip.action.clip_range is not None
    assert math.copysign(1.0, neg_zero_clip.action.clip_range[0]) == 1.0
    assert neg_zero_clip.to_json() == pos_zero_clip.to_json()
    assert neg_zero_clip.digest() == pos_zero_clip.digest()

    # Non-ASCII metadata must be ASCII-escaped in canonical JSON and match independent SHA-256.
    non_ascii_extra = (replace(contract.critic_extra_fields[0], description="机体坐标系线速度"),)
    non_ascii_contract = replace(
        contract,
        critic_observation=ObservationSpec(
            fields=contract.actor_observation.fields + non_ascii_extra,
            dtype=contract.critic_observation.dtype,
        ),
    )
    non_ascii_json = non_ascii_contract.to_json()
    assert "机体坐标系线速度" not in non_ascii_json
    assert r"\u673a\u4f53\u5750\u6807\u7cfb\u7ebf\u901f\u5ea6" in non_ascii_json
    expected_non_ascii_payload = copy.deepcopy(independent_payload)
    expected_non_ascii_payload["critic_observation"]["fields"][-1]["description"] = "机体坐标系线速度"
    expected_non_ascii_json = json.dumps(
        expected_non_ascii_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    expected_non_ascii_digest = hashlib.sha256(expected_non_ascii_json.encode("utf-8")).hexdigest()
    assert non_ascii_json == expected_non_ascii_json
    assert non_ascii_contract.digest() == expected_non_ascii_digest


def test_digest_changes_when_joint_order_or_equal_width_field_order_changes() -> None:
    base = build_g1_flat_policy_io_contract()
    base_digest = base.digest()

    # 1. Swapping two controlled joints (left_knee_joint <-> right_knee_joint).
    swapped_joints = replace(
        base,
        controlled_joint_names=_swap_tuple(base.controlled_joint_names, 3, 9),
    )
    assert swapped_joints.digest() != base_digest

    # 2. Swapping two equal-width 3-dim observation fields (base_ang_vel <-> projected_gravity).
    swapped_3d_actor_fields = _swap_tuple(base.actor_observation.fields, 0, 1)
    swapped_3d_critic_fields = swapped_3d_actor_fields + base.critic_extra_fields
    swapped_3d_contract = replace(
        base,
        actor_observation=ObservationSpec(fields=swapped_3d_actor_fields, dtype=base.actor_observation.dtype),
        critic_observation=ObservationSpec(fields=swapped_3d_critic_fields, dtype=base.critic_observation.dtype),
    )
    assert swapped_3d_contract.actor_obs_dim == 78
    assert swapped_3d_contract.critic_obs_dim == 81
    assert swapped_3d_contract.digest() != base_digest

    # 3. Swapping two equal-width 23-dim observation fields (joint_pos_rel <-> joint_vel_rel).
    swapped_23d_actor_fields = _swap_tuple(base.actor_observation.fields, 3, 4)
    swapped_23d_critic_fields = swapped_23d_actor_fields + base.critic_extra_fields
    swapped_23d_contract = replace(
        base,
        actor_observation=ObservationSpec(fields=swapped_23d_actor_fields, dtype=base.actor_observation.dtype),
        critic_observation=ObservationSpec(fields=swapped_23d_critic_fields, dtype=base.critic_observation.dtype),
    )
    assert swapped_23d_contract.actor_obs_dim == 78
    assert swapped_23d_contract.critic_obs_dim == 81
    assert swapped_23d_contract.digest() != base_digest

    # 4. Changing action scale, clip range, task_id, locked hand order, or field unit.
    assert replace(base, action=replace(base.action, scale=0.25)).digest() != base_digest
    clipped_1 = build_g1_flat_policy_io_contract(action_clip_range=(-1.0, 1.0))
    clipped_10 = build_g1_flat_policy_io_contract(action_clip_range=(-10.0, 10.0))
    assert clipped_1.digest() != base_digest
    assert clipped_10.digest() != base_digest
    assert clipped_1.digest() != clipped_10.digest()
    assert replace(base, task_id="HLP-Velocity-Flat-G1-v1").digest() != base_digest
    assert (
        replace(base, locked_hand_joint_names=_swap_tuple(base.locked_hand_joint_names, 0, 1)).digest() != base_digest
    )

    changed_unit_extra = (replace(base.critic_extra_fields[0], unit="cm/s"),)
    changed_unit_contract = replace(
        base,
        critic_observation=ObservationSpec(
            fields=base.actor_observation.fields + changed_unit_extra,
            dtype=base.critic_observation.dtype,
        ),
    )
    assert changed_unit_contract.digest() != base_digest


def test_contract_validation_rejects_inconsistent_definitions() -> None:
    base = build_g1_flat_policy_io_contract()

    # Duplicate controlled joint.
    with pytest.raises(ValueError, match="duplicate"):
        replace(base, controlled_joint_names=(base.controlled_joint_names[0],) + base.controlled_joint_names[:-1])

    # Controlled joint overlapping locked hand joint.
    with pytest.raises(ValueError, match="disjoint"):
        replace(base, locked_hand_joint_names=(base.controlled_joint_names[0],) + base.locked_hand_joint_names[1:])

    # Action dimension mismatch.
    with pytest.raises(ValueError, match="action.dim"):
        replace(base, action=ActionSpec(dim=22))

    # Invalid action clip_range bounds and precision-loss / overflow numeric values.
    with pytest.raises(ValueError, match="strictly less"):
        ActionSpec(dim=23, clip_range=(1.0, 1.0))
    with pytest.raises(ValueError, match="strictly less"):
        ActionSpec(dim=23, clip_range=(2.0, -2.0))
    with pytest.raises(ValueError, match="finite"):
        ActionSpec(dim=23, clip_range=(float("nan"), 1.0))
    with pytest.raises(ValueError, match="2-tuple"):
        ActionSpec(dim=23, clip_range=(1.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision loss"):
        ActionSpec(dim=23, clip_range=(2**53, 2**53 + 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision loss"):
        ActionSpec(dim=23, scale=2**53 + 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="representable as a finite float"):
        ActionSpec(dim=23, scale=10**400)  # type: ignore[arg-type]
    bad_precision_action = copy.deepcopy(base.action.to_dict())
    bad_precision_action["clip_range"] = [2**53, 2**53 + 1]
    with pytest.raises(ValueError, match="precision loss"):
        ActionSpec.from_dict(bad_precision_action)

    bad_precision_scale_action = copy.deepcopy(base.action.to_dict())
    bad_precision_scale_action["scale"] = 2**53 + 1
    with pytest.raises(ValueError, match="precision loss"):
        ActionSpec.from_dict(bad_precision_scale_action)

    bad_overflow_scale_action = copy.deepcopy(base.action.to_dict())
    bad_overflow_scale_action["scale"] = 10**400
    with pytest.raises(ValueError, match="representable as a finite float"):
        ActionSpec.from_dict(bad_overflow_scale_action)

    # Critic prefix mismatch (swapped equal-width fields only in critic).
    swapped_critic_prefix = _swap_tuple(base.actor_observation.fields, 0, 1) + base.critic_extra_fields
    with pytest.raises(ValueError, match="exact actor_observation field prefix"):
        replace(
            base,
            critic_observation=ObservationSpec(fields=swapped_critic_prefix, dtype=base.critic_observation.dtype),
        )

    # Joint-ordered observation field with wrong dimension.
    bad_joint_field = ObservationField(
        name="joint_pos_rel",
        dim=22,
        unit="rad",
        frame="joint",
        description="Broken joint count.",
        uses_controlled_joint_order=True,
    )
    bad_actor_fields = (
        *base.actor_observation.fields[:3],
        bad_joint_field,
        *base.actor_observation.fields[4:],
    )
    with pytest.raises(ValueError, match="uses controlled joint order"):
        replace(
            base,
            actor_observation=ObservationSpec(fields=bad_actor_fields, dtype="float32"),
            critic_observation=ObservationSpec(
                fields=bad_actor_fields + base.critic_extra_fields,
                dtype="float32",
            ),
        )

    # Corrupted slice / dim metadata (including float/bool types) in deserialized dictionary.
    corrupted = copy.deepcopy(base.to_dict())
    corrupted["actor_observation"]["fields"][0]["slice"] = [0, 4]
    with pytest.raises(ValueError, match="slice mismatch"):
        PolicyIOContract.from_dict(corrupted)

    corrupted_float_dim = copy.deepcopy(base.to_dict())
    corrupted_float_dim["actor_observation"]["dim"] = 78.0
    with pytest.raises(ValueError, match="positive integer"):
        PolicyIOContract.from_dict(corrupted_float_dim)

    corrupted_bool_dim = copy.deepcopy(base.to_dict())
    corrupted_bool_dim["actor_observation"]["dim"] = True
    with pytest.raises(ValueError, match="positive integer"):
        PolicyIOContract.from_dict(corrupted_bool_dim)

    corrupted_bool_slice = copy.deepcopy(base.to_dict())
    corrupted_bool_slice["actor_observation"]["fields"][0]["slice"] = [False, 3]
    with pytest.raises(ValueError, match="non-negative integer"):
        PolicyIOContract.from_dict(corrupted_bool_slice)

    corrupted_float_slice = copy.deepcopy(base.to_dict())
    corrupted_float_slice["actor_observation"]["fields"][0]["slice"] = [0.0, 3]
    with pytest.raises(ValueError, match="non-negative integer"):
        PolicyIOContract.from_dict(corrupted_float_slice)

    corrupted_right_float_slice = copy.deepcopy(base.to_dict())
    corrupted_right_float_slice["actor_observation"]["fields"][0]["slice"] = [0, 3.0]
    with pytest.raises(ValueError, match="non-negative integer"):
        PolicyIOContract.from_dict(corrupted_right_float_slice)

    single_dim_obs = ObservationSpec(
        fields=(
            ObservationField(
                name="scalar_obs",
                dim=1,
                unit="dimensionless",
                frame="base",
                description="Single-element observation for right-endpoint bool check.",
            ),
        ),
        dtype="float32",
    )
    corrupted_right_bool_obs = single_dim_obs.to_dict()
    corrupted_right_bool_obs["fields"][0]["slice"] = [0, True]
    with pytest.raises(ValueError, match="non-negative integer"):
        ObservationSpec.from_dict(corrupted_right_bool_obs)
