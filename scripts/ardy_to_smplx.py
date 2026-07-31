#!/usr/bin/env python3
"""Convert NVIDIA ARDY Core (cskel27) motion to SMPL-X NPZ.

This is an ARDY-specific adaptation of the idea used by
https://github.com/jaraujo98/lafan_to_smplx.

Supported inputs:
  * ARDY GUI session .pkl
  * ARDY Core .npz
  * BVH exported by https://github.com/iremoztrk/ardy2bvh

The script does not use the LAFAN parser because ARDY differs from LAFAN in
three important ways: it has an extra Spine3 joint, toe joints are named
*ToeBase, and ARDY already stores exact parent-relative rotation matrices.

Output follows the common AMASS/SMPL-X NPZ layout:
  trans             [T, 3]
  poses             [T, 55, 3]
  betas             [num_betas]
  gender            scalar string
  mocap_frame_rate  scalar float
It also stores global_orient/body_pose separately for convenient inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# ARDY Core cskel27, copied from the public ardy2bvh skeleton definition.
ARDY_BONES = [
    ("Hips", None),
    ("Spine", "Hips"),
    ("Spine1", "Spine"),
    ("Spine2", "Spine1"),
    ("Spine3", "Spine2"),
    ("Neck", "Spine3"),
    ("Head", "Neck"),
    ("RightShoulder", "Spine3"),
    ("RightArm", "RightShoulder"),
    ("RightForeArm", "RightArm"),
    ("RightHand", "RightForeArm"),
    ("RightHandEnd", "RightHand"),
    ("RightHandThumb1", "RightHand"),
    ("LeftShoulder", "Spine3"),
    ("LeftArm", "LeftShoulder"),
    ("LeftForeArm", "LeftArm"),
    ("LeftHand", "LeftForeArm"),
    ("LeftHandEnd", "LeftHand"),
    ("LeftHandThumb1", "LeftHand"),
    ("RightUpLeg", "Hips"),
    ("RightLeg", "RightUpLeg"),
    ("RightFoot", "RightLeg"),
    ("RightToeBase", "RightFoot"),
    ("LeftUpLeg", "Hips"),
    ("LeftLeg", "LeftUpLeg"),
    ("LeftFoot", "LeftLeg"),
    ("LeftToeBase", "LeftFoot"),
]
ARDY_NAMES = [name for name, _ in ARDY_BONES]
ARDY_NAME_TO_IDX = {name: i for i, name in enumerate(ARDY_NAMES)}
ARDY_PARENTS = np.array(
    [-1 if parent is None else ARDY_NAME_TO_IDX[parent] for _, parent in ARDY_BONES],
    dtype=np.int64,
)

# ARDY cskel27 rest joints in metres, root-relative, Y-up, Z-forward.
ARDY_REST_JOINTS = np.array(
    [
        [0.000000000, 0.000000000, 0.000000000],
        [0.000000000, 0.070989100, -0.047326100],
        [0.000000000, 0.164203318, -0.063762289],
        [0.000000000, 0.258495331, -0.072011823],
        [0.000000000, 0.353147527, -0.072011917],
        [0.000000000, 0.601609551, -0.036517567],
        [0.000000000, 0.729779339, -0.013917897],
        [-0.031994900, 0.525919572, -0.018687292],
        [-0.190902900, 0.525919517, -0.018687292],
        [-0.486338900, 0.525919415, -0.018687292],
        [-0.718990900, 0.525919334, -0.018687292],
        [-0.788602400, 0.525919310, -0.018687292],
        [-0.746835494, 0.507356272, 0.027720424],
        [0.031994900, 0.525919572, -0.018687292],
        [0.190902900, 0.525919572, -0.018687292],
        [0.486338900, 0.525919572, -0.018687292],
        [0.718990900, 0.525919572, -0.018687292],
        [0.788602400, 0.525919572, -0.018687292],
        [0.746835500, 0.507356519, 0.027720424],
        [-0.094918200, -0.027728900, 0.000000000],
        [-0.094918200, -0.439846900, 0.000000000],
        [-0.094918200, -0.895937900, 0.000000000],
        [-0.094918200, -0.954412825, 0.160658266],
        [0.094918200, -0.027728900, 0.000000000],
        [0.094918200, -0.439846900, 0.000000000],
        [0.094918200, -0.895937900, 0.000000000],
        [0.094918200, -0.954412825, 0.160658266],
    ],
    dtype=np.float64,
)


def rest_offsets() -> np.ndarray:
    offsets = ARDY_REST_JOINTS.copy()
    for j, parent in enumerate(ARDY_PARENTS):
        offsets[j] = 0.0 if parent < 0 else ARDY_REST_JOINTS[j] - ARDY_REST_JOINTS[parent]
    return offsets


# First 22 SMPL/SMPL-X body joints and their kinematic parents.
SMPL_BODY_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]
SMPL_BODY_PARENTS = np.array(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
    dtype=np.int64,
)

# ARDY has four spine joints but SMPL-X has three. Mapping SMPL-X spine3 to
# ARDY Spine3, while spine2 maps to Spine1, makes the global-rotation
# difference automatically combine ARDY Spine2 + Spine3.
SMPL_TO_ARDY = {
    "pelvis": "Hips",
    "left_hip": "LeftUpLeg",
    "right_hip": "RightUpLeg",
    "spine1": "Spine",
    "left_knee": "LeftLeg",
    "right_knee": "RightLeg",
    "spine2": "Spine1",
    "left_ankle": "LeftFoot",
    "right_ankle": "RightFoot",
    "spine3": "Spine3",
    "left_foot": "LeftToeBase",
    "right_foot": "RightToeBase",
    "neck": "Neck",
    "left_collar": "LeftShoulder",
    "right_collar": "RightShoulder",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm",
    "left_elbow": "LeftForeArm",
    "right_elbow": "RightForeArm",
    "left_wrist": "LeftHand",
    "right_wrist": "RightHand",
}
SMPL_TO_ARDY_IDX = np.array([ARDY_NAME_TO_IDX[SMPL_TO_ARDY[name]] for name in SMPL_BODY_NAMES], dtype=np.int64)


@dataclass
class Motion:
    local_rot_mats: np.ndarray  # [T, 27, 3, 3]
    root_positions: np.ndarray  # [T, 3], metres
    joint_positions: np.ndarray  # [T, 27, 3], metres
    fps: float
    foot_contacts: np.ndarray | None
    source_kind: str
    source_metadata: dict[str, Any]


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Load the simple numpy-only ARDY session without allowing arbitrary globals."""

    _ALLOWED = {
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module: str, name: str):  # type: ignore[override]
        # Old NumPy pickles may refer to ``numpy.core``.  Resolve those globals
        # explicitly through the current private aliases to avoid deprecation
        # warnings while still refusing every unrelated pickle global.
        if name == "_frombuffer" and module in {"numpy.core.numeric", "numpy._core.numeric"}:
            from numpy._core.numeric import _frombuffer

            return _frombuffer
        if name == "scalar" and module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            from numpy._core.multiarray import scalar

            return scalar
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"Refusing unsafe pickle global: {module}.{name}")


def _squeeze_motion_array(array: Any, expected_ndim: int, name: str) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim == expected_ndim + 1:
        if value.shape[0] != 1:
            raise ValueError(f"{name} contains {value.shape[0]} samples; only batch size 1 is supported")
        value = value[0]
    if value.ndim != expected_ndim:
        raise ValueError(f"{name} must have {expected_ndim} dims after squeezing, got {value.shape}")
    return value


def project_to_rotation_matrices(mats: np.ndarray) -> np.ndarray:
    """Project slightly noisy matrices onto SO(3), vectorised with SVD."""
    shape = mats.shape
    flat = np.asarray(mats, dtype=np.float64).reshape(-1, 3, 3)
    u, _, vt = np.linalg.svd(flat)
    result = u @ vt
    det = np.linalg.det(result)
    bad = det < 0
    if np.any(bad):
        u[bad, :, -1] *= -1
        result[bad] = u[bad] @ vt[bad]
    return result.reshape(shape)


def forward_kinematics(
    local_rot_mats: np.ndarray,
    root_positions: np.ndarray,
    offsets: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ARDY cskel27 FK.

    Returns global rotations and joint positions.
    """
    local = np.asarray(local_rot_mats, dtype=np.float64)
    root = np.asarray(root_positions, dtype=np.float64)
    if local.ndim != 4 or local.shape[1:] != (27, 3, 3):
        raise ValueError(f"Expected local rotations [T,27,3,3], got {local.shape}")
    if root.shape != (local.shape[0], 3):
        raise ValueError(f"Expected roots [{local.shape[0]},3], got {root.shape}")
    off = rest_offsets() if offsets is None else np.asarray(offsets, dtype=np.float64)
    global_rot = np.empty_like(local)
    global_pos = np.empty((local.shape[0], 27, 3), dtype=np.float64)
    for j, parent in enumerate(ARDY_PARENTS):
        if parent < 0:
            global_rot[:, j] = local[:, j]
            global_pos[:, j] = root
        else:
            global_rot[:, j] = global_rot[:, parent] @ local[:, j]
            global_pos[:, j] = global_pos[:, parent] + np.einsum("tij,j->ti", global_rot[:, parent], off[j])
    return global_rot, global_pos


def load_ardy_pkl(path: Path) -> Motion:
    with path.open("rb") as handle:
        data = RestrictedNumpyUnpickler(handle).load()
    if not isinstance(data, dict) or "motion" not in data:
        raise ValueError("This does not look like an ARDY GUI session pickle")
    motion = data["motion"]
    if not isinstance(motion, dict):
        raise ValueError("ARDY pickle field 'motion' is not a dictionary")
    local = _squeeze_motion_array(motion["local_rot_mats"], 4, "local_rot_mats")
    roots = _squeeze_motion_array(motion["root_positions"], 2, "root_positions")
    local = project_to_rotation_matrices(local)
    if "joints_pos" in motion:
        joints = _squeeze_motion_array(motion["joints_pos"], 3, "joints_pos").astype(np.float64)
    else:
        _, joints = forward_kinematics(local, roots)
    contacts = None
    if "foot_contacts" in motion:
        contacts = _squeeze_motion_array(motion["foot_contacts"], 2, "foot_contacts")
    skeleton = data.get("skeleton", {})
    if isinstance(skeleton, dict):
        if skeleton.get("name") not in (None, "cskel27"):
            raise ValueError(f"Expected ARDY Core cskel27, got {skeleton.get('name')!r}")
        if skeleton.get("nbjoints") not in (None, 27):
            raise ValueError(f"Expected 27 joints, got {skeleton.get('nbjoints')!r}")
    fps = float(data.get("model_fps", 20.0))
    metadata = {
        "version": data.get("version"),
        "timestamp": data.get("timestamp"),
        "skeleton": skeleton,
        "prompts": data.get("prompts"),
    }
    return Motion(local, roots.astype(np.float64), joints, fps, contacts, "ardy_pkl", metadata)


def load_ardy_npz(path: Path) -> Motion:
    with np.load(path, allow_pickle=True) as data:
        if "local_rot_mats" not in data or "root_positions" not in data:
            raise ValueError("NPZ must contain local_rot_mats and root_positions")
        local = _squeeze_motion_array(data["local_rot_mats"], 4, "local_rot_mats")
        roots = _squeeze_motion_array(data["root_positions"], 2, "root_positions")
        local = project_to_rotation_matrices(local)
        joints_key = "posed_joints" if "posed_joints" in data else "joints_pos"
        if joints_key in data:
            joints = _squeeze_motion_array(data[joints_key], 3, joints_key).astype(np.float64)
        else:
            _, joints = forward_kinematics(local, roots)
        contacts = None
        if "foot_contacts" in data:
            contacts = _squeeze_motion_array(data["foot_contacts"], 2, "foot_contacts")
        fps = float(data["fps"]) if "fps" in data else 20.0
        metadata = {"text": str(data["text"]) if "text" in data else None}
    return Motion(local, roots.astype(np.float64), joints, fps, contacts, "ardy_npz", metadata)


def _parse_bvh_hierarchy(
    lines: list[str], motion_line: int
) -> tuple[list[str], dict[str, list[str]], dict[str, np.ndarray]]:
    order: list[str] = []
    channels: dict[str, list[str]] = {}
    offsets: dict[str, np.ndarray] = {}
    current_joint: str | None = None
    in_end_site = False
    end_depth = 0

    for raw in lines[1:motion_line]:
        text = raw.strip()
        if text.startswith("ROOT ") or text.startswith("JOINT "):
            current_joint = text.split(maxsplit=1)[1]
            order.append(current_joint)
            in_end_site = False
        elif text == "End Site":
            in_end_site = True
            end_depth = 0
        elif in_end_site:
            if text == "{":
                end_depth += 1
            elif text == "}":
                end_depth -= 1
                if end_depth <= 0:
                    in_end_site = False
            continue
        elif text.startswith("OFFSET ") and current_joint is not None and current_joint not in offsets:
            offsets[current_joint] = np.asarray([float(x) for x in text.split()[1:4]], dtype=np.float64)
        elif text.startswith("CHANNELS ") and current_joint is not None:
            parts = text.split()
            count = int(parts[1])
            channels[current_joint] = parts[2 : 2 + count]

    return order, channels, offsets


def _estimate_bvh_unit_divisor(offsets: dict[str, np.ndarray]) -> float:
    expected = rest_offsets()
    ratios = []
    for name, value in offsets.items():
        if name not in ARDY_NAME_TO_IDX or name == "Hips":
            continue
        j = ARDY_NAME_TO_IDX[name]
        expected_norm = np.linalg.norm(expected[j])
        actual_norm = np.linalg.norm(value)
        if expected_norm > 1e-7 and actual_norm > 1e-7:
            ratios.append(actual_norm / expected_norm)
    if not ratios:
        raise ValueError("Cannot infer BVH units from joint offsets")
    divisor = float(np.median(ratios))
    # Snap the common metre/centimetre/millimetre cases.
    for common in (1.0, 10.0, 100.0, 1000.0):
        if abs(divisor - common) / common < 0.02:
            return common
    return divisor


def load_ardy_bvh(path: Path, unit_divisor: float | None) -> Motion:
    lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    try:
        motion_line = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
    except StopIteration as exc:
        raise ValueError("BVH has no MOTION section") from exc
    order, channels, offsets_dict = _parse_bvh_hierarchy(lines, motion_line)
    missing = sorted(set(ARDY_NAMES) - set(order))
    extra = sorted(set(order) - set(ARDY_NAMES))
    if missing or extra or len(order) != 27:
        raise ValueError(
            "BVH is not the expected ARDY cskel27 hierarchy. "
            f"missing={missing}, extra={extra}, joint_count={len(order)}"
        )
    if motion_line + 3 >= len(lines):
        raise ValueError("BVH MOTION header is incomplete")
    frames = int(lines[motion_line + 1].split(":", 1)[1].strip())
    frame_time = float(lines[motion_line + 2].split(":", 1)[1].strip())
    if frame_time <= 0:
        raise ValueError(f"Invalid BVH frame time: {frame_time}")
    rows = np.asarray(
        [[float(value) for value in line.split()] for line in lines[motion_line + 3 : motion_line + 3 + frames]],
        dtype=np.float64,
    )
    if rows.shape[0] != frames:
        raise ValueError(f"BVH declares {frames} frames but contains {rows.shape[0]}")
    expected_columns = sum(len(channels[name]) for name in order)
    if rows.shape[1] != expected_columns:
        raise ValueError(f"Expected {expected_columns} motion columns, got {rows.shape[1]}")

    divisor = _estimate_bvh_unit_divisor(offsets_dict) if unit_divisor is None else float(unit_divisor)
    if divisor <= 0:
        raise ValueError("BVH unit divisor must be positive")

    local = np.zeros((frames, 27, 3, 3), dtype=np.float64)
    roots = np.zeros((frames, 3), dtype=np.float64)
    cursor = 0
    for name in order:
        ch = channels[name]
        values = rows[:, cursor : cursor + len(ch)]
        cursor += len(ch)
        source_idx = ARDY_NAME_TO_IDX[name]
        position_columns = [i for i, item in enumerate(ch) if item.endswith("position")]
        rotation_columns = [i for i, item in enumerate(ch) if item.endswith("rotation")]
        if position_columns:
            if name != "Hips":
                raise ValueError(f"Unexpected position channels on non-root joint {name}")
            position_by_axis = {ch[i][0].upper(): values[:, i] for i in position_columns}
            roots = np.column_stack([position_by_axis[axis] for axis in "XYZ"]) / divisor
        if len(rotation_columns) != 3:
            raise ValueError(f"Joint {name} must have exactly three rotation channels, got {ch}")
        sequence = "".join(ch[i][0].upper() for i in rotation_columns)
        angles = values[:, rotation_columns]
        local[:, source_idx] = Rotation.from_euler(sequence, angles, degrees=True).as_matrix()

    parsed_offsets = np.zeros((27, 3), dtype=np.float64)
    for name in ARDY_NAMES:
        parsed_offsets[ARDY_NAME_TO_IDX[name]] = offsets_dict[name] / divisor
    local = project_to_rotation_matrices(local)
    _, joints = forward_kinematics(local, roots, parsed_offsets)
    metadata = {
        "bvh_joint_order": order,
        "bvh_unit_divisor": divisor,
        "frame_time": frame_time,
    }
    return Motion(local, roots, joints, 1.0 / frame_time, None, "ardy_bvh", metadata)


def load_motion(path: Path, bvh_unit_divisor: float | None) -> Motion:
    suffix = path.suffix.lower()
    if suffix == ".pkl":
        return load_ardy_pkl(path)
    if suffix == ".npz":
        return load_ardy_npz(path)
    if suffix == ".bvh":
        return load_ardy_bvh(path, bvh_unit_divisor)
    raise ValueError(f"Unsupported input extension {suffix!r}; expected .pkl, .npz, or .bvh")


def global_rotations(local_rot_mats: np.ndarray) -> np.ndarray:
    result = np.empty_like(local_rot_mats)
    for j, parent in enumerate(ARDY_PARENTS):
        result[:, j] = local_rot_mats[:, j] if parent < 0 else result[:, parent] @ local_rot_mats[:, j]
    return result


def yaw_matrix(degrees: float) -> np.ndarray:
    return Rotation.from_euler("Y", degrees, degrees=True).as_matrix()


def map_ardy_to_smpl_rotations(local_rot_mats: np.ndarray, yaw_degrees: float) -> np.ndarray:
    """Return target SMPL-X body rotations [T,22,3,3].

    We map source global rotations to target global rotations and then recover target-local
    rotations. This preserves rotations across skipped joints; specifically, ARDY Spine2 and Spine3
    are combined into SMPL-X spine3.
    """
    source_global = global_rotations(local_rot_mats)
    scene_yaw = yaw_matrix(yaw_degrees)
    source_global = np.einsum("ij,tbjk->tbik", scene_yaw, source_global)
    target_local = np.empty((local_rot_mats.shape[0], 22, 3, 3), dtype=np.float64)
    for target_idx, source_idx in enumerate(SMPL_TO_ARDY_IDX):
        target_parent = SMPL_BODY_PARENTS[target_idx]
        if target_parent < 0:
            target_local[:, target_idx] = source_global[:, source_idx]
        else:
            source_parent_idx = SMPL_TO_ARDY_IDX[target_parent]
            target_local[:, target_idx] = (
                np.swapaxes(source_global[:, source_parent_idx], -1, -2) @ source_global[:, source_idx]
            )
    return project_to_rotation_matrices(target_local)


def mapped_source_positions(motion: Motion, yaw_degrees: float) -> np.ndarray:
    positions = motion.joint_positions[:, SMPL_TO_ARDY_IDX].astype(np.float64)
    scene_yaw = yaw_matrix(yaw_degrees)
    return np.einsum("ij,tbj->tbi", scene_yaw, positions)


def initial_parameters(motion: Motion, yaw_degrees: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_local = map_ardy_to_smpl_rotations(motion.local_rot_mats, yaw_degrees)
    rotvec = Rotation.from_matrix(target_local.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 22, 3)
    global_orient = rotvec[:, 0]
    body_pose = rotvec[:, 1:].reshape(rotvec.shape[0], 63)
    # Temporary translation. It is corrected to pelvis alignment after the body
    # model has been loaded.
    source_positions = mapped_source_positions(motion, yaw_degrees)
    transl = source_positions[:, 0].copy()
    return global_orient, body_pose, transl


def load_smplx_model(
    model_path: Path,
    gender: str,
    ext: str,
    num_betas: int,
    device: str,
):
    try:
        import smplx
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch and smplx before conversion: pip install torch smplx") from exc
    if not model_path.exists():
        raise FileNotFoundError(f"SMPL-X model path does not exist: {model_path}")
    torch_device = torch.device(device)
    model = smplx.create(
        model_path=str(model_path),
        model_type="smplx",
        gender=gender,
        ext=ext,
        use_pca=False,
        flat_hand_mean=True,
        num_betas=num_betas,
        batch_size=1,
    ).to(torch_device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, torch, torch_device


def _smpl_forward_joints(model, torch, device, betas, global_orient, body_pose, transl):
    t = global_orient.shape[0]
    dtype = torch.float32
    zeros3 = torch.zeros((t, 3), dtype=dtype, device=device)
    zeros45 = torch.zeros((t, 45), dtype=dtype, device=device)
    zeros10 = torch.zeros((t, 10), dtype=dtype, device=device)
    output = model(
        betas=betas.expand(t, -1),
        global_orient=global_orient,
        body_pose=body_pose,
        transl=transl,
        jaw_pose=zeros3,
        leye_pose=zeros3,
        reye_pose=zeros3,
        left_hand_pose=zeros45,
        right_hand_pose=zeros45,
        expression=zeros10,
        return_verts=False,
    )
    return output.joints[:, :22]


def fit_betas_to_ardy_rest(model, torch, device, num_betas: int, steps: int, learning_rate: float):
    if steps <= 0:
        return torch.zeros((1, num_betas), dtype=torch.float32, device=device)
    target = torch.as_tensor(ARDY_REST_JOINTS[SMPL_TO_ARDY_IDX], dtype=torch.float32, device=device)
    target = target - target[0:1]
    beta_var = torch.nn.Parameter(torch.zeros((1, num_betas), dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([beta_var], lr=learning_rate)
    zero_global = torch.zeros((1, 3), dtype=torch.float32, device=device)
    zero_body = torch.zeros((1, 63), dtype=torch.float32, device=device)
    zero_trans = torch.zeros((1, 3), dtype=torch.float32, device=device)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = _smpl_forward_joints(model, torch, device, beta_var, zero_global, zero_body, zero_trans)[0]
        pred = pred - pred[0:1]
        # End effectors receive a little more weight than central spine joints.
        weights = torch.ones((22, 1), dtype=torch.float32, device=device)
        weights[[7, 8, 10, 11, 15, 20, 21]] = 2.0
        loss_shape = (((pred - target) ** 2) * weights).mean()
        loss_reg = 1e-3 * (beta_var**2).mean()
        (loss_shape + loss_reg).backward()
        optimizer.step()
        with torch.no_grad():
            beta_var.clamp_(-3.0, 3.0)
    return beta_var.detach()


def align_translation_to_pelvis(model, torch, device, betas, global_orient_np, body_pose_np, source_positions_np):
    with torch.no_grad():
        global_orient = torch.as_tensor(global_orient_np, dtype=torch.float32, device=device)
        body_pose = torch.as_tensor(body_pose_np, dtype=torch.float32, device=device)
        zeros = torch.zeros((global_orient.shape[0], 3), dtype=torch.float32, device=device)
        joints = _smpl_forward_joints(model, torch, device, betas, global_orient, body_pose, zeros)
        source_pelvis = torch.as_tensor(source_positions_np[:, 0], dtype=torch.float32, device=device)
        transl = source_pelvis - joints[:, 0]
    return transl.cpu().numpy()


def refine_parameters(
    model,
    torch,
    device,
    betas,
    global_orient_np: np.ndarray,
    body_pose_np: np.ndarray,
    transl_np: np.ndarray,
    source_positions_np: np.ndarray,
    steps: int,
    learning_rate: float,
):
    if steps <= 0:
        return global_orient_np, body_pose_np, transl_np
    global_init = torch.as_tensor(global_orient_np, dtype=torch.float32, device=device)
    body_init = torch.as_tensor(body_pose_np, dtype=torch.float32, device=device)
    trans_init = torch.as_tensor(transl_np, dtype=torch.float32, device=device)
    target = torch.as_tensor(source_positions_np, dtype=torch.float32, device=device)
    global_var = torch.nn.Parameter(global_init.clone())
    body_var = torch.nn.Parameter(body_init.clone())
    trans_var = torch.nn.Parameter(trans_init.clone())
    optimizer = torch.optim.Adam([global_var, body_var, trans_var], lr=learning_rate)
    weights = torch.ones((1, 22, 1), dtype=torch.float32, device=device)
    weights[:, [7, 8, 10, 11, 15, 20, 21]] = 2.0

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = _smpl_forward_joints(model, torch, device, betas, global_var, body_var, trans_var)
        joint_loss = (((pred - target) ** 2) * weights).mean()
        pose_prior = ((body_var - body_init) ** 2).mean() + 0.25 * ((global_var - global_init) ** 2).mean()
        trans_prior = ((trans_var - trans_init) ** 2).mean()
        if body_var.shape[0] >= 3:
            body_acc = body_var[2:] - 2.0 * body_var[1:-1] + body_var[:-2]
            trans_acc = trans_var[2:] - 2.0 * trans_var[1:-1] + trans_var[:-2]
            temporal = body_acc.square().mean() + 5.0 * trans_acc.square().mean()
        else:
            temporal = torch.zeros((), dtype=torch.float32, device=device)
        loss = joint_loss + 0.01 * pose_prior + 0.01 * trans_prior + 0.002 * temporal
        loss.backward()
        optimizer.step()
        if steps >= 10 and (step + 1) % max(1, steps // 5) == 0:
            print(
                f"  refine {step + 1:4d}/{steps}: total={loss.item():.6f}, "
                f"joint_rmse={math.sqrt(max(joint_loss.item(), 0.0)) * 100.0:.2f} cm"
            )
    return (
        global_var.detach().cpu().numpy(),
        body_var.detach().cpu().numpy(),
        trans_var.detach().cpu().numpy(),
    )


def evaluate_mpjpe(
    model, torch, device, betas, global_orient_np, body_pose_np, transl_np, source_positions_np
) -> float:
    with torch.no_grad():
        pred = _smpl_forward_joints(
            model,
            torch,
            device,
            betas,
            torch.as_tensor(global_orient_np, dtype=torch.float32, device=device),
            torch.as_tensor(body_pose_np, dtype=torch.float32, device=device),
            torch.as_tensor(transl_np, dtype=torch.float32, device=device),
        )
        target = torch.as_tensor(source_positions_np, dtype=torch.float32, device=device)
        mpjpe = torch.linalg.norm(pred - target, dim=-1).mean()
    return float(mpjpe.cpu())


def build_full_pose(global_orient: np.ndarray, body_pose: np.ndarray) -> np.ndarray:
    t = global_orient.shape[0]
    full = np.zeros((t, 55, 3), dtype=np.float32)
    full[:, 0] = global_orient.astype(np.float32)
    full[:, 1:22] = body_pose.reshape(t, 21, 3).astype(np.float32)
    # 22 jaw, 23 left eye, 24 right eye, 25:40 left hand, 40:55 right hand remain zero.
    return full


def inspect_motion(motion: Motion, path: Path) -> None:
    print(f"Input: {path}")
    print(f"Type: {motion.source_kind}")
    print(f"Frames: {motion.local_rot_mats.shape[0]}")
    print(f"FPS: {motion.fps:g}")
    print(f"Duration: {motion.local_rot_mats.shape[0] / motion.fps:.3f} s")
    print(f"Skeleton: cskel27 ({motion.local_rot_mats.shape[1]} joints)")
    print(f"Root first: {motion.root_positions[0].tolist()} m")
    print(f"Root last:  {motion.root_positions[-1].tolist()} m")
    print(
        f"Foot contacts: {'yes ' + str(motion.foot_contacts.shape) if motion.foot_contacts is not None else 'not available'}"
    )
    if motion.source_kind == "ardy_bvh":
        print(f"Detected BVH unit divisor: {motion.source_metadata['bvh_unit_divisor']:g}")
    print("SMPL-X mapping:")
    for target, source in SMPL_TO_ARDY.items():
        marker = " (merges skipped Spine2)" if target == "spine3" else ""
        print(f"  {target:16s} <- {source}{marker}")


def _validate_npz_path(path: Path, label: str) -> Path:
    if path.suffix.lower() != ".npz":
        raise ValueError(f"{label} must end with .npz: {path}")
    return path


def _save_npz(path: Path, payload: dict[str, Any]) -> None:
    _validate_npz_path(path, "Output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _fit_beta_count(betas: np.ndarray, target_count: int, label: str) -> np.ndarray:
    """Return exactly ``target_count`` beta coefficients by padding or truncating."""
    values = np.asarray(betas, dtype=np.float32).reshape(-1)
    if target_count <= 0:
        raise ValueError(f"{label} beta count must be positive, got {target_count}")
    if values.size < target_count:
        values = np.pad(values, (0, target_count - values.size), mode="constant")
    elif values.size > target_count:
        print(f"WARNING: {label} uses {target_count} betas; truncating {values.size} input coefficients")
        values = values[:target_count]
    return values.astype(np.float32, copy=False)


def _world_yup_to_zup(
    trans: np.ndarray,
    root_orient: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert world translation and root orientation from Y-up to Z-up.

    ARDY / source SMPL-X world axes:
      X = left/right, Y = up, Z = forward

    Target Blender/GMR world axes:
      X = left/right, Y = back/forward, Z = up

    The +90 degree X rotation maps [x, y, z] -> [x, -z, y].
    Only the world-space root transform changes; body-local joint rotations stay
    unchanged.
    """
    trans_array = np.asarray(trans, dtype=np.float32)
    root_array = np.asarray(root_orient, dtype=np.float32)
    if trans_array.ndim != 2 or trans_array.shape[1] != 3:
        raise ValueError(f"trans must have shape [T,3], got {trans_array.shape}")
    if root_array.shape != trans_array.shape:
        raise ValueError(f"root_orient must have shape {trans_array.shape}, got {root_array.shape}")

    coord_matrix = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
    trans_zup = (coord_matrix @ trans_array.T).T.astype(np.float32)
    root_rotation = Rotation.from_rotvec(root_array)
    root_zup = Rotation.from_matrix(coord_matrix[None, :, :] @ root_rotation.as_matrix()).as_rotvec().astype(np.float32)
    return trans_zup, root_zup


def build_standard_payload(
    motion: Motion,
    gender: str,
    betas_np: np.ndarray,
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    yaw_degrees: float,
) -> dict[str, Any]:
    full_pose = build_full_pose(global_orient, body_pose)
    pose_hand = np.zeros((full_pose.shape[0], 90), dtype=np.float32)
    pose_jaw = np.zeros((full_pose.shape[0], 3), dtype=np.float32)
    pose_eye = np.zeros((full_pose.shape[0], 6), dtype=np.float32)
    fps = np.asarray(motion.fps, dtype=np.float32)
    payload: dict[str, Any] = {
        "trans": transl.astype(np.float32),
        # Same unflattened layout emitted by jaraujo98/lafan_to_smplx.
        "poses": full_pose,
        # Extra aliases make the file easier to consume as AMASS-style SMPL-X.
        "poses_flat": full_pose.reshape(full_pose.shape[0], -1),
        "root_orient": global_orient.astype(np.float32),
        "pose_body": body_pose.astype(np.float32),
        "pose_hand": pose_hand,
        "pose_jaw": pose_jaw,
        "pose_eye": pose_eye,
        "betas": betas_np.astype(np.float32).reshape(-1),
        "num_betas": np.asarray(betas_np.size, dtype=np.int32),
        "gender": np.asarray(gender),
        "surface_model_type": np.asarray("smplx"),
        # Keep both spellings because different consumers use different keys.
        "mocap_frame_rate": fps,
        "mocap_framerate": fps,
        "mocap_time_length": np.asarray(full_pose.shape[0] / motion.fps, dtype=np.float32),
        "global_orient": global_orient.astype(np.float32),
        "body_pose": body_pose.astype(np.float32),
        "source_format": np.asarray(motion.source_kind),
        "source_joint_names": np.asarray(ARDY_NAMES),
        "smplx_body_joint_names": np.asarray(SMPL_BODY_NAMES),
        "yaw_degrees": np.asarray(yaw_degrees, dtype=np.float32),
        "coordinate_system": np.asarray("ardy_y_up_z_forward"),
        "metadata_json": np.asarray(json.dumps(motion.source_metadata, ensure_ascii=False, default=str)),
    }
    if motion.foot_contacts is not None:
        payload["foot_contacts"] = np.asarray(motion.foot_contacts)
    return payload


def save_standard_output(output_path: Path, payload: dict[str, Any]) -> None:
    _save_npz(output_path, payload)


def save_blender_zup_output(
    output_path: Path,
    standard_payload: dict[str, Any],
    blender_num_betas: int,
) -> None:
    """Save a compact Blender SMPL-X add-on compatible Z-up sequence."""
    poses = np.asarray(standard_payload["poses_flat"], dtype=np.float32).copy()
    trans = np.asarray(standard_payload["trans"], dtype=np.float32)
    root = np.asarray(standard_payload["root_orient"], dtype=np.float32)
    trans_zup, root_zup = _world_yup_to_zup(trans, root)
    poses[:, :3] = root_zup

    betas = _fit_beta_count(np.asarray(standard_payload["betas"]), blender_num_betas, "Blender")
    fps = np.asarray(standard_payload["mocap_frame_rate"], dtype=np.float32)
    payload: dict[str, Any] = {
        "poses": poses,  # [T, 165]
        "trans": trans_zup,  # [T, 3]
        "betas": betas,  # usually [10]
        "gender": np.asarray(standard_payload["gender"]),
        "mocap_frame_rate": fps,
        "mocap_framerate": fps,
        "surface_model_type": np.asarray("smplx"),
        "coordinate_system": np.asarray("blender_z_up"),
        "source_coordinate_system": np.asarray("ardy_y_up_z_forward"),
        "coordinate_rotation_x_degrees": np.asarray(90.0, dtype=np.float32),
    }
    _save_npz(output_path, payload)


def save_gmr_zup_output(
    output_path: Path,
    standard_payload: dict[str, Any],
    gmr_num_betas: int,
) -> None:
    """Save a full SMPL-X payload adapted for GMR/MuJoCo Z-up consumers."""
    payload: dict[str, Any] = {
        key: value.copy() if isinstance(value, np.ndarray) else value for key, value in standard_payload.items()
    }

    trans = np.asarray(payload["trans"], dtype=np.float32)
    root = np.asarray(payload["root_orient"], dtype=np.float32)
    trans_zup, root_zup = _world_yup_to_zup(trans, root)

    full_pose = np.asarray(payload["poses"], dtype=np.float32).copy()
    if full_pose.ndim != 3 or full_pose.shape[1:] != (55, 3):
        raise ValueError(f"standard poses must have shape [T,55,3], got {full_pose.shape}")
    full_pose[:, 0, :] = root_zup

    poses_flat = np.asarray(payload["poses_flat"], dtype=np.float32).copy()
    if poses_flat.ndim != 2 or poses_flat.shape[1] != 165:
        raise ValueError(f"standard poses_flat must have shape [T,165], got {poses_flat.shape}")
    poses_flat[:, :3] = root_zup

    payload["trans"] = trans_zup
    payload["root_orient"] = root_zup
    payload["global_orient"] = root_zup.copy()
    payload["poses"] = full_pose
    payload["poses_flat"] = poses_flat
    payload["betas"] = _fit_beta_count(np.asarray(payload["betas"]), gmr_num_betas, "GMR")
    payload["num_betas"] = np.asarray(gmr_num_betas, dtype=np.int32)
    payload["coordinate_system"] = np.asarray("z_up")
    payload["source_coordinate_system"] = np.asarray("ardy_y_up_z_forward")
    payload["coordinate_rotation_x_degrees"] = np.asarray(90.0, dtype=np.float32)
    _save_npz(output_path, payload)


def _derived_output_path(base_output: Path, tag: str) -> Path:
    return base_output.with_name(f"{base_output.stem}_{tag}.npz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Convert ARDY Core PKL/NPZ/BVH motion to SMPL-X and optionally export Blender/GMR Z-up variants")
    )
    parser.add_argument("input", type=Path, help="ARDY .pkl/.npz or ardy2bvh .bvh")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Standard SMPL-X .npz path")
    parser.add_argument(
        "--export",
        choices=["none", "blender", "gmr", "both"],
        default="none",
        help=(
            "Optional derived outputs: none (default), blender, gmr, or both. The standard SMPL-X file is always saved."
        ),
    )
    parser.add_argument(
        "--blender-output",
        type=Path,
        default=None,
        help="Custom Blender Z-up output path; also enables Blender export",
    )
    parser.add_argument(
        "--gmr-output",
        type=Path,
        default=None,
        help="Custom GMR Z-up output path; also enables GMR export",
    )
    parser.add_argument(
        "--blender-num-betas",
        type=int,
        default=10,
        help="Number of shape coefficients stored in Blender output (default: 10)",
    )
    parser.add_argument(
        "--gmr-num-betas",
        type=int,
        default=16,
        help="Number of shape coefficients stored in GMR output (default: 16)",
    )
    parser.add_argument(
        "--smplx-model-path",
        type=Path,
        default=None,
        help='Folder containing the "smplx" model directory, as expected by smplx.create',
    )
    parser.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral")
    parser.add_argument("--model-ext", choices=["npz", "pkl"], default="npz")
    parser.add_argument("--num-betas", type=int, default=10)
    parser.add_argument(
        "--bvh-unit-divisor",
        type=float,
        default=None,
        help="Divide BVH positions by this value; omit for automatic detection",
    )
    parser.add_argument(
        "--yaw-deg",
        type=float,
        default=0.0,
        help="Rotate the complete motion around world Y; use 180 if the character faces backward",
    )
    parser.add_argument(
        "--fit-betas-steps", type=int, default=0, help="Optional rest-skeleton shape fitting iterations"
    )
    parser.add_argument("--fit-betas-lr", type=float, default=0.05)
    parser.add_argument("--refine-steps", type=int, default=0, help="Optional joint-position refinement iterations")
    parser.add_argument("--refine-lr", type=float, default=0.01)
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device, usually cuda or cpu; falls back to cpu when CUDA is unavailable",
    )
    parser.add_argument(
        "--inspect-only", action="store_true", help="Validate and print the input without loading SMPL-X"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        motion = load_motion(args.input, args.bvh_unit_divisor)
        inspect_motion(motion, args.input)
        if args.inspect_only:
            return 0
        if args.smplx_model_path is None:
            raise ValueError("--smplx-model-path is required unless --inspect-only is used")
        if args.num_betas <= 0:
            raise ValueError("--num-betas must be positive")
        if args.blender_num_betas <= 0:
            raise ValueError("--blender-num-betas must be positive")
        if args.gmr_num_betas <= 0:
            raise ValueError("--gmr-num-betas must be positive")

        output = args.output or args.input.with_name(args.input.stem + "_smplx.npz")
        _validate_npz_path(output, "Standard output path")

        export_blender = args.export in {"blender", "both"} or args.blender_output is not None
        export_gmr = args.export in {"gmr", "both"} or args.gmr_output is not None
        blender_output = args.blender_output or _derived_output_path(output, "blender_zup")
        gmr_output = args.gmr_output or _derived_output_path(output, "gmr_zup")
        if export_blender:
            _validate_npz_path(blender_output, "Blender output path")
        if export_gmr:
            _validate_npz_path(gmr_output, "GMR output path")

        selected_paths = [("standard", output.resolve())]
        if export_blender:
            selected_paths.append(("Blender", blender_output.resolve()))
        if export_gmr:
            selected_paths.append(("GMR", gmr_output.resolve()))
        resolved_only = [item[1] for item in selected_paths]
        if len(set(resolved_only)) != len(resolved_only):
            details = ", ".join(f"{label}={path}" for label, path in selected_paths)
            raise ValueError(f"Output paths must be different: {details}")

        requested_device = args.device
        if requested_device.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    print("CUDA is not available; using CPU")
                    requested_device = "cpu"
            except ImportError:
                pass
        model, torch, device = load_smplx_model(
            args.smplx_model_path, args.gender, args.model_ext, args.num_betas, requested_device
        )
        print(f"SMPL-X device: {device}")
        global_orient, body_pose, _ = initial_parameters(motion, args.yaw_deg)
        source_positions = mapped_source_positions(motion, args.yaw_deg)

        betas = fit_betas_to_ardy_rest(model, torch, device, args.num_betas, args.fit_betas_steps, args.fit_betas_lr)
        if args.fit_betas_steps > 0:
            print("Fitted betas:", betas.cpu().numpy().round(5).tolist())
        transl = align_translation_to_pelvis(model, torch, device, betas, global_orient, body_pose, source_positions)
        before = evaluate_mpjpe(model, torch, device, betas, global_orient, body_pose, transl, source_positions)
        print(f"Initial mapped-joint MPJPE: {before * 100.0:.2f} cm")

        global_orient, body_pose, transl = refine_parameters(
            model,
            torch,
            device,
            betas,
            global_orient,
            body_pose,
            transl,
            source_positions,
            args.refine_steps,
            args.refine_lr,
        )
        after = evaluate_mpjpe(model, torch, device, betas, global_orient, body_pose, transl, source_positions)
        if args.refine_steps > 0:
            print(f"Refined mapped-joint MPJPE: {after * 100.0:.2f} cm")

        standard_payload = build_standard_payload(
            motion,
            args.gender,
            betas.detach().cpu().numpy(),
            global_orient,
            body_pose,
            transl,
            args.yaw_deg,
        )
        save_standard_output(output, standard_payload)
        print(f"Saved standard SMPL-X: {output.resolve()}")

        if export_blender:
            save_blender_zup_output(blender_output, standard_payload, args.blender_num_betas)
            print(f"Saved Blender Z-up:    {blender_output.resolve()}")

        if export_gmr:
            save_gmr_zup_output(gmr_output, standard_payload, args.gmr_num_betas)
            print(f"Saved GMR Z-up:        {gmr_output.resolve()}")

        print("Output summary:")
        print(f"  frames: {global_orient.shape[0]}")
        print(f"  trans: {transl.shape}")
        print(f"  standard poses: {(global_orient.shape[0], 55, 3)}")
        print(f"  fps: {motion.fps:g}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
