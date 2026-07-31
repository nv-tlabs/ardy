#!/usr/bin/env python3
"""Directly visualize an SMPL-X motion in MuJoCo.

This script does NOT retarget the motion to a robot.
It evaluates the SMPL-X model, extracts the first 22 body joints,
converts ARDY/SMPL-X Y-up coordinates to MuJoCo Z-up coordinates,
and draws joints and bones as custom MuJoCo visualization geoms.

Example:
python view_smplx_mujoco.py \
  --motion walk_from_pkl_smplx.npz \
  --model-dir /path/to/body_models \
  --model-ext npz \
  --coords y_up \
  --loop
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import smplx
import torch

BODY_JOINT_NAMES = [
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

# Parent indices for the first 22 SMPL-X body joints.
BODY_PARENTS = np.asarray(
    [
        -1,  # pelvis
        0,  # left_hip
        0,  # right_hip
        0,  # spine1
        1,  # left_knee
        2,  # right_knee
        3,  # spine2
        4,  # left_ankle
        5,  # right_ankle
        6,  # spine3
        7,  # left_foot
        8,  # right_foot
        9,  # neck
        9,  # left_collar
        9,  # right_collar
        12,  # head
        13,  # left_shoulder
        14,  # right_shoulder
        16,  # left_elbow
        17,  # right_elbow
        18,  # left_wrist
        19,  # right_wrist
    ],
    dtype=np.int32,
)


def scalar_from_npz(data: dict[str, np.ndarray], *names: str, default: float) -> float:
    for name in names:
        if name in data:
            return float(np.asarray(data[name]).reshape(()))
    return float(default)


def load_motion(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Motion file not found: {path}")

    with np.load(path, allow_pickle=True) as loaded:
        data = {key: loaded[key] for key in loaded.files}

    if "root_orient" in data:
        root_orient = np.asarray(data["root_orient"], dtype=np.float32)
    elif "global_orient" in data:
        root_orient = np.asarray(data["global_orient"], dtype=np.float32)
    elif "poses_flat" in data:
        root_orient = np.asarray(data["poses_flat"], dtype=np.float32)[:, :3]
    elif "poses" in data:
        poses = np.asarray(data["poses"], dtype=np.float32)
        if poses.ndim == 3:
            root_orient = poses[:, 0, :]
        elif poses.ndim == 2:
            root_orient = poses[:, :3]
        else:
            raise ValueError(f"Unsupported poses shape: {poses.shape}")
    else:
        raise KeyError("Cannot find root_orient/global_orient/poses in the motion file.")

    if "pose_body" in data:
        body_pose = np.asarray(data["pose_body"], dtype=np.float32)
    elif "body_pose" in data:
        body_pose = np.asarray(data["body_pose"], dtype=np.float32)
    elif "poses_flat" in data:
        body_pose = np.asarray(data["poses_flat"], dtype=np.float32)[:, 3:66]
    elif "poses" in data:
        poses = np.asarray(data["poses"], dtype=np.float32)
        if poses.ndim == 3:
            body_pose = poses[:, 1:22, :].reshape(poses.shape[0], 63)
        elif poses.ndim == 2:
            body_pose = poses[:, 3:66]
        else:
            raise ValueError(f"Unsupported poses shape: {poses.shape}")
    else:
        raise KeyError("Cannot find pose_body/body_pose/poses in the motion file.")

    if "trans" not in data:
        raise KeyError("Cannot find trans in the motion file.")
    trans = np.asarray(data["trans"], dtype=np.float32)

    if "betas" not in data:
        raise KeyError("Cannot find betas in the motion file.")
    betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)

    frame_count = root_orient.shape[0]
    if body_pose.shape != (frame_count, 63):
        raise ValueError(f"body_pose must be ({frame_count}, 63), got {body_pose.shape}")
    if trans.shape != (frame_count, 3):
        raise ValueError(f"trans must be ({frame_count}, 3), got {trans.shape}")

    fps = scalar_from_npz(
        data,
        "mocap_frame_rate",
        "mocap_framerate",
        default=20.0,
    )
    if fps <= 0:
        raise ValueError(f"Invalid FPS: {fps}")

    return data, root_orient, body_pose, trans, fps


def evaluate_smplx_joints(
    model_dir: Path,
    model_ext: str,
    gender: str,
    root_orient: np.ndarray,
    body_pose: np.ndarray,
    trans: np.ndarray,
    betas: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    frame_count = root_orient.shape[0]

    # The generated ARDY file currently contains 10 fitted beta coefficients.
    # Keep the first 10 so it matches the conversion setup.
    betas = betas[:10]
    betas_batch = np.repeat(betas[None, :], frame_count, axis=0)

    body_model = smplx.create(
        model_path=str(model_dir),
        model_type="smplx",
        gender=gender,
        ext=model_ext,
        use_pca=False,
        flat_hand_mean=True,
        num_betas=10,
        num_expression_coeffs=10,
        batch_size=frame_count,
    ).to(device)
    body_model.eval()

    with torch.no_grad():
        output = body_model(
            global_orient=torch.from_numpy(root_orient).to(device),
            body_pose=torch.from_numpy(body_pose).to(device),
            transl=torch.from_numpy(trans).to(device),
            betas=torch.from_numpy(betas_batch).to(device),
            return_verts=False,
        )

    joints = output.joints[:, :22, :].detach().cpu().numpy().astype(np.float64)
    return joints


def convert_coordinates(joints: np.ndarray, coords: str) -> np.ndarray:
    if coords == "z_up":
        return joints.copy()

    if coords != "y_up":
        raise ValueError(f"Unsupported coordinate system: {coords}")

    # ARDY / source SMPL-X:
    #   X = left/right, Y = up, Z = forward
    #
    # MuJoCo:
    #   X/Y = ground plane, Z = up
    #
    # Rotation +90 degrees around X:
    #   [x, y, z] -> [x, -z, y]
    result = joints.copy()
    result[..., 0] = joints[..., 0]
    result[..., 1] = -joints[..., 2]
    result[..., 2] = joints[..., 1]
    return result


def add_sphere(scene, position: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("MuJoCo user scene has no free geometry slots.")

    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.asarray([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(position, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_capsule(
    scene,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("MuJoCo user scene has no free geometry slots.")

    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        float(radius),
        np.asarray(start, dtype=np.float64),
        np.asarray(end, dtype=np.float64),
    )
    scene.ngeom += 1


def build_empty_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    xml = """
    <mujoco model="smplx_direct_viewer">
      <compiler angle="radian"/>
      <option timestep="0.01" gravity="0 0 -9.81"/>
      <visual>
        <headlight ambient="0.35 0.35 0.35" diffuse="0.65 0.65 0.65"/>
        <rgba haze="0.15 0.20 0.25 1"/>
        <global azimuth="135" elevation="-18"/>
      </visual>
      <worldbody>
        <light pos="0 0 5" dir="0 0 -1"/>
        <geom
          name="ground"
          type="plane"
          size="30 30 0.1"
          rgba="0.30 0.35 0.40 1"
          friction="1 0.005 0.0001"
        />
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Directly display an SMPL-X motion as a joint/capsule body in MuJoCo.")
    parser.add_argument("--motion", type=Path, required=True, help="SMPL-X .npz motion file")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing smplx/SMPLX_NEUTRAL.npz",
    )
    parser.add_argument("--model-ext", choices=("npz", "pkl"), default="npz")
    parser.add_argument("--gender", choices=("neutral", "male", "female"), default="neutral")
    parser.add_argument(
        "--coords",
        choices=("y_up", "z_up"),
        default="y_up",
        help="Use y_up for walk_from_pkl_smplx.npz; use z_up for an already converted Blender file.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--joint-radius", type=float, default=0.035)
    parser.add_argument("--bone-radius", type=float, default=0.025)
    parser.add_argument("--camera-distance", type=float, default=3.0)
    parser.add_argument("--loop", action="store_true", help="Loop the motion until the window is closed")
    parser.add_argument(
        "--no-follow-camera",
        action="store_true",
        help="Do not make the camera follow the pelvis",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, root_orient, body_pose, trans, fps = load_motion(args.motion)
    betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)

    print(f"Motion: {args.motion.resolve()}")
    print(f"Frames: {root_orient.shape[0]}")
    print(f"FPS: {fps:g}")
    print(f"Duration: {root_orient.shape[0] / fps:.3f} s")
    print(f"Device: {device}")
    print(f"Input coordinates: {args.coords}")
    print("Evaluating SMPL-X joints...")

    joints = evaluate_smplx_joints(
        model_dir=args.model_dir,
        model_ext=args.model_ext,
        gender=args.gender,
        root_orient=root_orient,
        body_pose=body_pose,
        trans=trans,
        betas=betas,
        device=device,
    )
    joints = convert_coordinates(joints, args.coords)

    print("SMPL-X joints ready:", joints.shape)
    print("Opening MuJoCo viewer...")

    model, mj_data = build_empty_scene()

    joint_rgba = np.asarray([0.95, 0.55, 0.15, 1.0], dtype=np.float32)
    bone_rgba = np.asarray([0.55, 0.75, 0.95, 1.0], dtype=np.float32)
    pelvis_rgba = np.asarray([0.95, 0.25, 0.20, 1.0], dtype=np.float32)

    frame_count = joints.shape[0]
    frame_index = 0
    frame_duration = 1.0 / fps

    with mujoco.viewer.launch_passive(
        model,
        mj_data,
        show_left_ui=False,
        show_right_ui=True,
    ) as viewer:
        with viewer.lock():
            viewer.cam.distance = args.camera_distance
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -15.0
            viewer.cam.lookat[:] = joints[0, 0]

        while viewer.is_running():
            frame_start = time.perf_counter()
            frame_joints = joints[frame_index]

            with viewer.lock():
                viewer.user_scn.ngeom = 0

                # Draw bones first.
                for child_index, parent_index in enumerate(BODY_PARENTS):
                    if parent_index < 0:
                        continue
                    add_capsule(
                        viewer.user_scn,
                        frame_joints[parent_index],
                        frame_joints[child_index],
                        args.bone_radius,
                        bone_rgba,
                    )

                # Draw joints.
                for joint_index, position in enumerate(frame_joints):
                    rgba = pelvis_rgba if joint_index == 0 else joint_rgba
                    radius = args.joint_radius * (1.25 if joint_index == 0 else 1.0)
                    add_sphere(viewer.user_scn, position, radius, rgba)

                if not args.no_follow_camera:
                    viewer.cam.lookat[:] = frame_joints[0]

            viewer.sync()

            frame_index += 1
            if frame_index >= frame_count:
                if args.loop:
                    frame_index = 0
                else:
                    break

            elapsed = time.perf_counter() - frame_start
            sleep_time = frame_duration - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    print("Viewer closed.")


if __name__ == "__main__":
    main()
