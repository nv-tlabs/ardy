# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic metrics for comparing generated motion outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _array(motion: Mapping[str, object], key: str, ndim: int) -> np.ndarray:
    if key not in motion:
        raise ValueError(f"Motion is missing required array {key!r}.")
    value = np.asarray(motion[key], dtype=np.float64)
    if value.ndim != ndim:
        raise ValueError(f"{key!r} must have {ndim} dimensions, got shape {value.shape}.")
    if not np.isfinite(value).all():
        raise ValueError(f"{key!r} contains non-finite values.")
    return value


def _matching_arrays(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    key: str,
    ndim: int,
) -> tuple[np.ndarray, np.ndarray]:
    ref = _array(reference, key, ndim)
    cand = _array(candidate, key, ndim)
    if ref.shape != cand.shape:
        raise ValueError(f"{key!r} shapes differ: reference {ref.shape}, candidate {cand.shape}.")
    return ref, cand


def cosine_similarity(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return flattened cosine similarity with defined behavior for zero vectors."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if ref.shape != cand.shape:
        raise ValueError(f"Array shapes differ: reference {ref.shape}, candidate {cand.shape}.")
    ref_norm = np.linalg.norm(ref)
    cand_norm = np.linalg.norm(cand)
    if ref_norm == 0.0 or cand_norm == 0.0:
        return 1.0 if ref_norm == cand_norm else 0.0
    return float(np.dot(ref, cand) / (ref_norm * cand_norm))


def _jerk_rms(posed_joints: np.ndarray) -> float:
    if posed_joints.shape[0] < 4:
        return 0.0
    jerk = np.diff(posed_joints, n=3, axis=0)
    return float(np.sqrt(np.mean(np.square(jerk))))


def _contact_sliding(
    posed_joints: np.ndarray,
    contacts: np.ndarray,
    foot_joint_indices: Sequence[int],
    contact_threshold: float,
) -> float:
    if len(foot_joint_indices) != contacts.shape[1]:
        raise ValueError(
            "The number of foot joint indices must match the foot-contact channels: "
            f"{len(foot_joint_indices)} != {contacts.shape[1]}."
        )
    if not foot_joint_indices:
        raise ValueError("At least one foot joint index is required to measure sliding.")
    if min(foot_joint_indices) < 0 or max(foot_joint_indices) >= posed_joints.shape[1]:
        raise ValueError(f"Foot joint indices are outside the posed-joint range [0, {posed_joints.shape[1]}).")

    feet = posed_joints[:, foot_joint_indices, :]
    displacement = np.linalg.norm(np.diff(feet, axis=0), axis=-1)
    in_contact = (contacts[:-1] >= contact_threshold) & (contacts[1:] >= contact_threshold)
    return float(displacement[in_contact].mean()) if in_contact.any() else 0.0


def compare_motions(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    foot_joint_indices: Sequence[int] | None = None,
    contact_threshold: float = 0.5,
    reference_qpos: np.ndarray | None = None,
    candidate_qpos: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare two decoded ARDY motion dictionaries.

    Required arrays use the format written by ``scripts/generate.py``:
    ``posed_joints`` is ``[T, J, 3]`` and ``root_positions`` is ``[T, 3]``.
    Contact metrics are included when both motions contain ``foot_contacts``.
    Foot sliding additionally requires one joint index for each contact channel.
    """
    ref_joints, cand_joints = _matching_arrays(reference, candidate, "posed_joints", 3)
    ref_root, cand_root = _matching_arrays(reference, candidate, "root_positions", 2)
    if ref_joints.shape[0] == 0:
        raise ValueError("Motions must contain at least one frame.")
    if ref_joints.shape[1] == 0:
        raise ValueError("posed_joints must contain at least one joint.")
    if ref_joints.shape[2] != 3 or ref_root.shape[1] != 3:
        raise ValueError("posed_joints and root_positions must use three-dimensional positions.")
    if ref_joints.shape[0] != ref_root.shape[0]:
        raise ValueError("posed_joints and root_positions must have the same frame count.")
    if not 0.0 <= contact_threshold <= 1.0:
        raise ValueError(f"contact_threshold must be in [0, 1], got {contact_threshold}.")

    joint_distance = np.linalg.norm(cand_joints - ref_joints, axis=-1)
    root_distance = np.linalg.norm(cand_root - ref_root, axis=-1)
    ref_jitter = _jerk_rms(ref_joints)
    cand_jitter = _jerk_rms(cand_joints)
    jitter_denominator = max(ref_jitter, np.finfo(np.float64).eps)

    metrics = {
        "motion_cosine": cosine_similarity(ref_joints, cand_joints),
        "root_final_error_m": float(root_distance[-1]),
        "root_mean_error_m": float(root_distance.mean()),
        "joint_mean_error_m": float(joint_distance.mean()),
        "joint_max_error_m": float(joint_distance.max()),
        "reference_temporal_jitter": ref_jitter,
        "candidate_temporal_jitter": cand_jitter,
        "relative_temporal_jitter_increase": float((cand_jitter - ref_jitter) / jitter_denominator),
    }

    has_ref_contacts = "foot_contacts" in reference
    has_cand_contacts = "foot_contacts" in candidate
    if has_ref_contacts != has_cand_contacts:
        raise ValueError("foot_contacts must be present in both motions or neither motion.")
    if has_ref_contacts:
        ref_contacts, cand_contacts = _matching_arrays(reference, candidate, "foot_contacts", 2)
        if ref_contacts.shape[0] != ref_joints.shape[0]:
            raise ValueError("foot_contacts and posed_joints must have the same frame count.")
        ref_binary = ref_contacts >= contact_threshold
        cand_binary = cand_contacts >= contact_threshold
        metrics["foot_contact_agreement"] = float(np.mean(ref_binary == cand_binary))
        if foot_joint_indices is not None:
            ref_sliding = _contact_sliding(ref_joints, ref_contacts, foot_joint_indices, contact_threshold)
            cand_sliding = _contact_sliding(cand_joints, cand_contacts, foot_joint_indices, contact_threshold)
            metrics.update(
                {
                    "reference_foot_sliding_m_per_frame": ref_sliding,
                    "candidate_foot_sliding_m_per_frame": cand_sliding,
                    "added_foot_sliding_m_per_frame": cand_sliding - ref_sliding,
                }
            )

    if (reference_qpos is None) != (candidate_qpos is None):
        raise ValueError("reference_qpos and candidate_qpos must be provided together.")
    if reference_qpos is not None:
        ref_qpos = np.asarray(reference_qpos, dtype=np.float64)
        cand_qpos = np.asarray(candidate_qpos, dtype=np.float64)
        if ref_qpos.shape != cand_qpos.shape:
            raise ValueError(f"qpos shapes differ: reference {ref_qpos.shape}, candidate {cand_qpos.shape}.")
        if not np.isfinite(ref_qpos).all() or not np.isfinite(cand_qpos).all():
            raise ValueError("qpos contains non-finite values.")
        qpos_error = cand_qpos - ref_qpos
        metrics.update(
            {
                "qpos_mae": float(np.mean(np.abs(qpos_error))),
                "qpos_rmse": float(np.sqrt(np.mean(np.square(qpos_error)))),
                "qpos_max_abs_error": float(np.max(np.abs(qpos_error))),
            }
        )

    return metrics


def evaluate_thresholds(metrics: Mapping[str, float], thresholds: Mapping[str, float]) -> dict[str, object]:
    """Evaluate upper bounds, except cosine/contact metrics which are lower bounds."""
    lower_bound_metrics = {"motion_cosine", "foot_contact_agreement"}
    missing = sorted(set(thresholds) - set(metrics))
    if missing:
        raise ValueError(f"Thresholds reference unavailable metrics: {', '.join(missing)}.")

    failures = []
    for name, threshold in thresholds.items():
        value = metrics[name]
        failed = value < threshold if name in lower_bound_metrics else value > threshold
        if failed:
            failures.append({"metric": name, "value": value, "threshold": threshold})
    return {"passed": not failures, "failures": failures}
