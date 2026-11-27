"""Helpers vendored from the Cerebel production retargeting code so this package runs on its own."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import opensim as osim
except ImportError:  # OpenSim is only needed for the IK path
    osim = None

from .config import VISUAL_SCALE

# ---- from cerebel_ik_retarget.py
SOMA_JOINT = {
    "hips": 0,
    "head": 6,
    # Glenohumeral / elbow / wrist — not clavicle (11/39 sit on the sternum).
    "l_shoulder": 12,
    "l_elbow": 13,
    "l_wrist": 14,
    "l_thumb": 17,
    "l_index": 22,
    "l_pinky": 37,
    "r_shoulder": 40,
    "r_elbow": 41,
    "r_wrist": 42,
    "r_thumb": 45,
    "r_index": 50,
    "r_pinky": 65,
    "l_hip": 67,
    "l_knee": 68,
    "l_ankle": 69,
    "l_toe": 70,
    "r_hip": 72,
    "r_knee": 73,
    "r_ankle": 74,
    "r_toe": 75,
}

MP = {
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_elbow": 13,
    "r_elbow": 14,
    "l_wrist": 15,
    "r_wrist": 16,
    "l_pinky": 17,
    "r_pinky": 18,
    "l_index": 19,
    "r_index": 20,
    "l_thumb": 21,
    "r_thumb": 22,
    "l_hip": 23,
    "r_hip": 24,
    "l_knee": 25,
    "r_knee": 26,
    "l_ankle": 27,
    "r_ankle": 28,
    "l_toe": 31,
    "r_toe": 32,
}

MARKER_FROM_MP = {
    "L_SHOULDER": MP["l_shoulder"],
    "R_SHOULDER": MP["r_shoulder"],
    "L_ELBOW": MP["l_elbow"],
    "R_ELBOW": MP["r_elbow"],
    "L_WRIST": MP["l_wrist"],
    "R_WRIST": MP["r_wrist"],
    "L_HIP": MP["l_hip"],
    "R_HIP": MP["r_hip"],
    "L_KNEE": MP["l_knee"],
    "R_KNEE": MP["r_knee"],
    "L_ANKLE": MP["l_ankle"],
    "R_ANKLE": MP["r_ankle"],
    "L_TOE": MP["l_toe"],
    "R_TOE": MP["r_toe"],
}

def _facing_basis(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right / forward unit vectors in the ground XZ plane for one pose."""
    right = ref[SOMA_JOINT["r_hip"]] - ref[SOMA_JOINT["l_hip"]]
    right[1] = 0.0
    if np.linalg.norm(right) < 1e-6:
        right = ref[SOMA_JOINT["r_shoulder"]] - ref[SOMA_JOINT["l_shoulder"]]
        right[1] = 0.0
    right /= max(float(np.linalg.norm(right)), 1e-6)

    up = np.array([0.0, 1.0, 0.0])
    # Match OpenSim / GEM-X viser convention: forward = cross(up, right).
    forward = np.cross(up, right)
    fn = float(np.linalg.norm(forward))
    forward = np.array([0.0, 0.0, 1.0]) if fn < 1e-6 else forward / fn
    return right, forward

def normalize_soma77_joints(joints: np.ndarray, *, frame0: np.ndarray | None = None) -> np.ndarray:
    """Ground-align and yaw-normalize SOMA77 joints for OpenSim.

    Uses a **per-frame** hip/shoulder facing basis so full 360° turns do not
    accumulate yaw against a fixed frame-0 reference (which drives
    ``pelvis_rotation`` into its ±90° IK limits and tangles the skeleton).
    """
    j = np.array(joints, dtype=np.float64, copy=True)
    j[:, :, 1] -= j[:, :, 1].min()

    if frame0 is not None:
        right, forward = _facing_basis(frame0)
        return np.stack([j @ right, j[..., 1], j @ forward], axis=-1)

    aligned = np.empty_like(j)
    for t in range(j.shape[0]):
        right, forward = _facing_basis(j[t])
        aligned[t, :, 0] = j[t] @ right
        aligned[t, :, 1] = j[t, :, 1]
        aligned[t, :, 2] = j[t] @ forward
    return aligned

def global_yaw_series(joints: np.ndarray) -> np.ndarray:
    """Continuous root yaw (rad) from SOMA77 hips in the ground-aligned world frame."""
    j = np.array(joints, dtype=np.float64, copy=True)
    j[:, :, 1] -= j[:, :, 1].min()
    yaws = np.empty(j.shape[0], dtype=np.float64)
    for t in range(j.shape[0]):
        _, forward = _facing_basis(j[t])
        yaws[t] = math.atan2(forward[0], forward[2])
    return np.unwrap(yaws)

def _rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

def _quat_from_y(angle: float) -> np.ndarray:
    half = angle * 0.5
    return np.array([0.0, math.sin(half), 0.0, math.cos(half)], dtype=np.float64)

def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

def _quat_mul(q_left: np.ndarray, q_right: np.ndarray) -> np.ndarray:
    """Hamilton product for xyzw quaternions."""
    x1, y1, z1, w1 = q_left
    x2, y2, z2, w2 = q_right
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )

def apply_global_yaw_to_motion(frames: list[dict], yaw_rad: np.ndarray) -> None:
    """Re-apply root yaw removed by per-frame IK canonicalization (viewer only)."""
    if not frames:
        return
    yaw_rel = np.asarray(yaw_rad, dtype=np.float64)
    if yaw_rel.shape[0] != len(frames):
        return
    yaw_rel = yaw_rel - yaw_rel[0]

    for t, frame in enumerate(frames):
        angle = float(yaw_rel[t])
        rot = _rotation_y(angle)
        q_yaw = _quat_from_y(angle)

        for body in frame.get("bodies", {}).values():
            p = rot @ np.asarray(body["p"], dtype=np.float64)
            q = _quat_mul(q_yaw, np.asarray(body["q"], dtype=np.float64))
            q /= max(float(np.linalg.norm(q)), 1e-8)
            body["p"] = [round(float(v), 6) for v in p]
            body["q"] = [round(float(v), 8) for v in q]

        if "pelvis" in frame:
            p = rot @ np.asarray(frame["pelvis"], dtype=np.float64)
            frame["pelvis"] = [round(float(v), 6) for v in p]
        if "centerOfMass" in frame:
            p = rot @ np.asarray(frame["centerOfMass"], dtype=np.float64)
            frame["centerOfMass"] = [round(float(v), 6) for v in p]
        for muscle in frame.get("muscles", []):
            muscle["points"] = [
                [round(float(v), 6) for v in rot @ np.asarray(pt, dtype=np.float64)]
                for pt in muscle["points"]
            ]
        coords = frame.setdefault("coordinates", {})
        if "pelvis_rotation" in coords:
            coords["pelvis_rotation"] = round(float(coords["pelvis_rotation"] + angle), 8)

def make_body_quaternions_continuous(frames: list[dict], body_names: Iterable[str]) -> None:
    """Flip q/-q on successive frames so Three.js slerp does not spin bodies."""
    prev: dict[str, np.ndarray] = {}
    for frame in frames:
        bodies = frame.get("bodies", {})
        for name in body_names:
            body = bodies.get(name)
            if not body or "q" not in body:
                continue
            q = np.asarray(body["q"], dtype=np.float64)
            pn = float(np.linalg.norm(q))
            if pn > 1e-8:
                q /= pn
            if name in prev and float(np.dot(q, prev[name])) < 0.0:
                q = -q
            body["q"] = [round(float(v), 8) for v in q]
            prev[name] = q

def unwrap_coordinates(frames: list[dict], names: Iterable[str]) -> None:
    """Remove 2π jumps from rotational coordinates (display / playback stability)."""
    if not frames:
        return
    series = {name: np.array([f["coordinates"].get(name, 0.0) for f in frames]) for name in names}
    unwrapped = {name: np.unwrap(values) for name, values in series.items()}
    for t, frame in enumerate(frames):
        coords = frame.setdefault("coordinates", {})
        for name, values in unwrapped.items():
            coords[name] = round(float(values[t]), 8)

def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Geodesic angle between xyzw quaternions (hemisphere-aware), radians."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    a = a / na
    b = b / nb
    if float(np.dot(a, b)) < 0.0:
        b = -b
    # relative rotation angle from quaternion dot product
    dot = float(np.clip(np.abs(np.dot(a, b)), 0.0, 1.0))
    return float(2.0 * math.acos(dot))

def hold_pose_after_root_jumps(
    frames: list[dict],
    *,
    root_body: str = "pelvis",
    max_step_rad: float = 0.7,
) -> dict:
    """Freeze the full solved pose after a discontinuous root orientation jump.

    Rajagopal ``ground_pelvis`` is ZXY Euler (tilt/list/rotation). Near gimbal
    configurations IK can flip into another basin (~1 rad in one frame). Fixing
    only the pelvis quaternion (see ``repair_pelvis_orientation_jumps``) leaves
    femurs/spine in the post-jump basin and looks worse. Holding **all** body
    transforms + muscle paths from the last good frame keeps the skeleton
    coherent through the rest of follow-through.
    """
    if not frames or root_body not in (frames[0].get("bodies") or {}):
        return {"held_frames": 0, "jump_index": None}

    n = len(frames)
    jump_at = None
    prev_q = None
    for i, frame in enumerate(frames):
        q = np.asarray(frame["bodies"][root_body]["q"], dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        if prev_q is not None:
            if float(np.dot(prev_q, q)) < 0.0:
                q = -q
            if _quat_angle(prev_q, q) > float(max_step_rad):
                jump_at = i
                break
        prev_q = q

    if jump_at is None or jump_at == 0:
        return {"held_frames": 0, "jump_index": None}

    good = frames[jump_at - 1]
    good_bodies = {
        name: {"p": list(body["p"]), "q": list(body["q"])}
        for name, body in (good.get("bodies") or {}).items()
    }
    # Deep-copy path points so per-frame root deltas do not mutate the template.
    good_muscles = []
    for m in (good.get("muscles") or []):
        if not isinstance(m, dict):
            continue
        pts = m.get("points") or []
        good_muscles.append({
            "name": m.get("name"),
            "points": [[float(c) for c in pt] for pt in pts],
        })
    good_coords = {
        k: good.get("coordinates", {}).get(k)
        for k in ("pelvis_tilt", "pelvis_list", "pelvis_rotation")
        if k in (good.get("coordinates") or {})
    }
    root_good = np.asarray(good_bodies[root_body]["p"], dtype=np.float64)

    held = 0
    for i in range(jump_at, n):
        frame = frames[i]
        bodies = frame.get("bodies") or {}
        # Soft-hold root height (kill the IK drop) but keep planar travel from the solve.
        root_body_state = bodies.get(root_body)
        if root_body_state is not None:
            bp = np.asarray(root_body_state["p"], dtype=np.float64)
            root_body_state["q"] = list(good_bodies[root_body]["q"])
            root_body_state["p"] = [
                round(float(bp[0]), 8),
                round(float(0.7 * root_good[1] + 0.3 * bp[1]), 8),
                round(float(bp[2]), 8),
            ]
            root_now = np.asarray(root_body_state["p"], dtype=np.float64)
        else:
            root_now = root_good
        root_delta = root_now - root_good
        for name, body in bodies.items():
            if name == root_body:
                continue
            src = good_bodies.get(name)
            if not src:
                continue
            body["q"] = list(src["q"])
            rel = np.asarray(src["p"], dtype=np.float64) - root_good
            body["p"] = [round(float(v), 8) for v in (root_now + rel)]
        # Muscles ride the same root delta as the bones (otherwise paths drift in world space).
        moved = []
        for m in good_muscles:
            pts = []
            for pt in m["points"]:
                p = np.asarray(pt, dtype=np.float64) + root_delta
                pts.append([round(float(c), 8) for c in p])
            moved.append({"name": m["name"], "points": pts})
        frame["muscles"] = moved
        coords = frame.setdefault("coordinates", {})
        for k, v in good_coords.items():
            coords[k] = v
        held += 1

    return {"held_frames": held, "jump_index": jump_at, "max_step_rad": float(max_step_rad)}

def soma_yup_to_opensim(points: np.ndarray) -> np.ndarray:
    """Map SOMA77-normalized joints to OpenSim ground (+Y up, +X forward, +Z right).

    After ``normalize_soma77_joints`` the SOMA frame is:
      +X right, +Y up, +Z forward (facing).

    OpenSim uses +X forward, +Y up, +Z right.
    """
    out = np.empty_like(points)
    out[:, 0] = points[:, 2]   # forward → OpenSim +X
    out[:, 1] = points[:, 1]   # up      → OpenSim +Y
    out[:, 2] = points[:, 0]   # right   → OpenSim +Z
    return out

def direct_segment_targets(pose3d: dict) -> tuple[list[float], list[dict[str, np.ndarray]]]:
    """Place OpenSim virtual markers at actual retargeted SOMA landmark positions."""
    times: list[float] = []
    targets: list[dict[str, np.ndarray]] = []

    for frame in pose3d["frames"]:
        world = np.array(frame["world"], dtype=np.float64)
        times.append(float(frame["time"]))
        frame_targets = {
            marker: world[mp_idx].copy()
            for marker, mp_idx in MARKER_FROM_MP.items()
        }
        targets.append(frame_targets)

    return times, targets

def _unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-8 else fallback

def _rotation_matrix_to_quat(rot: np.ndarray) -> np.ndarray:
    """Convert a 3×3 rotation matrix to an xyzw quaternion."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-8)
    return q

def _palm_quaternion(
    wrist: np.ndarray,
    thumb: np.ndarray,
    index: np.ndarray,
    pinky: np.ndarray,
    *,
    is_left: bool,
) -> np.ndarray | None:
    """Ground-frame palm orientation from SOMA fingertip landmarks."""
    finger = _unit(index - wrist, np.array([1.0, 0.0, 0.0]))
    across_raw = _unit(pinky - thumb, np.array([0.0, 0.0, 1.0]))
    palm = _unit(np.cross(finger, across_raw), np.array([0.0, 1.0, 0.0]))
    if is_left:
        palm = -palm
    across = _unit(np.cross(finger, palm), np.array([0.0, 0.0, 1.0]))
    rot = np.column_stack([finger, palm, across])
    if abs(float(np.linalg.det(rot)) - 1.0) > 0.05:
        return None
    return _rotation_matrix_to_quat(rot)

def _hand_side_specs() -> tuple[tuple[str, bool, int, int, int, int], ...]:
    return (
        ("hand_l", True, MP["l_wrist"], MP["l_thumb"], MP["l_index"], MP["l_pinky"]),
        ("hand_r", False, MP["r_wrist"], MP["r_thumb"], MP["r_index"], MP["r_pinky"]),
    )

def apply_hand_retargeting_to_motion(frames: list[dict], pose3d: dict) -> None:
    """Drive OpenSim hand body orientations from SOMA fingertip landmarks.

    Wrist flex/dev coordinates are locked in the Rajagopal model, so IK leaves
    ``hand_*`` aligned with ``radius_*``.  This post-pass applies the change in
    SOMA palm orientation relative to the solved forearm, preserving IK wrist
    position and arm pose.

    Off by default in ``run_neck_ik`` (``CEREBEL_HAND_RETARGET=0``): the palm
    delta often flips the carpal mesh relative to the forearm. Prefer the
    locked-wrist IK solution for hand/wrist display.
    """
    if not frames or not pose3d.get("frames"):
        return
    if len(frames) != len(pose3d["frames"]):
        return

    for body_name, is_left, wrist_i, thumb_i, index_i, pinky_i in _hand_side_specs():
        radius_name = "radius_l" if is_left else "radius_r"
        if body_name not in frames[0].get("bodies", {}) or radius_name not in frames[0]["bodies"]:
            continue

        w0 = np.asarray(pose3d["frames"][0]["world"], dtype=np.float64)
        q_soma0 = _palm_quaternion(
            w0[wrist_i], w0[thumb_i], w0[index_i], w0[pinky_i], is_left=is_left
        )
        if q_soma0 is None:
            continue
        q_rad0 = np.asarray(frames[0]["bodies"][radius_name]["q"], dtype=np.float64)
        q_rad0 /= max(float(np.linalg.norm(q_rad0)), 1e-8)
        rel0 = _quat_mul(_quat_conj(q_rad0), q_soma0)

        for t, frame in enumerate(frames):
            world = np.asarray(pose3d["frames"][t]["world"], dtype=np.float64)
            bodies = frame.get("bodies", {})
            if body_name not in bodies or radius_name not in bodies:
                continue
            q_soma = _palm_quaternion(
                world[wrist_i],
                world[thumb_i],
                world[index_i],
                world[pinky_i],
                is_left=is_left,
            )
            if q_soma is None:
                continue
            q_rad = np.asarray(bodies[radius_name]["q"], dtype=np.float64)
            q_rad /= max(float(np.linalg.norm(q_rad)), 1e-8)
            rel_t = _quat_mul(_quat_conj(q_rad), q_soma)
            delta = _quat_mul(rel_t, _quat_conj(rel0))
            q_hand = _quat_mul(delta, q_rad)
            q_hand /= max(float(np.linalg.norm(q_hand)), 1e-8)
            bodies[body_name]["q"] = [round(float(v), 8) for v in q_hand]

# ---- from run_opensim_ik.py
def as_array(value) -> np.ndarray:
    return np.array([float(value.get(i)) for i in range(3)], dtype=np.float64)

def model_vec3(value) -> list[float]:
    """Export positions from the already-scaled OpenSim model without re-scaling."""

    return [round(float(value.get(i)), 6) for i in range(3)]

def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))

def relax_pelvis_boundaries(model: osim.Model) -> None:
    """Widen ground-pelvis coordinate bounds for moving subjects.

    The stock Rajagopal model clamps pelvis translation to a few metres and
    rotation to ±90°. Fast locomotion (jogging, turns) drives markers past
    those limits; IK then freezes the skeleton while targets keep moving.
    """
    state = model.initSystem()
    coords = model.getCoordinateSet()
    wide = {
        "pelvis_tilt": (-math.pi, math.pi),
        "pelvis_list": (-math.pi, math.pi),
        "pelvis_rotation": (-math.pi, math.pi),
        "pelvis_tx": (-50.0, 50.0),
        "pelvis_ty": (-10.0, 10.0),
        "pelvis_tz": (-50.0, 50.0),
    }
    for name, (lo, hi) in wide.items():
        if not coords.contains(name):
            continue
        coord = coords.get(name)
        coord.setRangeMin(lo)
        coord.setRangeMax(hi)
        coord.setClamped(state, False)

def read_motion(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    table = osim.TimeSeriesTable(str(path))
    labels = [str(label) for label in table.getColumnLabels()]
    times = np.array([float(table.getIndependentColumn()[i]) for i in range(table.getNumRows())])
    values = np.array(
        [
            np.array(table.getRowAtIndex(row).to_numpy(), dtype=np.float64)
            for row in range(table.getNumRows())
        ],
        dtype=np.float64,
    )
    return labels, times, values

def export_solved_motion(
    model_path: Path,
    motion_path: Path,
    output_path: Path,
    marker_targets: list[dict[str, np.ndarray]],
) -> None:
    model = osim.Model(str(model_path))
    state = model.initSystem()
    labels, times, values = read_motion(motion_path)
    coordinates = model.getCoordinateSet()
    bodies = model.getBodySet()
    muscles = model.getMuscles()
    markers = model.getMarkerSet()
    body_names = [bodies.get(index).getName() for index in range(bodies.getSize())]
    coordinate_lookup = {coordinates.get(index).getName(): coordinates.get(index) for index in range(coordinates.getSize())}

    frames = []
    error_rows = []
    for row, time in enumerate(times):
        for column, label in enumerate(labels):
            coordinate_name = label.rsplit("/", 2)[-2] if label.endswith("/value") else label
            coordinate = coordinate_lookup.get(coordinate_name)
            if coordinate is not None:
                value = float(values[row, column])
                if coordinate.getMotionType() == osim.Coordinate.Rotational:
                    value = math.radians(value)
                coordinate.setValue(state, value, False)
        model.realizePosition(state)

        body_transforms = {}
        for body_name in body_names:
            transform = bodies.get(body_name).getTransformInGround(state)
            body_transforms[body_name] = {
                "p": model_vec3(transform.p()),
                "q": rotation_to_quaternion(transform.R()),
            }

        muscle_paths = []
        for muscle_index in range(muscles.getSize()):
            muscle = muscles.get(muscle_index)
            path_points = muscle.getGeometryPath().getPathPointSet()
            points = []
            for point_index in range(path_points.getSize()):
                try:
                    points.append(model_vec3(path_points.get(point_index).getLocationInGround(state)))
                except Exception:
                    continue
            if len(points) >= 2:
                muscle_paths.append({"name": muscle.getName(), "points": points})

        marker_errors = []
        target_frame = marker_targets[min(row, len(marker_targets) - 1)]
        for marker_index in range(markers.getSize()):
            marker = markers.get(marker_index)
            name = marker.getName()
            if name not in target_frame:
                continue
            solved = as_array(marker.getLocationInGround(state))
            marker_errors.append(distance(solved, target_frame[name]))
        error_rows.append(marker_errors)

        solved_coordinates = {
            name: round(float(coordinate.getValue(state)), 8)
            for name, coordinate in coordinate_lookup.items()
        }
        pelvis = body_transforms["pelvis"]["p"]
        center_of_mass = model_vec3(model.calcMassCenterPosition(state))
        frames.append(
            {
                "time": round(float(time), 6),
                "pelvis": pelvis,
                "centerOfMass": center_of_mass,
                "bodies": body_transforms,
                "muscles": muscle_paths,
                "coordinates": solved_coordinates,
                "markerRmseM": round(float(np.sqrt(np.mean(np.square(marker_errors)))), 6),
            }
        )

    errors = np.array(error_rows)
    payload = {
        "metadata": {
            "modelName": model.getName(),
            "modelVersion": "OpenSim 4.6 / Rajagopal-Lai-Uhlrich 2023",
            "modelSource": "https://github.com/opensim-org/opensim-models",
            "modelLicense": "OpenSim official model repository; see bundled README and repository license",
            "bodyCount": bodies.getSize(),
            "muscleCount": muscles.getSize(),
            "subjectHeightCm": 185,
            "subjectMassKg": 93,
            "visualScale": round(VISUAL_SCALE, 6),
            "pipeline": "Monocular 3D landmarks → fixed-segment virtual markers → height scaling → OpenSim inverse kinematics",
            "solver": "OpenSim InverseKinematicsTool weighted marker least squares",
            "meanMarkerRmseM": round(float(np.mean(np.sqrt(np.mean(errors**2, axis=1)))), 6),
            "maxMarkerErrorM": round(float(np.max(errors)), 6),
            "warning": "Monocular 3D OpenSim IK preview — not calibrated optical motion capture, inverse dynamics, or clinical analysis",
        },
        "bodyNames": body_names,
        "frames": frames,
    }
    output_path.write_text(json.dumps(payload, separators=(",", ":")))

# ---- from export_opensim_assets.py
def rotation_to_quaternion(rotation) -> list[float]:
    m = [[float(rotation.get(i, j)) for j in range(3)] for i in range(3)]
    trace = m[0][0] + m[1][1] + m[2][2]

    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s

    return [round(x, 7), round(y, 7), round(z, 7), round(w, 7)]
