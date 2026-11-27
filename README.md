# cervical-retarget

**An articulated neck and head for markerless OpenSim inverse kinematics driven by GEM-X SOMA77 joints.**

The Rajagopal–Lai–Uhlrich 2023 full-body model welds the skull to the torso, so IK driven by markerless video cannot represent where the head points relative to the trunk. This package:

1. **Adds a two-joint cervical chain** to the model: `torso → neck → head`, three rotational DOFs per joint and no translations. The topology follows the two-joint idea of Hu et al. (2025); the joint centres and parameters here are our own.
2. **Derives anatomical landmarks from SOMA77.** It estimates C7, T1, the jugular notch, both acromions and a rigid three-point head triad as `p(t) = p_body(t) + R_body(t) · δ`, with offsets `δ` defined in the SOMA body frames.
3. **Solves OpenSim IK** with those landmarks added to the original 14 virtual markers.
4. **Evaluates** the result. Head orientation is compared against the SOMA head frame and reported as an SO(3) geodesic error.

<p align="center">
  <img src="results/1872/head_orientation_error.png" width="100%" alt="Head orientation error over a golf swing: baseline with welded skull vs articulated neck">
</p>

## Results

Two recorded sessions. The baseline is the same IK on the unmodified model, where the skull is welded to the torso.

| Session | Frames | Head orientation RMSE, baseline → ours | Median | Head position RMSE | Marker RMSE |
| --- | --- | --- | --- | --- | --- |
| Golf swing (`1872`) | 148 @ 60 Hz | 68.6° → **45.3°** (−34.0%) | 43.3° → 18.5° | 0.20 → 0.22 m | 7.6 cm |
| Upper-body movement (`3F7E`) | 151 @ 30 Hz | 92.9° → **59.0°** (−36.4%) | 96.4° → 38.4° | 0.15 → 0.18 m | 8.1 cm |

All errors are measured after aligning frame 0. Full metrics, diagnostics and plots are in [`results/`](results/). The remaining errors are still large, and head *position* got slightly worse; see [Limitations](#limitations).

<table><tr>
<td><img src="results/1872/neck_coordinates.png" alt="Neck and head joint angles over the golf swing"></td>
<td><img src="results/3F7E/head_orientation_error.png" alt="Head orientation error, upper-body session"></td>
</tr></table>

## New degrees of freedom

| Coordinate | Joint | Axis | Role |
| --- | --- | --- | --- |
| `neck_extension` | `cervical_lower` (torso → neck) | Z | C7/T1 flexion–extension |
| `neck_bending` | `cervical_lower` | X | lateral bending |
| `neck_rotation` | `cervical_lower` | Y | axial rotation |
| `head_extension` | `cervical_upper` (neck → head) | Z | C1/skull flexion–extension |
| `head_bending` | `cervical_upper` | X | lateral bending |
| `head_rotation` | `cervical_upper` | Y | axial rotation |

The skull and jaw meshes move from `torso` to `head`. The shoulder joints stay children of `torso`. The new markers are weighted C7 4.0, T1 3.5, jugular notch 3.5, acromions 2.5 and head triad 5.0; the original markers keep their weights.

## How SOMA maps to OpenSim

- **SOMA joints used:** `Hips`, `Chest`, `Neck1`, `Neck2`, `Head`, `HeadEnd`, `LeftEye` / `RightEye` and `LeftArm` / `RightArm`, all from SOMA77.
- **Head frame:** `Chest`, `Neck` and `Head` are nearly collinear, so axial head rotation is hard to see from those three alone. The head frame is therefore blended with a geometric frame built from `Head`, `HeadEnd` and the two eyes.
- **Lower and upper segments:** after comparing frame-to-frame stability, the lower segment maps to `Chest → Neck1` and the upper to `Neck2 → Head`.
- **Frame conventions:** each frame is normalised for facing yaw, then mapped from SOMA's Y-up frame to OpenSim's X-forward, Z-right frame. After IK the global yaw is restored.

## Usage

```bash
pip install numpy matplotlib          # plus the OpenSim 4.5+ Python bindings for the IK step
git clone --depth 1 https://github.com/opensim-org/opensim-models third_party/opensim-models

python -m neckret.build_augmented_model          # writes neckret/models/RajagopalLaiUhlrich2023_neck.osim
python -m unittest neckret.tests.test_neck_v2    # no OpenSim needed
python -m neckret.demo --sequence <session_id>   # full run: SOMA → landmarks → IK → evaluation
```

`demo` expects `data/sessions/<id>/ik/pose3d.json`. For the baseline comparison it also needs that session's `opensim-motion.json` from an IK run on the unmodified model. Decoding SOMA joints from raw GEM-X output (`neckret.extract_soma`) needs a GEM-X install. Every path can be overridden with an environment variable:

| Variable | Default |
| --- | --- |
| `NECKRET_RAJAGOPAL_OSIM` | `third_party/opensim-models/Models/Rajagopal/RajagopalLaiUhlrich2023.osim` |
| `NECKRET_GEOMETRY_DIR` | `third_party/opensim-models/Geometry` |
| `NECKRET_SESSIONS_DIR` | `data/sessions` |
| `NECKRET_OUTPUTS_DIR` | `outputs` |
| `NECKRET_GEMX_ROOT`, `NECKRET_GEMX_PYTHON` | `third_party/GEM-X`, current interpreter |

## Limitations

- **Kinematic only.** The neck and head masses and inertias are placeholders, so do not use the model for cervical inverse dynamics.
- **Generic landmark offsets.** C7, the sternum and the acromions are estimated with fixed offsets, not measured per subject.
- **Head position does not improve** (0.20 → 0.22 m and 0.15 → 0.18 m). The likely cause is a mismatch between the joint centre and the skull-mesh origin.
- **Frame offset.** Torso-relative head error still contains a near-constant offset between the SOMA and OpenSim body frames, because there is no per-subject calibration yet.
- **Uniform scaling.** The model is scaled to one size (185 cm / 93 kg), which leaves T1 and acromion marker residuals of roughly 7 to 15 cm.
- **Visualisation.** The neck is drawn as a cylinder, not as cervical vertebrae.

## Licence and credits

The code is released under the MIT licence. The OpenSim models are **not** redistributed. `build_augmented_model` creates the cervical variant locally from your copy of [opensim-models](https://github.com/opensim-org/opensim-models), so please cite:

- Rajagopal A. et al. (2016). Full-body musculoskeletal model for muscle-driven simulation of human gait. *IEEE TBME*. doi:10.1109/TBME.2016.2586891
- Lai A.K.M. et al. (2017). *Annals of Biomedical Engineering*. doi:10.1007/s10439-017-1920-7
- Uhlrich S.D. et al. (2022). *Scientific Reports*. doi:10.1038/s41598-022-13386-9

The SOMA77 joints come from GEM-X, which is not included here.
