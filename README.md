# cervical-retarget

**An articulated neck and head for markerless OpenSim inverse kinematics driven by GEM-X SOMA77 joints.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/crhero-dark.svg">
  <img src="docs/figures/crhero-light.svg" width="100%" alt="Figure 1. One recorded session: baseline with the skull welded to the torso vs the articulated neck, and per-frame head orientation error.">
</picture>

The Rajagopal–Lai–Uhlrich 2023 full-body model welds the skull to the torso, so IK driven by markerless video cannot represent where the head points relative to the trunk. This package adds a two-joint cervical chain, derives the landmarks needed to drive it from GEM-X SOMA77 joints, and solves OpenSim IK with them. On two recorded sessions, head-orientation RMSE drops by 34–36%.

## Method

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/crmethod-dark.svg">
  <img src="docs/figures/crmethod-light.svg" width="100%" alt="Figure 2. Method: SOMA77 joints, anatomical landmarks, cervical chain, IK and evaluation.">
</picture>

1. **Cervical chain.** The model gains `torso → neck → head`, with three rotational DOFs per joint and no translations. The topology follows the two-joint idea of Hu et al. (2025); the joint centres and parameters here are our own.
2. **Landmarks from SOMA77.** C7, T1, the jugular notch, both acromions and a rigid three-point head triad are placed as `p(t) = p_body(t) + R_body(t) · δ`, with fixed offsets `δ` in the SOMA body frames.
3. **IK.** OpenSim solves IK over the original 14 virtual markers plus these 8 landmarks. The new markers are weighted C7 4.0, T1 3.5, jugular notch 3.5, acromions 2.5 and head triad 5.0.
4. **Evaluation.** Head orientation is compared with the SOMA head frame and reported as an SO(3) geodesic error after aligning frame 0.

| Coordinate | Joint | Axis | Role |
| --- | --- | --- | --- |
| `neck_extension` · `neck_bending` · `neck_rotation` | `cervical_lower` (torso → neck) | Z · X · Y | C7/T1 region |
| `head_extension` · `head_bending` · `head_rotation` | `cervical_upper` (neck → head) | Z · X · Y | C1/skull region |

<details>
<summary><b>How SOMA joints map to the model</b></summary>
<br>

- **Joints used:** `Hips`, `Chest`, `Neck1`, `Neck2`, `Head`, `HeadEnd`, `LeftEye` / `RightEye`, and `LeftArm` / `RightArm` (the glenohumeral centres, not the clavicles).
- **Head frame:** `Chest`, `Neck` and `Head` are nearly collinear, so axial head rotation is hard to observe from them alone. The head frame is therefore blended with a geometric frame built from `Head`, `HeadEnd` and the two eyes.
- **Lower and upper segments:** after comparing frame-to-frame stability, the lower segment maps to `Chest → Neck1` and the upper segment to `Neck2 → Head`.
- **Frame conventions:** each frame is normalised for facing yaw, then mapped from SOMA's Y-up frame to OpenSim's X-forward, Z-right frame. After IK the global yaw is restored.
- **Meshes:** the skull and jaw meshes move from `torso` to `head`; the shoulder joints stay children of `torso`.
</details>

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/crresults-dark.svg">
  <img src="docs/figures/crresults-light.svg" width="100%" alt="Figure 3. Head orientation and head position error on two sessions, baseline vs ours.">
</picture>

| Session | Frames | Head orientation RMSE | Median | Head position RMSE | Marker RMSE |
| --- | --- | --- | --- | --- | --- |
| Golf swing (`1872`) | 148 @ 60 Hz | 68.6° → **45.3°** (−34.0%) | 43.3° → 18.5° | 0.20 → 0.22 m | 7.6 cm |
| Upper-body movement (`3F7E`) | 151 @ 30 Hz | 92.9° → **59.0°** (−36.4%) | 96.4° → 38.4° | 0.15 → 0.18 m | 8.1 cm |

The baseline is the same IK on the unmodified model. The per-frame curve in Figure 1 is recomputed from the saved motions with `neckret.evaluate` and matches the reported RMSE. Full metrics and diagnostics are in [`results/`](results/).

<details>
<summary><b>Diagnostic plots</b></summary>
<br>

| | Golf swing | Upper-body movement |
| --- | --- | --- |
| Head orientation error | <img src="results/1872/head_orientation_error.png" width="100%"> | <img src="results/3F7E/head_orientation_error.png" width="100%"> |
| Head position error | <img src="results/1872/head_position_error.png" width="100%"> | <img src="results/3F7E/head_position_error.png" width="100%"> |
| Neck and head coordinates | <img src="results/1872/neck_coordinates.png" width="100%"> | <img src="results/3F7E/neck_coordinates.png" width="100%"> |
</details>

## Usage

```bash
pip install numpy matplotlib          # plus the OpenSim 4.5+ Python bindings for the IK step
git clone --depth 1 https://github.com/opensim-org/opensim-models third_party/opensim-models

python -m neckret.build_augmented_model          # writes neckret/models/RajagopalLaiUhlrich2023_neck.osim
python -m unittest neckret.tests.test_neck_v2    # no OpenSim needed
python -m neckret.demo --sequence <session_id>   # SOMA → landmarks → IK → evaluation
```

- **Inputs:** `demo` expects `data/sessions/<id>/ik/pose3d.json`. For the baseline comparison it also needs that session's `opensim-motion.json` from an IK run on the unmodified model.
- **Raw GEM-X output:** decoding SOMA joints from it (`neckret.extract_soma`) needs a GEM-X install.
- **Paths:** every path can be overridden with an environment variable.

| Variable | Default |
| --- | --- |
| `NECKRET_RAJAGOPAL_OSIM` | `third_party/opensim-models/Models/Rajagopal/RajagopalLaiUhlrich2023.osim` |
| `NECKRET_GEOMETRY_DIR` | `third_party/opensim-models/Geometry` |
| `NECKRET_SESSIONS_DIR` | `data/sessions` |
| `NECKRET_OUTPUTS_DIR` | `outputs` |
| `NECKRET_GEMX_ROOT`, `NECKRET_GEMX_PYTHON` | `third_party/GEM-X`, current interpreter |

## Limitations

- **Kinematic only.** The neck and head masses and inertias are placeholders, so do not use the model for cervical inverse dynamics.
- **Generic landmark offsets.** C7, the sternum and the acromions are estimated with fixed offsets, not measured per subject. In Figure 2 they sit 10 to 20 cm from the nearest SOMA joint.
- **Head position does not improve** (0.20 → 0.22 m and 0.15 → 0.18 m). The likely cause is a mismatch between the joint centre and the skull-mesh origin.
- **Frame offset.** Torso-relative head error still contains a near-constant offset between the SOMA and OpenSim body frames, because there is no per-subject calibration yet.
- **Uniform scaling.** The model is scaled to one size (185 cm / 93 kg), which leaves T1 and acromion marker residuals of roughly 7 to 15 cm.
- **Visualisation.** The neck is drawn as a cylinder, not as cervical vertebrae.

## Licence and credits

The code is released under the MIT licence. The OpenSim models are **not** redistributed. `build_augmented_model` creates the cervical variant locally from your copy of [opensim-models](https://github.com/opensim-org/opensim-models). Figure 1 renders its bone geometry. Please cite:

- Rajagopal A. et al. (2016). Full-body musculoskeletal model for muscle-driven simulation of human gait. *IEEE TBME*. doi:10.1109/TBME.2016.2586891
- Lai A.K.M. et al. (2017). *Annals of Biomedical Engineering*. doi:10.1007/s10439-017-1920-7
- Uhlrich S.D. et al. (2022). *Scientific Reports*. doi:10.1038/s41598-022-13386-9

The SOMA77 joints come from GEM-X, which is not included here.
