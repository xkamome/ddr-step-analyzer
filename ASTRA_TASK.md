# Task: fix the balance point (center of mass) for the 994 video

You are working in a git worktree of a DDR (Dance Dance Revolution) step analyzer: branch `astra/com994`. Write code and run experiments here. Commit your work on this branch with clear messages. Do not push, and do not touch any other branch or folder outside this worktree.

Write your final report to `ASTRA_REPORT.md` in this folder. The report must say: what you changed, why, all numbers before and after, and what you are unsure about. Write the report in Traditional Chinese (Taiwan). Keep code comments in the existing style (Chinese).

## Background

- `ddrpose/analyze.py:compute_com()` estimates the balance point from a 2D skeleton (RTMPose Halpe26):
  - Winter segment masses.
  - The trunk vector comes from the shoulders. Single-shoulder frames are bias-corrected; gaps are interpolated (see `_trunk_track`).
- The ground point is projected into pad coordinates (1 panel ≈ 28 cm; `x` = right, `y = -1` is the UP arrow).
- Only one direction is observable per camera: `view.com_axis`. `com_obs` is the projection on that axis.
- Video `2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam` (we call it "994") is a 512×288 crop of a livestream. It shows only the legs:
  - Hips have confidence about 0.3, shoulders about 0.24.
  - So `com_mode` is `pelvis` and `com_conf` is about 0.18.
- A second, side camera from the same stream exists. Its analysis is at `experiments/cache/2026-12-14_ButterflyTwist_CSP17_994770_FC_side/v2_p5u/analysis.json`. Panel calibration was clicked by the user: `../calib.json` in that cache folder.
  - It sees the torso, with shoulder confidence about 0.7.
  - Its observable axis is 74° from the foot camera's.
  - The cameras are frame-synchronized (lights agree within 1–2 frames at 60 fps).
- The player holds the rear bar with both hands for most of 994. Often the legs move while the torso stays back against the bar.

## The problem: what Astra (vision model) judged from the stream images

The two-pane images show the side camera and the foot camera.

- **Set 1:** `experiments/v2/label/com_key.json` + `com_out/*.json`. These are the 20 balance events of the foot camera plus 6 calm controls.
  - Direction agrees 20/20.
  - Astra's shifts are about 1/3.3 of the program's along the foot camera's axis: median 0.14 vs 0.46 panel.
  - Controls agree.
- **Set 2:** `experiments/v2/label/com_side2_key.json` + `com_side2_out/*.json`. These are the 14 largest shifts along the side camera's axis plus 6 controls.
  - Side camera: MAE 0.225 vs 0.153 for always-zero; magnitude 2.7× Astra.
  - Foot camera on the same pairs: 1.8×.
- **Sulk regression set:** `experiments/v2/label/com_Sulk_key.json` + `com_Sulk_out/*.json`. This is a different video with the upper body partly visible.
  - There the current program and Astra agree closely: mean difference 0.02 panel.
  - This must not get worse.

Astra's answers give `a_x, a_y, b_x, b_y`, the balance point at moments A and B, in Astra pad coordinates where `y = +1` is UP. Convert to program coordinates by flipping y.

Astra is not ground truth. It may underestimate on these low-resolution images. Use it as evidence, not as a target to fit blindly.

Its notes repeatedly say the legs move while the torso stays back on the bar. Check that claim against the side camera's skeleton, which actually sees the torso, before you build anything on it.

## Goal

Make 994's balance point (`frames.com_obs`, `com_pad`, the COM events and the COM metrics) as correct as you can, using both cameras if useful. Physically plausible beats matching Astra.

Ideas you may test (not required):

- Fuse the two cameras. Each measures a different axis, so together they give 2D.
- Take the trunk/arm motion from the side camera and the legs from the foot camera.
- Check whether `compute_com` mishandles a player leaning back on the bar. Examples: arm and wrist positions, the trunk interpolated through long gaps, edge-clipped shoulders.

Any product code change must keep these unchanged:

- Steps, the `kpts` skeleton output, and the Sulk result for videos that do not have a second camera.
- If you add a second-camera input to `analyze()`, make it optional (for example an extra file in the video folder), so nothing changes when it is absent.

## Tools (run with the project venv)

- Python: `C:/Users/toko/AppData/Local/ddr-pose/venv/Scripts/python.exe -X utf8`
- `experiments/v2/harness.py snap <tag>` then `run <tag> [vid ...]`.
  - Runs your current `ddrpose/` on copies in `experiments/cache/<vid>/v2_<tag>/`.
  - Inputs come from `data/` (a copy; read only).
  - Baseline outputs are already in `v2_p5e`.
  - Use new tags starting with `ax`.
- The side camera is not in the harness list.
  - Run it yourself: copy the inputs from `v2_p5u` into a new `v2_<tag>` folder.
  - Call `ddrpose.analyze.analyze(folder, calib)` with the calib from `experiments/cache/<side>/calib.json`. The harness RUNNER shows how.
- `experiments/v2/eval_com.py <tags...>`: still-feet jitter, between-feet %, out-of-play and duplicate events, and peak retention. Keep the other 6 videos unchanged or better.
- `experiments/v2/cmp_steps.py <tagA> <tagB>`: steps must be identical.
- `experiments/v2/label/com_compare_side.py`, `com_compare_side2.py`, `com_check_compare.py`: these compare with Astra.
  - Some read the program values stored in the key files.
  - To score a new version, recompute the program's shift at the key's `ref`/`tgt` frames from your new `analysis.json`. Write a small scorer for that.

## Rules

- Never modify `data/` or any `calib.json`.
- Do not call any network API. Do not install packages.
- **Final acceptance uses a new, hidden set of Astra questions on different moments.** So do not tune constants to these specific pairs; prefer changes with a physical reason. Report the dev-set numbers honestly, including failures.
- If the right answer is "the foot camera alone can't know this; use the side camera when available and keep the low-confidence label otherwise", that is acceptable. Say so.

## How to work (UPDATED after your first attempt): you write, Claude runs

Your sandbox cannot run the project venv (it is in AppData, so access is denied). Do not stub or fake scipy/cv2. Delete `experiments/cache/ax_local.py` if it still exists.

The system `python` has numpy only. You may use it to read `.json` and `.npz` files in `experiments/cache` for investigation.

Each round:

1. Investigate with numpy on the cached outputs.
2. Edit the code in this worktree: `ddrpose/` and any evaluation scripts you need.
3. Write `ASTRA_RUN.md` with the exact commands Claude should run next, using the venv, with tags starting `ax` and the expected outcome. Then stop.

Claude will run those commands and append the full outputs to `ASTRA_RESULTS.md`. You will be resumed with a pointer to them.

Use as few rounds as you can (at most 3); your usage quota is limited. When done, write `ASTRA_REPORT.md`.

Extra fact: Astra's answers are repeatable. Re-asking the same 46 pairs gave corr 0.95–0.96 and mean |diff| 0.03–0.04 panel, with similar magnitudes. So Astra's small shifts are consistent, not noise. That does not prove they are accurate.
