# DDR Step Analyzer

[日本語](README.md) ｜ [中文](README.zh-TW.md) ｜ **English**

DDR Step Analyzer looks at a video of you playing DDR and finds your skeleton (body joints).
It shows **where you really stepped**, **how your balance point moves**, and **how you use your heels and toes**,
and then gives you advice on how to improve.

- Everything runs on your own PC. Your videos and data are never sent anywhere
  (only exception: if you choose "Run on Colab" for a side camera, you upload that data to Google Colab yourself).
- No AI subscription or paid service is needed (it uses only free, open-source software).
- You need the internet only for the first setup.

![Analysis screen](docs/images/en/screen.png)

## New in v2.0

- **Two cameras for a better balance point**: a camera on your feet and a camera from the side
  (a stream layout, or two separate videos) are analyzed together. The side camera sees your upper body,
  so the balance point is more accurate (only for playing while holding the bar). → [5. Two cameras](#5-two-cameras-feet--side)
- **⚠ on unusually large balance shifts**: the biggest balance events are marked. Click one to play it at 0.25×.
- **Same-foot runs** (new tab): places where the same foot steps two or more times within a 16th note. Click one to play it slowly.
  You can enter the song's BPM.
- **Better "which foot hit which panel"**:
  - it is decided from the whole song, not from one frame at a time;
  - the panel lights are read per panel, red and blue separately.
- **Foot lift measured on almost every step**: takeoff → lift → path → settle is measured step by step, and the foot lift numbers in "Stats" and the advice now use almost every step (before: about 1 in 5 steps).
- **Steadier skeleton**: spikes are removed, the movement is smoothed, and a foot on the pad is held still.
- **Balance point confidence**: "Stats" shows how well your upper body is visible. Balance events are picked only from the play itself.
- **Foot direction in the top view fixed**: sometimes the heel was drawn in front of the toes, so the foot looked backwards.
  This is fixed, and steps whose direction is unclear are drawn as a round dot.
- **Heel-up (tiptoe) is no longer shown**: when we checked the videos, the heel did come down after landing.
  It just was not over the panel's sensor.
- **"Swap left and right feet" setting**: for when the left and right feet are the wrong way round (common when filming from the front).

## Download and install (Windows)

### What you need

- Windows 10 or 11 (64-bit)
- 8 GB of memory or more, 3 GB of free disk space
- An internet connection for the first setup

### Steps (only the first time)

1. Open the **[download page (Releases)](https://github.com/xkamome/ddr-step-analyzer/releases/latest)**.
   Under "Assets", click the ZIP file with a name like **`ddr-step-analyzer_v2.0.zip`** (the number is the version) and save it.
   (You can also use the green "Code" button → "Download ZIP" at the top of this page. It has the same content.)
2. Right-click the ZIP file → "Extract All".
   Good place: `C:\ddr-step-analyzer`
   (Avoid the Desktop and OneDrive folders. Syncing can make the tool slow.)
3. In the extracted folder, double-click **`setup.bat`**.
   If a blue "Windows protected your PC" screen appears, click "More info" → "Run anyway".
4. A black window installs everything automatically (about 10–20 minutes).
   - If Python is not installed, it is installed for you (no administrator rights needed).
   - The skeleton detection models (about 360 MB) are downloaded.
5. When you see "Setup complete", press any key to close the window.
   A shortcut called **"DDR ステップ解析"** (DDR Step Analyzer) is now on your desktop.

## How to use

### 1. Start the app and add a video

1. Double-click "DDR ステップ解析" on the desktop.
   A black window (the analysis server) opens, and after a moment the app opens in your browser.
   Do not close the black window while a video is being analyzed.
2. The app uses the language of your browser (English, Japanese or Chinese). You can change it at the top right.
3. Click **"+ Add video"** at the top right.

<img src="docs/images/en/add_dialog.png" width="480" alt="Add a video">

- **Cameras**: choose at the top. Usually "One camera". If you have a camera on your feet and one from the side,
  see "[5. Two cameras](#5-two-cameras-feet--side)" below.
- **File path on this PC**: paste the location of the video file (in File Explorer, Shift + right-click the file → "Copy as path").
- **Upload a file**: you can also choose the file here.
- **Detection quality**: usually "Accurate". A 2-minute video takes about 20–40 minutes.
  If you are in a hurry, use "Fast" (it takes a few minutes, but it may mix up the left and right feet when one foot is hidden).
- Click "Start analysis". The video list at the top shows the progress (% and time left).

### 2. The screen

<img src="docs/images/en/overview.png" alt="The screen">

| No. | Name | What it does |
|---|---|---|
| 1 | Video list | Switch between analyzed videos. Videos still being analyzed show their progress |
| 2 | Analysis status | View, pad calibration method (manual / auto), how the balance point is calculated, number of steps and steps per second. **Look here first to see if the analysis worked** (see "When the analysis does not work well" below) |
| 3 | Language | English / Japanese / Chinese (the advice changes too) |
| 4 | Add video | Analyze a new video |
| 5 | Video | Shows the skeleton (blue = left, red = right), the balance point (yellow dot), the 3×3 pad grid and the landings on top of the video |
| 6 | Playback | Play / step one frame (← → keys, Shift + ← → for 1 second), speed (0.25× for slow motion), layers on / off. The "This video:" row below has settings for each video (see "Panels that do not light up / hands not in the video" below) |
| 7 | Calibrate pad | Use this when the 3×3 grid does not match the real pad (explained below) |
| 8 | Timeline | From the top: "Balance", "Hip height", "Landings" (left and right foot; color and arrow = the panel you stepped on), "Lights" (4 rows for ←↓↑→). Click to jump to that time |
| 9 | Top view of the pad | The pad and your feet seen from above (explained below) |
| 10 | Result tabs | Advice / Balance events / Same-foot runs / Landings / Stats (explained below) |

### 3. Top view of the pad

<img src="docs/images/en/pad.png" width="400" alt="Top view of the pad">

- **Small dots**: your landings so far (blue = left foot, red = right foot). Turn them on / off with "Show all landings".
- **Shoe shapes**: where your feet are now and which way they point (heel → toe). A white circle shows where the foot on the pad is pressing.
  If a step's direction is unclear, it borrows the direction of the same foot's step within 1 second.
  If it cannot, only a round dot is drawn instead of a shoe (for example, when the foot points overlap, or the foot is far off the pad).
- **Yellow dot and dashed line**: your balance point. One camera at an angle can measure the balance point in only one direction,
  so it means "your balance point is somewhere on the yellow dashed line". With two cameras, the side camera measures the other direction.
- **Text below**: the current time, each foot (on which panel, toe / heel, light confirmed or not, confidence),
  how far your balance point is from the center, the lit panels, and your knee angles.
- **Direction**: the top view turns automatically to match the video. If you filmed from the front (the screen side), it turns 180° so that
  the camera side is at the bottom. The edge with the word "Screen" is the direction of the game screen.
  If the direction is wrong, click the **↻** button at the top right to turn it 90° at a time
  (saved in your browser for each video; turn it back to the automatic angle to return to "(auto)").

### 4. Result tabs

| Advice | Balance events | Landings | Stats |
|---|---|---|---|
| <img src="docs/images/en/tab_advice.png" width="200"> | <img src="docs/images/en/tab_events.png" width="200"> | <img src="docs/images/en/tab_steps.png" width="200"> | <img src="docs/images/en/tab_metrics.png" width="200"> |

- **Advice**: sorted as "Fix this", "Check", "Info" and "Good". Each item shows the numbers behind it and **how to fix it / how to practice**
  (thresholds are set for high-level players).
- **Balance events**: 10–20 moments where your balance point moved the most (only during the play). **Click one to play it at 0.25× speed.**
  The top view then draws the path of your balance point and numbers your steps.
  The tags are the likely causes (jump, doublestep, wide move, denser than usual, and so on), and below them is the step order.
  **"⚠ Unusually large"** marks events of 5 cm or more that are also at least 20% larger than the median event of this video.
- **Same-foot runs**: places where the same foot steps two or more times within a 16th note ("same panel" or "different panels, one foot").
  Click one to play it at 0.25×. The 16th note comes from the BPM: enter the song's BPM in **BPM** in the "This video:" row.
  If it is empty, the BPM is estimated from your steps ("est. ○"; it can be off by a factor of two).
  "Very short gap" means one step may be counted twice.
- **Landings**: panel lights (the machine's judgment) compared with the skeleton, and which part of the foot you used on each panel
  (toe / heel / whole foot).
- **Stats**: a list of numbers such as video length, steps, balance point sway, hip bounce, foot lift height, knee angle
  and balance point confidence (how well the upper body is visible).

### 5. Two cameras (feet + side)

A camera behind you at an angle, aimed at your feet, often does not show your upper body, so the balance point is guessed from your hips.
If you also analyze **a camera that filmed the same play from the side**, the side camera sees your upper body and the balance point is more accurate.

**When you add a video**, choose at the top of "+ Add video":

| Choice | When | What to do |
|---|---|---|
| Two cameras: a stream layout | One video shows the feet view and the side view next to each other (a stream layout) | Choose the video, press "Load picture", then drag a box around the **feet view** and another around the **side view**. The layout is remembered for pictures of the same size |
| Two cameras: two separate videos | The feet and the side were filmed as separate videos | Choose one video of the feet and one from the side. They are lined up in time automatically using the panel lights |

**To add a side camera to a video you already analyzed**, click **"+ Add a side camera"** in the "Side camera:" row below the video.

**Skeleton detection for the side camera** always uses "Accurate" so that it finds the shoulders, and it is slow
(about 1 hour for a 2.5-minute video, depending on the PC).

- **Run on this PC**: just wait.
- **Run on Colab** (free GPU, faster): the steps appear below the video.
  1. 1. Download the notebook, 2. Download the data.
  2. On [colab.research.google.com](https://colab.research.google.com), upload the notebook, run all cells, and choose the data zip.
  3. Upload the result zip you downloaded with "3. Upload the result".
  - Only in this case is the side camera's data sent to Google's servers.

**Check that it is used**:

- If **"Balance point: two cameras (side view for the upper body)"** is shown at the top, it is used.
  The "Side camera:" row below the video shows the time difference and how well the panel lights match.
- If "The side camera’s panels are not set correctly" appears, click **"Click the 4 panels in the side camera"**.
  "Calibrate pad" opens for the side camera video. Match the panels in the side view and click "Apply"
  (from the side, often only part of the pad is visible, so "[Click matching points](#the-33-grid-does-not-match-the-pad)" works well).
- "Show the side view" shows the side view small on top of the video. "Unpair" makes both videos one-camera videos again (no video is deleted).

**Notes**:

- The two-camera method now supports **only playing while holding the bar**. If the bar is not held most of the time, it is not used (the reason is shown).
- If one video already shows your upper body, you do not need a side camera.

**To quit**: just close the browser tab. The black window closes by itself after about 10 seconds.

## When the analysis does not work well

The status labels at the top (to the right of the video list), such as "Calibration: …" and "Balance point: …",
tell you how well the analysis worked.

### The 3×3 grid does not match the pad

Even with "Calibration: auto (panel lights)", the grid can be a little off the real pad.

1. Click **"Calibrate pad"** below the video.
2. Drag the **arrow dots** (centers of the ← ↓ ↑ → panels) or the **yellow corners** to match the real pad.
   - Drag inside the grid to move all of it.
   - Mouse wheel: zoom. Drag an empty area: move the view. Double-click: reset the view.
3. Click **"Apply"**. The video is analyzed again (about 1 minute; the skeleton is not detected again, so it is fast).

<img src="docs/images/en/calib.png" alt="Calibrate pad">

| No. | Button | When to use it |
|---|---|---|
| 1 | Click matching points | Only part of the pad is in the video, or dragging does not fit well (explained below) |
| 2 | Rotate 90° | The grid faces the wrong way (for example, ↑ and → are swapped) |
| 3 | Apply | Click when you are done. The video is analyzed again |
| 4 | Reset to auto | Stop using your manual calibration and go back to auto (panel lights) |

**If only part of the pad is in the video**, "Calibrate pad" → **"Click matching points"** is the most accurate.

<img src="docs/images/en/calib_click.png" alt="Click matching points">

1. Read the instructions (①). In the **top view on the right (②)**, click a **corner or center** of a panel that you can see in the video
   (the yellow box is your choice).
2. On the video, click **the same spot**.
3. Repeat for 4 or more points (not all on one straight line), then click **"Done" (③)** → "Apply".
   It is easier if you first move to a frame where the panels are lit. Press Esc to cancel.

### The grid is right, but the feet are all shifted

While calibrating, **drag the top view on the right** to move only the feet. The grid does not move
("Foot offset: right ○ cm, back ○ cm" is shown).

### Panels that do not light up / hands not in the video

Use the **"This video:"** row below the playback controls. Each video has its own settings.
When you change one, the video is analyzed again right away (the settings stay even if you calibrate again or click "Reset to auto").

| Setting | When to use it |
|---|---|
| Panels light up (**uncheck it**) | Machines whose panels do not light up when you step on them (for example, old white cabinets). Light from the speakers can reflect on the metal and look like panel lights, so the panels are judged wrong. When you uncheck it, an AI model (trained on videos from machines with panel lights) decides the panels from the skeleton (toe / heel become reference values). Videos where no panel lights can be found (for example, machines with white light frames) switch to this mode automatically |
| Left hand not in video / Right hand not in video | That hand is not in the video. The hand position guessed by the skeleton model is not used. The balance point uses a mirror of the other hand (or a relaxed, hanging arm) instead |
| Swap left and right feet | The left and right feet are the wrong way round (common when filming from the front). The video is analyzed again with the feet swapped |
| BPM | The song's BPM, used for "Same-foot runs" (within a 16th note). If empty, it is estimated from your steps and shown as "est. ○" |

If only the wrist is in the video and the elbow is cut off at the edge, the app automatically uses the real wrist position and an estimated elbow.

### What the labels mean

| Label | Meaning | What to do |
|---|---|---|
| Calibration: auto (panel lights) | The pad was found from the panel lights (this is normal) | If it is off, use "Calibrate pad" above |
| Calibration: auto (footprint groups, reference only) | No panel lights were found, so the pad was guessed from your footprints. It is often off | Fix it by hand with "Calibrate pad" |
| Calibration: none / Too few landings to calibrate the pad | The app cannot find the pad | Use "Click matching points", or film again so the pad is visible |
| Balance point: from the hips (upper body off screen) | Your upper body is not in the video, so the balance point is guessed from your hips | Film so your upper body is in the video, or add a [side camera](#5-two-cameras-feet--side) |
| Balance point: two cameras (side view for the upper body) | The balance point uses the upper body from the side camera | — |
| The side camera’s panels are not set correctly | The side camera's grid is off, so the two-camera balance point is not used | Click "Click the 4 panels in the side camera" and fix it |
| Right hand: ○% estimated (mirror of the other hand) | How often that hand was judged to be out of the video | If it is really not in the video, check "Right hand not in video" |
| No panel lights (an AI model guesses the panels from the skeleton) | "Panels light up" is unchecked | If the machine does light up, check it again |
| "Calibration: auto (panel lights)" but the grid looks wrong, or "Lights" shows lines when nothing is lit | The machine's panels do not light up, and light from the speakers is mistaken for panel lights | Uncheck "Panels light up" and fix the pad with "Calibrate pad" |
| confidence low | That step is uncertain, so it is not used in the stats | You can ignore it. If there are too many, try a different camera angle |

### The skeleton (feet) is off, or the left and right feet are swapped

- If you used "Fast", add the same video again with "+ Add video" and choose **"Accurate"** (it is added as a new item).
- When a foot is hidden by the bar or by the other foot, or the body is cut off at the edge of the video, the result will be less accurate.
- Videos filmed from the side at floor level, dark videos and shaky videos are better filmed again.

### The analysis shows "(error)"

- Add the video again with "+ Add video".
- If it still fails, please send a photo of the black window (the analysis server).
- To remove a result you do not need, delete the folder with the video's name inside the `data` folder in the install folder.

## Tips for filming

- Film from behind and above the player at an angle, with the phone at about waist height.
- Show the whole pad and the whole body (the upper body too, if you can).
- Keep the phone still (the camera position is checked every 2.5 seconds and corrected only when it moves a lot).
- It is OK to pick up the phone before or after playing (for example, to film the result screen).
  Parts without the pad and feet are left out of the analysis automatically.
- Videos filmed from the side at floor level cannot be analyzed, because the pad is not visible.

## Problems

| Problem | What to do |
|---|---|
| setup.bat stopped, or red text appeared | Check your internet connection and run setup.bat again. If it still fails, please send a photo of the screen |
| The browser does not open | Open http://127.0.0.1:8765 in your browser |
| "The server has stopped" appears | Double-click "DDR ステップ解析" on the desktop again |
| The analysis is very slow | Choose "Fast" for "Detection quality" when you add the video (the side camera always uses "Accurate", so use "Run on Colab") |
| The left and right feet are swapped | Check "Swap left and right feet" in the "This video:" row |

**Uninstall**: delete these:

- The extracted folder
- The desktop shortcut "DDR ステップ解析"
- The Python environment: `C:\Users\(your user name)\AppData\Local\ddr-pose`
- The models (about 360 MB): `C:\Users\(your user name)\.cache\rtmlib`

## Limits

- This is a 2D estimate from the video. cm values are estimates, using about 28 cm per panel and about 38 cm for the lower leg.
- One camera at an angle can measure the balance point only along the horizontal direction of the video (the app shows which direction).
- The two-camera balance point was built and checked on one video of play while holding the bar
  (reference only: compared with an AI's judgment of the images, the error along the feet camera's direction went from about 4 cm to about 1.7 cm).
  Play without holding the bar is not supported.
- Hands and the upper body outside the video are estimated. Frames where a foot is hidden by the bar or the other foot can be less accurate.
- The panel you stepped on and the number of steps come from the panel lights (taken as the correct answer).
  The skeleton decides which part of the foot (toe / heel) you used.
  Heel-up (tiptoe) is used to place the foot but is not shown, because a 2D skeleton cannot measure the heel's height well.
  For videos with "Panels light up" unchecked (machines without lights), an AI model guesses from the skeleton, so accuracy is lower
  (as a guide: it finds about 90% of the step timings, but it often picks the wrong panel or adds extra steps,
  so treat each single step as a reference only).

## Technical details

- **Pose**: YOLOX finds the player (every 10 frames) and RTMPose-x (Halpe26, with heel and toe points) finds 26 keypoints in every frame.
  Left / right labels are kept consistent over time with a Viterbi pass and checked against the pad geometry.
- **Camera motion**: the camera is treated as fixed. Every 2.5 seconds a keyframe is matched to the reference frame using background features;
  a new camera position is used only when it moves more than 3% of the width and the next keyframe agrees.
  Frames with no player, a camera that does not match, or feet far from the usual position (for example, filming the result screen) are not analyzed.
- **Pad calibration**: the arrow panels light up when stepped on. The lights over the whole video are added up on the reference frame,
  and the four bright areas give the four arrow centers. Fallback: footprint groups. Manual: "Calibrate pad".
- **Panel lights as the answer**: each step's panel comes from the lights. The skeleton decides heel / toe / whole foot.
  The lights are also used to fit the foot length and the height of the foot keypoints above the floor (3-stage analysis).
- **No lights**: when "Panels light up" is off, or fewer than 20 light onsets per minute are found, a learned model
  (`ddrpose/contact.py`, LightGBM trees exported to numpy, `ddrpose/models/contact_gbdt.npz`) finds the steps on the arrow panels
  from the skeleton. Tested on plays it had not seen: F1 0.19 (skeleton only) → 0.59.
- **Balance point**: Winter's segment mass model. The vertical direction uses the body axis (shoulder center → ankle center), not the video's vertical.
  Hidden arms are mirrored from the other arm or set to hang down.
- **Advice**: rule-based thresholds in `TH` in `ddrpose/analyze.py`. Advice text is written in Chinese, Japanese and English.

New in v2.0:

- **Panel light colours** (`ddrpose/glow.py`): each arrow panel's light colour (red or blue) is learned per video,
  and lights are read per panel in that colour. Reflections of the other colour are no longer counted as lights.
- **Which foot** (`assign_feet` in `ddrpose/analyze.py`): a Viterbi pass over the whole song decides the foot for every lit step.
  It uses each foot's distance to the lit panel, whether the skeleton saw that foot land, and the step pattern
  (two panels lit together → two feet; fast steps on different panels → usually alternate feet; jacks are not penalized).
- **Motion of every step** (`ddrpose/step_motion.py`): takeoff, lift height, path and settle for every final step,
  including the steps added from the lights. Videos without lights use the steps estimated by the model; their lift height
  only counts steps where the foot moved at least 0.3 panels (this drops false steps), so treat it as a rough guide.
- **Skeleton** (`ddrpose/kinematic_filter.py`): spikes are removed for both measurement and display.
  The displayed skeleton is also smoothed (strongly when slow, hardly when fast) and a planted foot is held at its own position.
- **Balance events** (`ddrpose/events.py`): only during play; ⚠ when an event is at least max(5 cm, 1.2 × the median event).
  **Same-foot runs**: the same foot within 1.35 × a 16th note (BPM entered by the user, or estimated from the steps, 100–200:
  how well the steps line up with the quarter, 8th and 16th note grid; not reliable for songs built on triplets).
- **Two cameras** (`ddrpose/pair.py`, `ddrpose/paired_com.py`): a stream layout is cropped into two videos (frame-synchronized);
  two separate videos are lined up by cross-correlating their panel lights. The side camera must also be calibrated
  (its lights must match the feet camera's). The balance point is then fused:
  the legs come from the feet camera, the upper body from the side camera (scaled by the side camera's ratio of upper-body to ankle motion),
  and the second direction comes from the side camera. This needs the bar to be held for at least half of the play.
  The side camera's skeleton can be detected on Google Colab (`tools/colab_pose.ipynb`).
- **Heel-up** is kept inside the analysis to place the foot on the pad, but it is not shown.
  For drawing, each step has `show_vec` (heel → toe): the heel drop is limited so the heel cannot pass the toes,
  lifts over the foot length are ignored, and unreliable directions are `null`.
- **Report** (`tools/make_report.py`, run from the source; needs Pillow and a Windows font, not in the ZIP package):
  a video with the skeleton, the top view and the balance point drawn on it, and an HTML page with slow-motion replays of events and same-foot runs.

Command line:

```
start.bat                                                        # or: python server.py  (--no-browser, --no-auto-exit)
python -m ddrpose.pose "D:\...\IMG_1194.MOV" data\IMG_1194       # preview video + pose detection
python -m ddrpose.analyze data\IMG_1194                          # analysis (run this again after changing thresholds)
python tools/make_report.py IMG_1194                             # report video + HTML into data\IMG_1194\report (needs Pillow)
```

Data per video in `data/<video>/`: `preview.mp4` (for the browser), `pose.npz` (skeleton), `motion.npz` (camera motion),
`glow.npz` (panel lights), `calib.json` (manual calibration and per-video settings), `analysis.json` (results),
`pair.json` (two cameras: which video is the other camera), `report/` (report video and HTML).
Stream layouts are remembered in `data/_layouts.json`.

## License

[MIT License](LICENSE) © xkamome

You are free to use, change and share this software (including for commercial use),
but you must keep the copyright notice (author: xkamome) and the license text.
