# 第 1 輪結果（Claude 執行）

## $ python experiments/v2/paired_eval.py prepare ax1
~~~
snap ax1 worktree -> C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\v2src_ax1
分析 C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\2026-12-14_ButterflyTwist_CSP17_994770_FC_side\v2_ax1
{"n_steps": 859}
分析 C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam\v2_ax1mono
{"n_steps": 655}
exit 0
~~~

## $ python experiments/v2/harness.py run ax1
~~~
2026-03-26_2 ax1 ok 6s {"n_steps": 657}
2026-10-10_DDR_41m26-43m36 ax1 ok 9s {"n_steps": 771}
2026-10-10_SpanishSnowyDance_footcam ax1 ok 5s {"n_steps": 539}
IMG_1194 ax1 ok 6s {"n_steps": 625}
video_586098237136699580-uQlHtUUy ax1 ok 4s {"n_steps": 431}
2026-12-10_01_Sulk_ESP14_PFC_footcam ax1 ok 6s {"n_steps": 366}
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax1 ok 12s {"n_steps": 655}
exit 0
~~~

## $ python experiments/v2/eval_com.py p5e ax1
~~~
2026-03-26_2
  p5e    n_ev=14 out_ev=0 dup_ev=0 inside=91.2 inside_act=90.7 n_still=73 dstat90=0.0158 dstat50=0.005 cover=100.0 sway=0.189 sway_all=0.222 peaks=[0.28, 0.26, 0.23, 0.2, 0.19, 0.19] mode=trunk src={'3': 100} keep=1.00/1.00
  ax1    n_ev=14 out_ev=0 dup_ev=0 inside=91.2 inside_act=90.7 n_still=73 dstat90=0.0158 dstat50=0.005 cover=100.0 sway=0.189 sway_all=0.222 peaks=[0.28, 0.26, 0.23, 0.2, 0.19, 0.19] mode=trunk src={'3': 100} keep=1.00/1.00
2026-10-10_DDR_41m26-43m36
  p5e    n_ev=20 out_ev=0 dup_ev=0 inside=98.4 inside_act=97.9 n_still=68 dstat90=0.0145 dstat50=0.003 cover=99.0 sway=0.116 sway_all=0.116 peaks=[0.34, 0.32, 0.3, 0.28, 0.27, 0.27] mode=trunk src={'1': 1, '2': 0, '3': 99} keep=1.00/1.00
  ax1    n_ev=20 out_ev=0 dup_ev=0 inside=98.4 inside_act=97.9 n_still=68 dstat90=0.0145 dstat50=0.003 cover=99.0 sway=0.116 sway_all=0.116 peaks=[0.34, 0.32, 0.3, 0.28, 0.27, 0.27] mode=trunk src={'1': 1, '2': 0, '3': 99} keep=1.00/1.00
2026-10-10_SpanishSnowyDance_footc
  p5e    n_ev=15 out_ev=0 dup_ev=0 inside=100.0 inside_act=100.0 n_still=175 dstat90=0.0116 dstat50=0.004 cover=100.0 sway=0.085 sway_all=0.094 peaks=[0.32, 0.27, 0.24, 0.23, 0.23, 0.22] mode=pelvis src={'0': 100} keep=1.00/1.00
  ax1    n_ev=15 out_ev=0 dup_ev=0 inside=100.0 inside_act=100.0 n_still=175 dstat90=0.0116 dstat50=0.004 cover=100.0 sway=0.085 sway_all=0.094 peaks=[0.32, 0.27, 0.24, 0.23, 0.23, 0.22] mode=pelvis src={'0': 100} keep=1.00/1.00
IMG_1194
  p5e    n_ev=15 out_ev=0 dup_ev=0 inside=84.3 inside_act=84.4 n_still=58 dstat90=0.0143 dstat50=0.006 cover=100.0 sway=0.174 sway_all=0.176 peaks=[0.62, 0.54, 0.5, 0.49, 0.42, 0.41] mode=trunk src={'0': 7, '1': 54, '2': 28, '3': 11} keep=1.00/1.00
  ax1    n_ev=15 out_ev=0 dup_ev=0 inside=84.3 inside_act=84.4 n_still=58 dstat90=0.0143 dstat50=0.006 cover=100.0 sway=0.174 sway_all=0.176 peaks=[0.62, 0.54, 0.5, 0.49, 0.42, 0.41] mode=trunk src={'0': 7, '1': 54, '2': 28, '3': 11} keep=1.00/1.00
video_586098237136699580-uQlHtUUy
  p5e    n_ev=13 out_ev=0 dup_ev=0 inside=91.9 inside_act=91.9 n_still=0 dstat90=None dstat50=None cover=100.0 sway=0.143 sway_all=0.143 peaks=[0.74, 0.55, 0.26, 0.24, 0.24, 0.22] mode=trunk src={'0': 0, '1': 0, '2': 0, '3': 99} keep=1.00/1.00
  ax1    n_ev=13 out_ev=0 dup_ev=0 inside=91.9 inside_act=91.9 n_still=0 dstat90=None dstat50=None cover=100.0 sway=0.143 sway_all=0.143 peaks=[0.74, 0.55, 0.26, 0.24, 0.24, 0.22] mode=trunk src={'0': 0, '1': 0, '2': 0, '3': 99} keep=1.00/1.00
2026-12-10_01_Sulk_ESP14_PFC_footc
  p5e    n_ev=13 out_ev=0 dup_ev=0 inside=99.8 inside_act=99.8 n_still=719 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.138 sway_all=0.232 peaks=[1.38, 0.16, 0.15, 0.15, 0.14, 0.12] mode=trunk src={'1': 32, '2': 64, '3': 5} keep=1.00/1.00
  ax1    n_ev=13 out_ev=0 dup_ev=0 inside=99.8 inside_act=99.8 n_still=719 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.138 sway_all=0.232 peaks=[1.38, 0.16, 0.15, 0.15, 0.14, 0.12] mode=trunk src={'1': 32, '2': 64, '3': 5} keep=1.00/1.00
2026-12-14_ButterflyTwist_CSP17_99
  p5e    n_ev=20 out_ev=0 dup_ev=0 inside=99.6 inside_act=99.8 n_still=1128 dstat90=0.014 dstat50=0.004 cover=100.0 sway=0.211 sway_all=0.231 peaks=[0.54, 0.53, 0.52, 0.51, 0.5, 0.49] mode=pelvis src={'0': 100} keep=1.00/1.00
  ax1    n_ev=20 out_ev=0 dup_ev=0 inside=72.6 inside_act=72.3 n_still=1128 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.115 sway_all=0.153 peaks=[0.18, 0.17, 0.17, 0.16, 0.16, 0.15] mode=pelvis src={'0': 100} keep=0.13/0.65
exit 0
~~~

## $ python experiments/v2/cmp_steps.py p5e ax1
~~~

=== 2026-03-26_2
  p5e: {"steps": 657, "lit": 643, "from_light": 515, "onsets": 832, "per_panel": {"↓": 217, "→": 217, "←": 175, "↑": 223}, "co_lit": 785, "colors": {"L": "b", "D": null, "U": null, "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": null, "R": 0.0}, "opposite": 2, "foot_panel": {"L←": 132, "L↑": 103, "L→": 2, "L↓": 75, "R↑": 80, "R→": 160, "R↓": 91}, "parts": {"未碰到": 170, "腳跟": 151, "腳掌中段": 69, "腳尖": 185, "全腳": 68}}
  ax1: {"steps": 657, "lit": 643, "from_light": 515, "onsets": 832, "per_panel": {"↓": 217, "→": 217, "←": 175, "↑": 223}, "co_lit": 785, "colors": {"L": "b", "D": null, "U": null, "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": null, "R": 0.0}, "opposite": 2, "foot_panel": {"L←": 132, "L↑": 103, "L→": 2, "L↓": 75, "R↑": 80, "R→": 160, "R↓": 91}, "parts": {"未碰到": 170, "腳跟": 151, "腳掌中段": 69, "腳尖": 185, "全腳": 68}}

=== 2026-10-10_DDR_41m26-43m36
  p5e: {"steps": 771, "lit": 613, "from_light": 272, "onsets": 588, "per_panel": {"↑": 224, "↓": 109, "←": 97, "→": 158}, "co_lit": 323, "colors": {"L": "b", "D": "b", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 0.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 93, "L↑": 106, "L→": 4, "L↓": 85, "R←": 1, "R↑": 138, "R→": 166, "R↓": 20}, "parts": {"腳尖": 438, "未碰到": 115, "全腳": 1, "腳掌中段": 48, "腳跟": 11}}
  ax1: {"steps": 771, "lit": 613, "from_light": 272, "onsets": 588, "per_panel": {"↑": 224, "↓": 109, "←": 97, "→": 158}, "co_lit": 323, "colors": {"L": "b", "D": "b", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 0.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 93, "L↑": 106, "L→": 4, "L↓": 85, "R←": 1, "R↑": 138, "R→": 166, "R↓": 20}, "parts": {"腳尖": 438, "未碰到": 115, "全腳": 1, "腳掌中段": 48, "腳跟": 11}}

=== 2026-10-10_SpanishSnowyDance_footcam
  p5e: {"steps": 539, "lit": 491, "from_light": 219, "onsets": 508, "per_panel": {"↑": 228, "←": 74, "→": 172, "↓": 34}, "co_lit": 277, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 90, "L↑": 95, "L→": 3, "L↓": 7, "R←": 2, "R↑": 116, "R→": 154, "R↓": 24}, "parts": {"腳尖": 340, "全腳": 67, "腳跟": 58, "未碰到": 15, "腳掌中段": 11}}
  ax1: {"steps": 539, "lit": 491, "from_light": 219, "onsets": 508, "per_panel": {"↑": 228, "←": 74, "→": 172, "↓": 34}, "co_lit": 277, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 90, "L↑": 95, "L→": 3, "L↓": 7, "R←": 2, "R↑": 116, "R→": 154, "R↓": 24}, "parts": {"腳尖": 340, "全腳": 67, "腳跟": 58, "未碰到": 15, "腳掌中段": 11}}

=== IMG_1194
  p5e: {"steps": 625, "lit": 611, "from_light": 425, "onsets": 721, "per_panel": {"↓": 225, "←": 199, "↑": 147, "→": 150}, "co_lit": 553, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 176, "L↑": 64, "L→": 1, "L↓": 81, "R↑": 70, "R→": 131, "R↓": 88}, "parts": {"腳尖": 216, "全腳": 41, "腳跟": 173, "腳掌中段": 76, "未碰到": 105}}
  ax1: {"steps": 625, "lit": 611, "from_light": 425, "onsets": 721, "per_panel": {"↓": 225, "←": 199, "↑": 147, "→": 150}, "co_lit": 553, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 176, "L↑": 64, "L→": 1, "L↓": 81, "R↑": 70, "R→": 131, "R↓": 88}, "parts": {"腳尖": 216, "全腳": 41, "腳跟": 173, "腳掌中段": 76, "未碰到": 105}}

=== video_586098237136699580-uQlHtUUy
  p5e: {"steps": 431, "lit": 418, "from_light": 384, "onsets": 462, "per_panel": {"←": 114, "↑": 131, "↓": 151, "→": 66}, "co_lit": 329, "colors": {"L": "b", "D": "r", "U": "r", "R": null}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": null}, "opposite": 8, "foot_panel": {"L←": 105, "L↑": 54, "L→": 8, "L↓": 65, "R↑": 62, "R→": 56, "R↓": 68}, "parts": {"全腳": 36, "腳尖": 170, "未碰到": 153, "腳跟": 42, "腳掌中段": 17}}
  ax1: {"steps": 431, "lit": 418, "from_light": 384, "onsets": 462, "per_panel": {"←": 114, "↑": 131, "↓": 151, "→": 66}, "co_lit": 329, "colors": {"L": "b", "D": "r", "U": "r", "R": null}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": null}, "opposite": 8, "foot_panel": {"L←": 105, "L↑": 54, "L→": 8, "L↓": 65, "R↑": 62, "R→": 56, "R↓": 68}, "parts": {"全腳": 36, "腳尖": 170, "未碰到": 153, "腳跟": 42, "腳掌中段": 17}}

=== 2026-12-10_01_Sulk_ESP14_PFC_footcam
  p5e: {"steps": 366, "lit": 329, "from_light": 258, "onsets": 336, "per_panel": {"←": 123, "↓": 38, "→": 80, "↑": 95}, "co_lit": 216, "colors": {"L": "b", "D": null, "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 115, "L↑": 43, "L↓": 5, "R←": 1, "R↑": 58, "R→": 77, "R↓": 30}, "parts": {"腳跟": 17, "腳尖": 255, "全腳": 8, "腳掌中段": 29, "未碰到": 20}}
  ax1: {"steps": 366, "lit": 329, "from_light": 258, "onsets": 336, "per_panel": {"←": 123, "↓": 38, "→": 80, "↑": 95}, "co_lit": 216, "colors": {"L": "b", "D": null, "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 115, "L↑": 43, "L↓": 5, "R←": 1, "R↑": 58, "R→": 77, "R↓": 30}, "parts": {"腳跟": 17, "腳尖": 255, "全腳": 8, "腳掌中段": 29, "未碰到": 20}}

=== 2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam
  p5e: {"steps": 655, "lit": 567, "from_light": 238, "onsets": 544, "per_panel": {"↓": 78, "→": 162, "←": 163, "↑": 141}, "co_lit": 381, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 0, "foot_panel": {"L←": 165, "L↑": 58, "L↓": 44, "R↑": 91, "R→": 164, "R↓": 45}, "parts": {"腳尖": 446, "腳跟": 81, "全腳": 22, "腳掌中段": 12, "未碰到": 6}}
  ax1: {"steps": 655, "lit": 567, "from_light": 238, "onsets": 544, "per_panel": {"↓": 78, "→": 162, "←": 163, "↑": 141}, "co_lit": 381, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 0, "foot_panel": {"L←": 165, "L↑": 58, "L↓": 44, "R↑": 91, "R→": 164, "R↓": 45}, "parts": {"腳尖": 446, "腳跟": 81, "全腳": 22, "腳掌中段": 12, "未碰到": 6}}
exit 0
~~~

## $ python experiments/v2/paired_eval.py score ax1
~~~
2026-03-26_2 ax1 steps 相同 True kpts 相同 True 變動 []
2026-10-10_DDR_41m26-43m36 ax1 steps 相同 True kpts 相同 True 變動 []
2026-10-10_SpanishSnowyDance_footcam ax1 steps 相同 True kpts 相同 True 變動 []
IMG_1194 ax1 steps 相同 True kpts 相同 True 變動 []
video_586098237136699580-uQlHtUUy ax1 steps 相同 True kpts 相同 True 變動 []
2026-12-10_01_Sulk_ESP14_PFC_footcam ax1 steps 相同 True kpts 相同 True 變動 []
com_Sulk foot 峰值 / 對照 10 4
  before MAE=0.0218 zero=0.1179 medians=0.092/0.101 ratio=0.91 corr=0.985 sign=10/10 large=6/6
  after MAE=0.0218 zero=0.1179 medians=0.092/0.101 ratio=0.91 corr=0.985 sign=10/10 large=6/6
  對照平均絕對位移 Astra / before / after [0.0178 0.0244 0.0244]
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax1 steps 相同 True kpts 相同 True 變動 ['advice', 'event_stats', 'view', 'frames', 'metrics', 'events']
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax1mono steps 相同 True kpts 相同 True 變動 []
2026-12-14_ButterflyTwist_CSP17_994770_FC_side ax1 steps 相同 True kpts 相同 True 變動 []
融合 {'side_axis': [0.8552784384549532, 0.5181686913680301], 'upper_gain': 0.1307, 'held_pct': 98.7, 'frames': 6545, 'ranges': [[1397, 7941]]}
v2_p5e {'com_mode': 'pelvis', 'com_axis': '斜向（↗↙）', 'com_sway': 0.206, 'com_sway_cm': 5.8, 'com_bias': -0.229, 'com_center_pct': 91.5, 'com_rel_feet': -0.22, 'com_conf': 0.18, 'com_source_pct': {'pelvis': 100.0, 'interpolated': 0.0, 'single_shoulder': 0.0, 'trunk': 0.0}}
事件 (秒, 格) [(27.8, 0.492), (39.883, 0.495), (42.433, 0.431), (51.467, 0.512), (65.783, 0.487), (66.417, 0.43), (68.517, 0.522), (82.683, -0.44), (86.7, -0.455), (93.533, -0.492), (94.233, -0.451), (97.283, 0.435), (105.117, 0.452), (106.85, 0.436), (109.517, 0.433), (112.617, 0.5), (113.983, 0.53), (128.25, 0.433), (129.483, 0.44), (131.833, -0.542)]
v2_ax1 {'com_mode': 'pelvis', 'com_axis': '斜向（↗↙）', 'com_sway': 0.057, 'com_sway_cm': 1.6, 'com_bias': -0.225, 'com_center_pct': 100.0, 'com_rel_feet': -0.208, 'com_conf': 0.18, 'com_source_pct': {'pelvis': 100.0, 'interpolated': 0.0, 'single_shoulder': 0.0, 'trunk': 0.0}}
事件 (秒, 格) [(32.333, 0.131), (33.717, 0.127), (37.1, 0.134), (39.9, 0.169), (42.417, 0.131), (44.583, 0.13), (51.483, 0.152), (93.083, 0.151), (97.283, 0.137), (106.833, 0.126), (108.733, 0.129), (109.5, 0.132), (111.083, 0.129), (112.617, 0.171), (114.1, 0.162), (127.333, 0.153), (128.75, 0.141), (129.45, 0.159), (131.283, 0.127), (131.933, -0.185)]
com foot 峰值 / 對照 20 6
  before MAE=0.3108 zero=0.1592 medians=0.455/0.137 ratio=3.32 corr=0.854 sign=20/20 large=18/18
  after MAE=0.0672 zero=0.1592 medians=0.114/0.137 ratio=0.83 corr=0.873 sign=20/20 large=18/18
  對照平均絕對位移 Astra / before / after [0.0735 0.0439 0.0411]
com side 峰值 / 對照 20 6
  before MAE=0.0670 zero=0.0711 medians=0.098/0.064 ratio=1.53 corr=0.622 sign=17/20 large=7/8
  after MAE=0.0509 zero=0.0711 medians=0.043/0.064 ratio=0.68 corr=0.699 sign=15/20 large=6/8
  對照平均絕對位移 Astra / before / after [0.0824 0.1396 0.1015]
com_side2 foot 峰值 / 對照 14 6
  before MAE=0.1247 zero=0.1024 medians=0.162/0.091 ratio=1.77 corr=0.731 sign=12/14 large=7/7
  after MAE=0.0477 zero=0.1024 medians=0.064/0.091 ratio=0.70 corr=0.844 sign=13/14 large=7/7
  對照平均絕對位移 Astra / before / after [0.0304 0.0261 0.0211]
com_side2 side 峰值 / 對照 14 6
  before MAE=0.2246 zero=0.1525 medians=0.340/0.126 ratio=2.70 corr=0.648 sign=11/14 large=9/11
  after MAE=0.0658 zero=0.1525 medians=0.115/0.126 ratio=0.91 corr=0.881 sign=13/14 large=10/11
  對照平均絕對位移 Astra / before / after [0.0613 0.0236 0.0228]
主軸投影最大捨入差 0.0013140000000000096 踏板中位數 [0.087 0.43 ]
exit 0
~~~

## Claude 的審查與隱藏驗收題（只給總數，不給逐題）

隱藏題 19 題（10 大偏移、8 隨機、1 對照），時間點都避開開發題 ±1 秒。單位：格。MAE 越小越好；「全 0」是一律回答沒移動的分數，要贏過它才算有用。

| 版本 | 軸 | MAE | 全 0 | 程式/Astra 幅度比 | 相關 | 方向（大偏移） |
|---|---|---|---|---|---|---|
| p5e 腳部 | 腳部軸 | 0.140 | 0.139 | 1.37 | 0.84 | 10/12 |
| **ax1** | 腳部軸 | **0.094** | 0.139 | **0.49** | 0.78 | 11/12 |
| p5u 側面單獨 | 側軸 | **0.065** | 0.085 | 0.98 | 0.65 | 9/9 |
| **ax1** | 側軸 | 0.091 | 0.085 | 0.91 | 0.54 | 9/9 |
| p5e | 2D 距離 | 0.205 | 0.180 | | | |
| ax1 | 2D 距離 | **0.147** | 0.180 | | | |

我的判讀：
1. 腳部軸進步，但在隱藏題上幅度只有 Astra 的一半（開發題是 0.83）：可能縮過頭。開發題的 0.07 有一部分是因為題目剛好是 p5e 的大峰值。
2. 側軸**變差**：輸給側面鏡頭自己原本的 com_obs（0.065），也輸給全 0。也就是融合後側軸那一半反而不如直接用側面鏡頭的重心。
3. 994 eval_com 的 inside（重心在兩腳之間的比例）從 99.6% 掉到 72.6%。請查原因：是重心真的在腳後方（扶桿後靠），還是原點／中位數對齊造成的假象。
4. `com_act = use` 會改掉事件與統計的區間，這點可以接受，但請在報告說明。

## 第 2 輪請做

- 修第 2 點：側軸那一半至少不能比 p5u 側面單獨差（例如側軸直接沿用側面 com_obs 的位移，只用模型補腳部軸）。
- 查第 1、3 點；不要為了對隱藏題的分數去調常數（你看不到題目，只能用物理／資料上說得通的理由）。
- 一樣寫 ASTRA_RUN.md（標籤用 ax2），我跑完再給你結果。這是倒數第二輪。

# 第 2 輪結果（Claude 執行）

## $ python experiments/v2/paired_eval.py prepare ax2
~~~
snap ax2 worktree -> C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\v2src_ax2
分析 C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\2026-12-14_ButterflyTwist_CSP17_994770_FC_side\v2_ax2
{"n_steps": 859}
分析 C:\Users\toko\Toko_Claude_works\step-astra\experiments\cache\2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam\v2_ax2mono
{"n_steps": 655}
exit 0
~~~

## $ python experiments/v2/harness.py run ax2
~~~
2026-03-26_2 ax2 ok 5s {"n_steps": 657}
2026-10-10_DDR_41m26-43m36 ax2 ok 9s {"n_steps": 771}
2026-10-10_SpanishSnowyDance_footcam ax2 ok 5s {"n_steps": 539}
IMG_1194 ax2 ok 5s {"n_steps": 625}
video_586098237136699580-uQlHtUUy ax2 ok 4s {"n_steps": 431}
2026-12-10_01_Sulk_ESP14_PFC_footcam ax2 ok 6s {"n_steps": 366}
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax2 ok 12s {"n_steps": 655}
exit 0
~~~

## $ python experiments/v2/eval_com.py p5e ax1 ax2
~~~
2026-03-26_2
  p5e    n_ev=14 out_ev=0 dup_ev=0 inside=91.2 inside_act=90.7 n_still=73 dstat90=0.0158 dstat50=0.005 cover=100.0 sway=0.189 sway_all=0.222 peaks=[0.28, 0.26, 0.23, 0.2, 0.19, 0.19] mode=trunk src={'3': 100} keep=1.00/1.00
  ax1    n_ev=14 out_ev=0 dup_ev=0 inside=91.2 inside_act=90.7 n_still=73 dstat90=0.0158 dstat50=0.005 cover=100.0 sway=0.189 sway_all=0.222 peaks=[0.28, 0.26, 0.23, 0.2, 0.19, 0.19] mode=trunk src={'3': 100} keep=1.00/1.00
  ax2    n_ev=14 out_ev=0 dup_ev=0 inside=91.2 inside_act=90.7 n_still=73 dstat90=0.0158 dstat50=0.005 cover=100.0 sway=0.189 sway_all=0.222 peaks=[0.28, 0.26, 0.23, 0.2, 0.19, 0.19] mode=trunk src={'3': 100} keep=1.00/1.00
2026-10-10_DDR_41m26-43m36
  p5e    n_ev=20 out_ev=0 dup_ev=0 inside=98.4 inside_act=97.9 n_still=68 dstat90=0.0145 dstat50=0.003 cover=99.0 sway=0.116 sway_all=0.116 peaks=[0.34, 0.32, 0.3, 0.28, 0.27, 0.27] mode=trunk src={'1': 1, '2': 0, '3': 99} keep=1.00/1.00
  ax1    n_ev=20 out_ev=0 dup_ev=0 inside=98.4 inside_act=97.9 n_still=68 dstat90=0.0145 dstat50=0.003 cover=99.0 sway=0.116 sway_all=0.116 peaks=[0.34, 0.32, 0.3, 0.28, 0.27, 0.27] mode=trunk src={'1': 1, '2': 0, '3': 99} keep=1.00/1.00
  ax2    n_ev=20 out_ev=0 dup_ev=0 inside=98.4 inside_act=97.9 n_still=68 dstat90=0.0145 dstat50=0.003 cover=99.0 sway=0.116 sway_all=0.116 peaks=[0.34, 0.32, 0.3, 0.28, 0.27, 0.27] mode=trunk src={'1': 1, '2': 0, '3': 99} keep=1.00/1.00
2026-10-10_SpanishSnowyDance_footc
  p5e    n_ev=15 out_ev=0 dup_ev=0 inside=100.0 inside_act=100.0 n_still=175 dstat90=0.0116 dstat50=0.004 cover=100.0 sway=0.085 sway_all=0.094 peaks=[0.32, 0.27, 0.24, 0.23, 0.23, 0.22] mode=pelvis src={'0': 100} keep=1.00/1.00
  ax1    n_ev=15 out_ev=0 dup_ev=0 inside=100.0 inside_act=100.0 n_still=175 dstat90=0.0116 dstat50=0.004 cover=100.0 sway=0.085 sway_all=0.094 peaks=[0.32, 0.27, 0.24, 0.23, 0.23, 0.22] mode=pelvis src={'0': 100} keep=1.00/1.00
  ax2    n_ev=15 out_ev=0 dup_ev=0 inside=100.0 inside_act=100.0 n_still=175 dstat90=0.0116 dstat50=0.004 cover=100.0 sway=0.085 sway_all=0.094 peaks=[0.32, 0.27, 0.24, 0.23, 0.23, 0.22] mode=pelvis src={'0': 100} keep=1.00/1.00
IMG_1194
  p5e    n_ev=15 out_ev=0 dup_ev=0 inside=84.3 inside_act=84.4 n_still=58 dstat90=0.0143 dstat50=0.006 cover=100.0 sway=0.174 sway_all=0.176 peaks=[0.62, 0.54, 0.5, 0.49, 0.42, 0.41] mode=trunk src={'0': 7, '1': 54, '2': 28, '3': 11} keep=1.00/1.00
  ax1    n_ev=15 out_ev=0 dup_ev=0 inside=84.3 inside_act=84.4 n_still=58 dstat90=0.0143 dstat50=0.006 cover=100.0 sway=0.174 sway_all=0.176 peaks=[0.62, 0.54, 0.5, 0.49, 0.42, 0.41] mode=trunk src={'0': 7, '1': 54, '2': 28, '3': 11} keep=1.00/1.00
  ax2    n_ev=15 out_ev=0 dup_ev=0 inside=84.3 inside_act=84.4 n_still=58 dstat90=0.0143 dstat50=0.006 cover=100.0 sway=0.174 sway_all=0.176 peaks=[0.62, 0.54, 0.5, 0.49, 0.42, 0.41] mode=trunk src={'0': 7, '1': 54, '2': 28, '3': 11} keep=1.00/1.00
video_586098237136699580-uQlHtUUy
  p5e    n_ev=13 out_ev=0 dup_ev=0 inside=91.9 inside_act=91.9 n_still=0 dstat90=None dstat50=None cover=100.0 sway=0.143 sway_all=0.143 peaks=[0.74, 0.55, 0.26, 0.24, 0.24, 0.22] mode=trunk src={'0': 0, '1': 0, '2': 0, '3': 99} keep=1.00/1.00
  ax1    n_ev=13 out_ev=0 dup_ev=0 inside=91.9 inside_act=91.9 n_still=0 dstat90=None dstat50=None cover=100.0 sway=0.143 sway_all=0.143 peaks=[0.74, 0.55, 0.26, 0.24, 0.24, 0.22] mode=trunk src={'0': 0, '1': 0, '2': 0, '3': 99} keep=1.00/1.00
  ax2    n_ev=13 out_ev=0 dup_ev=0 inside=91.9 inside_act=91.9 n_still=0 dstat90=None dstat50=None cover=100.0 sway=0.143 sway_all=0.143 peaks=[0.74, 0.55, 0.26, 0.24, 0.24, 0.22] mode=trunk src={'0': 0, '1': 0, '2': 0, '3': 99} keep=1.00/1.00
2026-12-10_01_Sulk_ESP14_PFC_footc
  p5e    n_ev=13 out_ev=0 dup_ev=0 inside=99.8 inside_act=99.8 n_still=719 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.138 sway_all=0.232 peaks=[1.38, 0.16, 0.15, 0.15, 0.14, 0.12] mode=trunk src={'1': 32, '2': 64, '3': 5} keep=1.00/1.00
  ax1    n_ev=13 out_ev=0 dup_ev=0 inside=99.8 inside_act=99.8 n_still=719 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.138 sway_all=0.232 peaks=[1.38, 0.16, 0.15, 0.15, 0.14, 0.12] mode=trunk src={'1': 32, '2': 64, '3': 5} keep=1.00/1.00
  ax2    n_ev=13 out_ev=0 dup_ev=0 inside=99.8 inside_act=99.8 n_still=719 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.138 sway_all=0.232 peaks=[1.38, 0.16, 0.15, 0.15, 0.14, 0.12] mode=trunk src={'1': 32, '2': 64, '3': 5} keep=1.00/1.00
2026-12-14_ButterflyTwist_CSP17_99
  p5e    n_ev=20 out_ev=0 dup_ev=0 inside=99.6 inside_act=99.8 n_still=1128 dstat90=0.014 dstat50=0.004 cover=100.0 sway=0.211 sway_all=0.231 peaks=[0.54, 0.53, 0.52, 0.51, 0.5, 0.49] mode=pelvis src={'0': 100} keep=1.00/1.00
  ax1    n_ev=20 out_ev=0 dup_ev=0 inside=72.6 inside_act=72.3 n_still=1128 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.115 sway_all=0.153 peaks=[0.18, 0.17, 0.17, 0.16, 0.16, 0.15] mode=pelvis src={'0': 100} keep=0.13/0.65
  ax2    n_ev=20 out_ev=0 dup_ev=0 inside=72.0 inside_act=71.6 n_still=1128 dstat90=0.01 dstat50=0.003 cover=100.0 sway=0.121 sway_all=0.158 peaks=[0.2, 0.2, 0.19, 0.19, 0.19, 0.18] mode=pelvis src={'0': 100} keep=0.16/0.69
exit 0
~~~

## $ python experiments/v2/cmp_steps.py p5e ax2
~~~

=== 2026-03-26_2
  p5e: {"steps": 657, "lit": 643, "from_light": 515, "onsets": 832, "per_panel": {"↓": 217, "→": 217, "←": 175, "↑": 223}, "co_lit": 785, "colors": {"L": "b", "D": null, "U": null, "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": null, "R": 0.0}, "opposite": 2, "foot_panel": {"L←": 132, "L↑": 103, "L→": 2, "L↓": 75, "R↑": 80, "R→": 160, "R↓": 91}, "parts": {"未碰到": 170, "腳跟": 151, "腳掌中段": 69, "腳尖": 185, "全腳": 68}}
  ax2: {"steps": 657, "lit": 643, "from_light": 515, "onsets": 832, "per_panel": {"↓": 217, "→": 217, "←": 175, "↑": 223}, "co_lit": 785, "colors": {"L": "b", "D": null, "U": null, "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": null, "R": 0.0}, "opposite": 2, "foot_panel": {"L←": 132, "L↑": 103, "L→": 2, "L↓": 75, "R↑": 80, "R→": 160, "R↓": 91}, "parts": {"未碰到": 170, "腳跟": 151, "腳掌中段": 69, "腳尖": 185, "全腳": 68}}

=== 2026-10-10_DDR_41m26-43m36
  p5e: {"steps": 771, "lit": 613, "from_light": 272, "onsets": 588, "per_panel": {"↑": 224, "↓": 109, "←": 97, "→": 158}, "co_lit": 323, "colors": {"L": "b", "D": "b", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 0.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 93, "L↑": 106, "L→": 4, "L↓": 85, "R←": 1, "R↑": 138, "R→": 166, "R↓": 20}, "parts": {"腳尖": 438, "未碰到": 115, "全腳": 1, "腳掌中段": 48, "腳跟": 11}}
  ax2: {"steps": 771, "lit": 613, "from_light": 272, "onsets": 588, "per_panel": {"↑": 224, "↓": 109, "←": 97, "→": 158}, "co_lit": 323, "colors": {"L": "b", "D": "b", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 0.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 93, "L↑": 106, "L→": 4, "L↓": 85, "R←": 1, "R↑": 138, "R→": 166, "R↓": 20}, "parts": {"腳尖": 438, "未碰到": 115, "全腳": 1, "腳掌中段": 48, "腳跟": 11}}

=== 2026-10-10_SpanishSnowyDance_footcam
  p5e: {"steps": 539, "lit": 491, "from_light": 219, "onsets": 508, "per_panel": {"↑": 228, "←": 74, "→": 172, "↓": 34}, "co_lit": 277, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 90, "L↑": 95, "L→": 3, "L↓": 7, "R←": 2, "R↑": 116, "R→": 154, "R↓": 24}, "parts": {"腳尖": 340, "全腳": 67, "腳跟": 58, "未碰到": 15, "腳掌中段": 11}}
  ax2: {"steps": 539, "lit": 491, "from_light": 219, "onsets": 508, "per_panel": {"↑": 228, "←": 74, "→": 172, "↓": 34}, "co_lit": 277, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 5, "foot_panel": {"L←": 90, "L↑": 95, "L→": 3, "L↓": 7, "R←": 2, "R↑": 116, "R→": 154, "R↓": 24}, "parts": {"腳尖": 340, "全腳": 67, "腳跟": 58, "未碰到": 15, "腳掌中段": 11}}

=== IMG_1194
  p5e: {"steps": 625, "lit": 611, "from_light": 425, "onsets": 721, "per_panel": {"↓": 225, "←": 199, "↑": 147, "→": 150}, "co_lit": 553, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 176, "L↑": 64, "L→": 1, "L↓": 81, "R↑": 70, "R→": 131, "R↓": 88}, "parts": {"腳尖": 216, "全腳": 41, "腳跟": 173, "腳掌中段": 76, "未碰到": 105}}
  ax2: {"steps": 625, "lit": 611, "from_light": 425, "onsets": 721, "per_panel": {"↓": 225, "←": 199, "↑": 147, "→": 150}, "co_lit": 553, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 176, "L↑": 64, "L→": 1, "L↓": 81, "R↑": 70, "R→": 131, "R↓": 88}, "parts": {"腳尖": 216, "全腳": 41, "腳跟": 173, "腳掌中段": 76, "未碰到": 105}}

=== video_586098237136699580-uQlHtUUy
  p5e: {"steps": 431, "lit": 418, "from_light": 384, "onsets": 462, "per_panel": {"←": 114, "↑": 131, "↓": 151, "→": 66}, "co_lit": 329, "colors": {"L": "b", "D": "r", "U": "r", "R": null}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": null}, "opposite": 8, "foot_panel": {"L←": 105, "L↑": 54, "L→": 8, "L↓": 65, "R↑": 62, "R→": 56, "R↓": 68}, "parts": {"全腳": 36, "腳尖": 170, "未碰到": 153, "腳跟": 42, "腳掌中段": 17}}
  ax2: {"steps": 431, "lit": 418, "from_light": 384, "onsets": 462, "per_panel": {"←": 114, "↑": 131, "↓": 151, "→": 66}, "co_lit": 329, "colors": {"L": "b", "D": "r", "U": "r", "R": null}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": null}, "opposite": 8, "foot_panel": {"L←": 105, "L↑": 54, "L→": 8, "L↓": 65, "R↑": 62, "R→": 56, "R↓": 68}, "parts": {"全腳": 36, "腳尖": 170, "未碰到": 153, "腳跟": 42, "腳掌中段": 17}}

=== 2026-12-10_01_Sulk_ESP14_PFC_footcam
  p5e: {"steps": 366, "lit": 329, "from_light": 258, "onsets": 336, "per_panel": {"←": 123, "↓": 38, "→": 80, "↑": 95}, "co_lit": 216, "colors": {"L": "b", "D": null, "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 115, "L↑": 43, "L↓": 5, "R←": 1, "R↑": 58, "R→": 77, "R↓": 30}, "parts": {"腳跟": 17, "腳尖": 255, "全腳": 8, "腳掌中段": 29, "未碰到": 20}}
  ax2: {"steps": 366, "lit": 329, "from_light": 258, "onsets": 336, "per_panel": {"←": 123, "↓": 38, "→": 80, "↑": 95}, "co_lit": 216, "colors": {"L": "b", "D": null, "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": null, "U": 1.0, "R": 0.0}, "opposite": 1, "foot_panel": {"L←": 115, "L↑": 43, "L↓": 5, "R←": 1, "R↑": 58, "R→": 77, "R↓": 30}, "parts": {"腳跟": 17, "腳尖": 255, "全腳": 8, "腳掌中段": 29, "未碰到": 20}}

=== 2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam
  p5e: {"steps": 655, "lit": 567, "from_light": 238, "onsets": 544, "per_panel": {"↓": 78, "→": 162, "←": 163, "↑": 141}, "co_lit": 381, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 0, "foot_panel": {"L←": 165, "L↑": 58, "L↓": 44, "R↑": 91, "R→": 164, "R↓": 45}, "parts": {"腳尖": 446, "腳跟": 81, "全腳": 22, "腳掌中段": 12, "未碰到": 6}}
  ax2: {"steps": 655, "lit": 567, "from_light": 238, "onsets": 544, "per_panel": {"↓": 78, "→": 162, "←": 163, "↑": 141}, "co_lit": 381, "colors": {"L": "b", "D": "r", "U": "r", "R": "b"}, "red_share": {"L": 0.0, "D": 1.0, "U": 1.0, "R": 0.0}, "opposite": 0, "foot_panel": {"L←": 165, "L↑": 58, "L↓": 44, "R↑": 91, "R→": 164, "R↓": 45}, "parts": {"腳尖": 446, "腳跟": 81, "全腳": 22, "腳掌中段": 12, "未碰到": 6}}
exit 0
~~~

## $ python experiments/v2/paired_eval.py score ax2
~~~
2026-03-26_2 ax2 steps 相同 True kpts 相同 True 變動 []
2026-10-10_DDR_41m26-43m36 ax2 steps 相同 True kpts 相同 True 變動 []
2026-10-10_SpanishSnowyDance_footcam ax2 steps 相同 True kpts 相同 True 變動 []
IMG_1194 ax2 steps 相同 True kpts 相同 True 變動 []
video_586098237136699580-uQlHtUUy ax2 steps 相同 True kpts 相同 True 變動 []
2026-12-10_01_Sulk_ESP14_PFC_footcam ax2 steps 相同 True kpts 相同 True 變動 []
com_Sulk foot 峰值 / 對照 10 4
  before MAE=0.0218 zero=0.1179 medians=0.092/0.101 ratio=0.91 corr=0.985 sign=10/10 large=6/6
  after MAE=0.0218 zero=0.1179 medians=0.092/0.101 ratio=0.91 corr=0.985 sign=10/10 large=6/6
  對照平均絕對位移 Astra / before / after [0.0178 0.0244 0.0244]
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax2 steps 相同 True kpts 相同 True 變動 ['metrics', 'view', 'events', 'frames', 'event_stats', 'advice']
2026-12-14_ButterflyTwist_CSP17_994770_FC_footcam ax2mono steps 相同 True kpts 相同 True 變動 []
2026-12-14_ButterflyTwist_CSP17_994770_FC_side ax2 steps 相同 True kpts 相同 True 變動 []
融合 {'side_axis': [0.855, 0.518], 'side_source': 'com_obs', 'upper_proxy': 'ankle', 'upper_gain': 0.2267, 'upper_corr': 0.3839, 'held_pct': 98.7, 'frames': 6545, 'ranges': [[1397, 7941]]}
v2_p5e {'com_mode': 'pelvis', 'com_axis': '斜向（↗↙）', 'com_sway': 0.206, 'com_sway_cm': 5.8, 'com_bias': -0.229, 'com_center_pct': 91.5, 'com_rel_feet': -0.22, 'com_conf': 0.18, 'com_source_pct': {'pelvis': 100.0, 'interpolated': 0.0, 'single_shoulder': 0.0, 'trunk': 0.0}}
事件 (秒, 格) [(27.8, 0.492), (39.883, 0.495), (42.433, 0.431), (51.467, 0.512), (65.783, 0.487), (66.417, 0.43), (68.517, 0.522), (82.683, -0.44), (86.7, -0.455), (93.533, -0.492), (94.233, -0.451), (97.283, 0.435), (105.117, 0.452), (106.85, 0.436), (109.517, 0.433), (112.617, 0.5), (113.983, 0.53), (128.25, 0.433), (129.483, 0.44), (131.833, -0.542)]
v2_ax2 {'com_mode': 'pelvis', 'com_axis': '斜向（↗↙）', 'com_sway': 0.071, 'com_sway_cm': 2.0, 'com_bias': -0.225, 'com_center_pct': 100.0, 'com_rel_feet': -0.202, 'com_conf': 0.18, 'com_source_pct': {'pelvis': 100.0, 'interpolated': 0.0, 'single_shoulder': 0.0, 'trunk': 0.0}}
事件 (秒, 格) [(27.733, 0.177), (32.333, 0.179), (33.717, 0.17), (35.667, 0.166), (37.083, 0.169), (39.883, 0.188), (44.567, 0.171), (65.733, 0.169), (93.067, 0.189), (97.267, 0.165), (104.017, 0.179), (108.733, 0.176), (109.467, 0.172), (111.083, 0.167), (112.633, 0.2), (114.1, 0.199), (127.35, 0.168), (128.733, 0.177), (129.433, 0.194), (132.1, -0.183)]
com foot 峰值 / 對照 20 6
  before MAE=0.3108 zero=0.1592 medians=0.455/0.137 ratio=3.32 corr=0.854 sign=20/20 large=18/18
  after MAE=0.0436 zero=0.1592 medians=0.134/0.137 ratio=0.98 corr=0.915 sign=20/20 large=18/18
  對照平均絕對位移 Astra / before / after [0.0735 0.0439 0.0553]
com side 峰值 / 對照 20 6
  before MAE=0.0670 zero=0.0711 medians=0.098/0.064 ratio=1.53 corr=0.622 sign=17/20 large=7/8
  after MAE=0.0670 zero=0.0711 medians=0.098/0.064 ratio=1.53 corr=0.622 sign=17/20 large=7/8
  對照平均絕對位移 Astra / before / after [0.0824 0.1396 0.0999]
com 2D 峰值 / 對照 20 6
  峰值 平均向量誤差 全零 / before / after [0.1816 0.3911 0.0925]
  對照 平均向量誤差 全零 / before / after [0.116  0.1748 0.1013]
com_side2 foot 峰值 / 對照 14 6
  before MAE=0.1247 zero=0.1024 medians=0.162/0.091 ratio=1.77 corr=0.731 sign=12/14 large=7/7
  after MAE=0.0355 zero=0.1024 medians=0.091/0.091 ratio=0.99 corr=0.911 sign=13/14 large=7/7
  對照平均絕對位移 Astra / before / after [0.0304 0.0261 0.033 ]
com_side2 side 峰值 / 對照 14 6
  before MAE=0.2246 zero=0.1525 medians=0.340/0.126 ratio=2.70 corr=0.648 sign=11/14 large=9/11
  after MAE=0.2246 zero=0.1525 medians=0.340/0.126 ratio=2.70 corr=0.648 sign=11/14 large=9/11
  對照平均絕對位移 Astra / before / after [0.0613 0.0236 0.0236]
com_side2 2D 峰值 / 對照 14 6
  峰值 平均向量誤差 全零 / before / after [0.1895 0.3436 0.2477]
  對照 平均向量誤差 全零 / before / after [0.0826 0.1339 0.0667]
主軸投影最大捨入差 0.0007338960000000117 踏板中位數 [0.082861 0.433583]
側軸逐幀最大絕對誤差 / 任兩幀位移最大誤差 6.799999999751449e-07 1.3599999999502899e-06
兩鏡頭腳中點投到側軸的中位數 [0.1097 0.013 ]
v2_p5e 共同遊玩內靜止幀 1733 inside% 99.7 偏出 / 往後 5 5 相對腳中點中位數 [-0.1465  0.143 ] 僅試算移除偏移後% 100.0
v2_ax1 共同遊玩內靜止幀 3619 inside% 65.7 偏出 / 往後 1241 1241 相對腳中點中位數 [0.018  0.3235] 僅試算移除偏移後% 91.1
  同時靜止幀 1690 inside% p5e / 本版 99.7 71.8 偏出時側鏡頭自身重心相對腳中點的側軸中位數 0.4053
v2_ax2 共同遊玩內靜止幀 3096 inside% 63.7 偏出 / 往後 1123 1123 相對腳中點中位數 [0.0216 0.3282] 僅試算移除偏移後% 93.2
  同時靜止幀 1489 inside% p5e / 本版 99.7 69.2 偏出時側鏡頭自身重心相對腳中點的側軸中位數 0.4037
exit 0
~~~
