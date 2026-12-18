"""不能退步的下游檢查：用某個骨架檔重跑學習式落地判定（留一支法），看 F1 與板位正確率。

和正式模型同一個變體（raw 特徵、onset 目標、寬時間窗）。只用 5 支計分影片（新骨架檔沒有跑不計分的影片）。
結果寫進 experiments/results/foot_downstream.json。

用法（實驗 venv 的套件）：python -X utf8 experiments/foot/downstream.py halpe crophip ...
"""
from __future__ import annotations

import sys

import footlib  # noqa: F401  (設定 sys.path)
import learn_contact as lc
from common import LIT, RESULTS, load_json, save_json

sys.stdout.reconfigure(errors='replace')


def run(pose):
    lc.UNSCORED = []
    lc.VARIANT.update(smooth=False, target='onset', offs='wide')
    import contact_features
    contact_features.EXTRA = False
    contact_features.FLOW = False
    captured = {}
    orig_save = lc.save_json

    def grab(obj, path):
        if path.name == 'contact_variants.json':
            captured.update(obj.get(f'{pose}_raw_onset_wide', {}))
        orig_save(obj, path)
    lc.save_json = grab
    lc.run(pose)
    lc.save_json = orig_save
    out = load_json(RESULTS / 'foot_downstream.json', {}) or {}
    out[pose] = {k: captured[k] for k in ['pooled'] + LIT if k in captured}
    save_json(out, RESULTS / 'foot_downstream.json')
    p = out[pose]['pooled']
    print(f"== {pose}: F1 {p['f1']} P {p['precision']} R {p['recall']} panel_acc {p['panel_acc']}")


if __name__ == '__main__':
    for m in sys.argv[1:]:
        run(m)
