# -*- coding: utf-8 -*-
"""诊断：为什么 build 里 32 处补丁只写回 18 处？

复刻 build_book4.stage_punct 的后半段（只跑 32 个回起始页，快）：

    底稿 -> hui_patch_apply -> 标点推理(p8) -> verse_layer.split/assign
         -> longsplit.refine -> huifix.fix_hui_numbers -> hui_authority.process

逐页对比「补丁指定下标」与「该页实际回号行位置」。
"""
import os
import re
import sys
import json
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.abspath(__file__))

import hui_patch_apply
import hui_authority
import verse_layer
import longsplit
import huifix
import bert_infer

RE_HUI = hui_authority.RE_HUI
RE_HUI_ROW = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回$")


def main():
    bb = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                        encoding="utf-8"))
    pages = {p["p"]: p for p in bb["pages"]}
    patch = hui_patch_apply.load_patch()
    titles = hui_authority._load_patch_titles()

    mdl = os.path.join(BASE, "models", "punct_bert_p8.pt")
    bp = bert_infer.BertPredictor(path=mdl)
    print("模型 ok:", bp.ok)

    vl = verse_layer.VerseSegmenter()
    NONE_VETO = 0.20
    mini = []

    ok_pages = sorted(titles.keys())
    print("补丁页 %d 个\n" % len(ok_pages))

    n_hit = n_miss = 0
    for pno in ok_pages:
        pg = pages[pno]
        units = hui_patch_apply.apply_patch(pg["u"], pg["p"])
        kind = pg.get("kind", "body")
        if kind in ("title", "toc", "portrait"):
            labeled = [(t, "") for t in units]
        else:
            hard = set()
            for k, t in enumerate(units):
                ts = str(t).strip()
                if len(ts) <= 8 and RE_HUI_ROW.match(ts):
                    hard.add(k)
            for k in hui_authority.patch_title_indices(pg["p"], len(units)):
                hard.add(k)
            labeled = bp.predict_units([(t, "") for t in units],
                                       none_veto=NONE_VETO, use_prior=True,
                                       hard=hard)
        labeled = vl.split(labeled)
        labeled = vl.assign(labeled)
        labeled = [(huifix.fix_hui_numbers(t), p) for t, p in labeled]
        mini.append((pg["p"], labeled))

    # 走真实的权威化流程，看补丁最终写回多少处
    out = hui_authority.process(mini, drop_shumei=True)
    found = {}
    for pno, units in out:
        for t, pu in units:
            m = re.match(r"^第([0-9一二三四五六七八九十百零两]+)回$", t.strip())
            if m:
                v = hui_authority.cn_to_int(m.group(1))
                found.setdefault(v, []).append(pno)
    print("\n=== process 之后 ===")
    print("出现的回号:", sorted(found.keys()))
    print("回数: %d   重复: %s"
          % (len(found), [k for k, v in found.items() if len(v) > 1]))
    print("缺号:", [k for k in range(1, 33) if k not in found])



if __name__ == "__main__":
    main()
