# -*- coding: utf-8 -*-
"""E-55 辅助：把人工复核材料渲染成**易读条目**，供逐条读句判读。

用法：
    python probe_e55_render.py classA            # 渲染甲类（R0≠R3）
    python probe_e55_render.py classB --limit 40
"""
import argparse
import os

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "e55_eyeball")

FILES = {
    "classA": ("classA_R0_vs_R3.tsv", "甲类：R0（恒「，」）与 R3（模型限 2 类）判定不同"),
    "classB": ("classB_truth_conflict.tsv", "乙类：底本直取真值与内容最佳匹配真值冲突"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(FILES.keys()))
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()

    fn, title = FILES[args.which]
    path = os.path.join(OUTDIR, fn)
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    header = lines[0].split("\t")
    rows = [l.split("\t") for l in lines[1:] if l.strip()]
    print("═" * 78)
    print("%s   共 %d 条" % (title, len(rows)))
    print("═" * 78)
    for i, r in enumerate(rows[:args.limit]):
        d = dict(zip(header, r))
        print()
        print("【#%d】%s  页%s 行%s 列%s  段%s（%s）"
              % (i + 1, os.path.basename(d["file"])[:16], d["page"], d["line"],
                 d["col"], d["seg"], d["role"]))
        print("   段文字  ：%s" % d["seg_text"])
        print("   整列    ：%s" % d["col_text"])
        print("   真值(底本直取)：「%s」   内容最佳匹配：「%s」" % (d["truth_prod"], d["truth_best"]))
        print("   R0(恒「，」)→「%s」    R3(模型限2类)→「%s」" % (d["R0"], d["R3"]))
        print("   模型概率：，%.3f  。%.3f  ？%.3f  ！%.3f"
              % (float(d["p_comma"]), float(d["p_period"]),
                 float(d["p_q"]), float(d["p_excl"])))
    if len(rows) > args.limit:
        print()
        print("（仅显示前 %d 条，共 %d 条）" % (args.limit, len(rows)))


if __name__ == "__main__":
    main()
