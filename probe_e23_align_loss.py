# -*- coding: utf-8 -*-
"""**探针：v<0 的 32,739 行到底怎么丢的？（E-4i 续③）**

════════════════════════════════════════════════════════════════════
已查明（`probe_e21/e22`）
════════════════════════════════════════════════════════════════════
· 「无 ri」的列只有 10,377 列（1.84%），且**全部是正常过滤**：
  附册页 4,257 + 汉字<3 短行 6,120 ⇒ **不是对齐表的锅**。
· 「有 ri 但 v<0」有 **32,739 列（5.81%）**，才是主因。
· 其中**只有 1,014 行在卷一的「序」区**（1998 底本没有《序》⇒ 物理不可对齐）；
  其余 **31,725 行散布在全书 5,824 页** ⇒ **这才是真正的算法损失**。

════════════════════════════════════════════════════════════════════
本脚本追问：这些行是「匹配不上」还是「被抢走了」？
════════════════════════════════════════════════════════════════════
① 各环节的**逐环损失**：
   行级 DP (line_map12) → 全局单调化 (line_map12m) → 局部重定位 (line_map12mr)
   ★ 单调化这一步已知丢了 **2,250 行**（522,320 → 520,070）——
     这是「为了保内容顺序」主动丢的，**可评估是否可挽回**。
② 1998 侧是否**还有富余韵句**没被占用？
   （v2row 是 684,792 长的一对一映射；若富余很多 ⇒ 不是候选不够，
     而是匹配策略保守 / 抢占了顺序。）
③ v<0 行的**内容特征**：是不是 OCR 残缺行（缺字多 ⇒ 匹配不上）？
   用步骤 F 的对齐表 `vconf` 看被丢弃行的置信度。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]

    stages = [("DP", "line_map12.npz"), ("单调化", "line_map12m.npz"),
              ("重定位", "line_map12mr.npz")]
    D = {}
    for label, fn in stages:
        z = np.load(os.path.join(ALIGN_DIR, fn), allow_pickle=True)
        D[label] = {"row2v": z["row2v"], "v2row": z["v2row"],
                    "vconf": z["vconf"], "rowmeta": z["rowmeta"]}

    print("  阶段逐环对齐行数：")
    prev = None
    for label, _fn in stages:
        r2v = D[label]["row2v"]
        n = int((r2v >= 0).sum())
        delta = "" if prev is None else "  （本环 %+d）" % (n - prev)
        print("    %-8s %7d / %d = %.2f%%%s"
              % (label, n, len(r2v), 100.0 * n / len(r2v), delta))
        prev = n

    # ① 单调化丢的 2,250 行：它们在 DP 阶段是什么？
    dp = D["DP"]["row2v"]
    mo = D["单调化"]["row2v"]
    lost = np.where((dp >= 0) & (mo < 0))[0]
    print()
    print("  ★ 单调化丢弃的行：%d" % len(lost))
    if len(lost):
        print("    它们的 DP 置信度：中位 %.4f 均值 %.4f"
              % (float(np.median(D["DP"]["vconf"][lost])),
                 float(D["DP"]["vconf"][lost].mean())))
        print("    全书 DP 置信度：中位 %.4f"
              % float(np.median(D["DP"]["vconf"][dp >= 0])))
        # 这些行的 v 号分布：是否聚集在边界（册首/册尾）
        rm = D["DP"]["rowmeta"]
        rows_lost = [int(rm[i][0]) for i in lost]
        cnt = collections.Counter(rows_lost)
        print("    涉及的页数：%d；单页最多丢 %d 行"
              % (len(cnt), max(cnt.values()) if cnt else 0))
        top = cnt.most_common(5)
        print("    丢得最多的页：%s" % top)

    # ② 1998 侧富余韵句
    print()
    for label, _fn in stages:
        v2row = D[label]["v2row"]
        used = int((v2row >= 0).sum())
        print("  %-8s 1998 侧已占用韵句 %d / %d ⇒ 富余 %d"
              % (label, used, len(v2row), len(v2row) - used))

    # ③ v<0 行的内容特征（用最终表）
    print()
    fin = D["重定位"]
    r2v = fin["row2v"]
    rm = fin["rowmeta"]
    vconf = fin["vconf"]
    vneg = np.where(r2v < 0)[0]
    print("  最终 v<0 行：%d" % len(vneg))
    if len(vneg):
        print("    它们的 vconf：中位 %.4f" % float(np.median(vconf[vneg])))
        ok = r2v >= 0
        print("    对照（已对齐行）vconf：中位 %.4f"
              % float(np.median(vconf[ok])))
        # 内容长度
        lens = collections.Counter()
        for ri in vneg[:20000]:
            pi, li = int(rm[ri][0]), int(rm[ri][1])
            t = pages[pi]["u"][li]
            lens[min(len(HAN.findall(t)), 20)] += 1
        print("    文本长度分布：%s" % dict(sorted(lens.items())))
        # 是否在卷一（前 60 页）
        first_pages = set(int(rm[i][0]) for i in vneg[:20000]
                          if int(rm[i][0]) < 60)
        print("    落在卷一前 60 页的：%d 行（序区）" % len(first_pages))

    res = {"stages": {}}
    for label, _fn in stages:
        r2v = D[label]["row2v"]
        v2row = D[label]["v2row"]
        res["stages"][label] = {
            "n_rows": len(r2v), "n_align": int((r2v >= 0).sum()),
            "align_pct": round(100.0 * int((r2v >= 0).sum()) / len(r2v), 3),
            "n_v_used": int((v2row >= 0).sum()),
            "n_v_free": int(len(v2row) - (v2row >= 0).sum())}
    res["mono_lost"] = int(len(lost))
    res["mono_lost_conf_med"] = (float(np.median(D["DP"]["vconf"][lost]))
                                  if len(lost) else None)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
