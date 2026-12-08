# -*- coding: utf-8 -*-
"""**探针：那 ~2,094 条「完美匹配且韵句无人占用」的 v<0 行，
到底是 DP 没匹配上、还是被单调化剔掉的？（E-4i 续⑥）

════════════════════════════════════════════════════════════════════
`probe_e25` 结论
════════════════════════════════════════════════════════════════════
v<0（非序）31,724 行里：
  · 完美匹配（sim≈1.0）约 **2,200 条**，其中 **95.2% 的目标韵句无人占用**
    ⇒ 约 **2,094 条**属于「**有完美归属、却没被认领**」；
  · 另 5 条（0.3%）是韵句被别行抢占。

⇒ 这 2,094 条是**唯一一块可工程回收的地**。

════════════════════════════════════════════════════════════════════
本脚本定位它们被丢在哪一环
════════════════════════════════════════════════════════════════════
候选环节（按 pipeline 顺序）：
  ① 行级 DP（line_map12.npz）
  ② 全局单调化（line_map12m.npz）
  ③ 局部重定位（line_map12mr.npz）

对每条「完美匹配且韵句无人占用」的 v<0 行，回看它在
**DP 阶段**（单调化之前）的 row2v：
  · DP 阶段就已 v<0 ⇒ **DP 的全局单路径没走这条** ⇒ 要动 DP；
  · DP 阶段 v>=0、单调化后变 -1 ⇒ **单调化把它剔了**（顺序冲突）
    ⇒ 要动单调化（可豁免/放宽）。

⚠️ 注意：DP 的回溯是**全局单路径**，某处抢占了韵句 v，
   后面的行就再也走不到 v ⇒ 这正是「完美匹配却被跳过」的机制。
   若如此，**局部重定位**（在已对齐行附近重新搜索）才是对的解法 ——
   而步骤 F 已经有 `lhm_align_reloc.py`（LCS 判据），本脚本要查它
   **为什么没救回这批行**（候选生成范围？判据？）。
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


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def sim(a, b):
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1500)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_v98_marked import load_v98_verses_marked

    verses = load_v98_verses_marked(verbose=True)
    vtext = ["".join(HAN.findall(v[1])) for v in verses]

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    Z = {}
    for label, fn in [("dp", "line_map12.npz"), ("mono", "line_map12m.npz"),
                      ("final", "line_map12mr.npz")]:
        z = np.load(os.path.join(ALIGN_DIR, fn), allow_pickle=True)
        Z[label] = {"row2v": z["row2v"], "v2row": z["v2row"],
                    "vconf": z["vconf"], "rowmeta": z["rowmeta"]}

    fin = Z["final"]
    r2v = fin["row2v"]
    rm = fin["rowmeta"]
    v2row = fin["v2row"]
    seq_pis = set(range(0, 60))

    nonseq = [ri for ri in range(len(r2v))
              if int(r2v[ri]) < 0 and int(rm[ri][0]) not in seq_pis]
    step = max(1, len(nonseq) // a.sample)
    sample = nonseq[::step][:a.sample]

    cls = collections.Counter()
    dp_conf = []
    samples = []
    for ri in sample:
        pi, li = int(rm[ri][0]), int(rm[ri][1])
        txt = "".join(HAN.findall(pages[pi]["u"][li]))
        if not txt:
            continue
        lo, hi = 0, len(vtext) - 1
        for j in range(ri - 1, -1, -1):
            if int(r2v[j]) >= 0:
                lo = int(r2v[j]); break
        for j in range(ri + 1, len(r2v)):
            if int(r2v[j]) >= 0:
                hi = int(r2v[j]); break
        lo = max(0, lo - a.window); hi = min(len(vtext) - 1, hi + a.window)
        best = 0.0; best_v = -1
        for v in range(lo, hi + 1):
            s = sim(txt, vtext[v])
            if s > best:
                best = s; best_v = v
        if best < 0.999:
            continue
        if int(v2row[best_v]) >= 0:
            cls["韵句被抢占"] += 1
            continue
        # ★ 完美匹配且无人占用
        dpv = int(Z["dp"]["row2v"][ri])
        monov = int(Z["mono"]["row2v"][ri])
        if dpv >= 0:
            cls["★DP阶段就已对齐(单调化剔掉)"] += 1
            dp_conf.append(float(Z["dp"]["vconf"][ri]))
        elif monov >= 0:
            cls["★单调化阶段对齐、重定位剔掉"] += 1
        else:
            cls["★★DP阶段就没匹配上(路径未走到)"] += 1
        if len(samples) < 10:
            samples.append((pi, li, txt[:20], best_v, dpv, monov,
                            float(Z["dp"]["vconf"][ri])))

    print()
    print("  ★ 「完美匹配且韵句无人占用」的 v<0 行 —— 丢在哪一环：")
    tot = sum(cls.values())
    for k, v in sorted(cls.items(), key=lambda x: -x[1]):
        print("    %-34s %5d  %5.1f%%" % (k, v, 100.0 * v / max(1, tot)))
    if dp_conf:
        dp_conf.sort()
        print("    （被单调化剔掉的那些行，其 DP 置信度中位 %.4f，"
              "全书 DP 中位 0.7143）" % dp_conf[len(dp_conf) // 2])
    if samples:
        print()
        print("  样例（page, line, 文本, 目标v, DP阶段v, 单调化阶段v, DPconf）：")
        for s in samples:
            print("    %d,%d 「%s」 v=%d dp=%d mono=%d conf=%.3f" % s)

    # 全书估算
    n_perfect = sum(v for k, v in cls.items() if not k.startswith("韵句"))
    n_dp_path = cls.get("★★DP阶段就没匹配上(路径未走到)", 0)
    n_mono = cls.get("★DP阶段就已对齐(单调化剔掉)", 0)
    scale = len(nonseq) / max(1, len(sample))
    print()
    print("  ⇒ 全书估算：完美匹配且无人占用 ≈ %d 行"
          % round(n_perfect * scale))
    print("    其中 DP 路径未走到 ≈ %d 行（需动 DP / 局部重定位）"
          % round(n_dp_path * scale))
    print("    其中被单调化剔掉 ≈ %d 行（需动单调化）"
          % round(n_mono * scale))

    res = {"sample": len(sample), "n_nonseq": len(nonseq), "cls": dict(cls),
           "scale": scale,
           "est_dp_path": round(n_dp_path * scale),
           "est_mono": round(n_mono * scale),
           "samples": samples}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
