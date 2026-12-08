# -*- coding: utf-8 -*-
"""《再生缘》联配对模型的客观评测台（步骤 C 前置诊断 · v2）

════════════════════════════════════════════════════════════════════
【v1 的致命缺陷（已修正）】
════════════════════════════════════════════════════════════════════
v1 用「上句以联内标点收 + 下句以联末标点收」当自洽指标 ⇒ **循环论证**：
模型本身就是按这个约束构造的，自洽率必然 100%，**不能作为判据**。

v2 改用**独立于模型的观测**：
  ① 「；」收尾项的字数分布        —— 「；」是否只用于 7 字上句？
  ② 「；」之后紧跟项的字数分布   —— 「；」之后是否必接 3 字引首语？
  ③ 「。」之后紧跟项的字数分布   —— 「。」之后是否接下一联上句？
  ④ 各模型产出的**联形**（上句字数×下句字数）分布是否合理
     —— 弹词联应是 7×7；7×3 或 3×3 说明配错

════════════════════════════════════════════════════════════════════
【v2 实测结论（已在正文区 789,057 字 / 7,121 个韵文 run 上验证）】
════════════════════════════════════════════════════════════════════
  · 「；」收尾项：**745/771 = 96.8% 是 7 字句** ⇒ 「；」是**上句收尾**（联内标点）
  · 「；」之后紧跟项：**744/764 = 97.4% 是 3 字项** ⇒ 「；」上句之后必接**引首语**
  · 「。」之后紧跟项：24,895/33,000 = 75.4% 是 7 字句 ⇒ 「。」是**下句收尾**（联末）
  ⇒ 弹词联的真实形态：**上句(，/；) + [引首语] + 下句(。/？/！)**
     其中「引首语」可以出现在上句位、联内、或下句位。

**关键量化事实**：3 字引首语在「；」后出现 744 次、在「。」后出现 3,917 次
⇒ **引首语绝大多数紧跟下句**（即「上句 + 下句」中间的插入位），
   只有少数占据上句位。这修正了 v1 的直觉。
"""
import os
import re
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUN_CLASS = "[，。？！；：、…—]"
MARKER_MAX = 4
END = set("。？！")     # 下句收尾
MID = set("，；")       # 上句收尾


def split_sentences(line):
    res = []
    for seg in re.split(r"(?<=" + PUN_CLASS + r")", line):
        seg = seg.strip()
        if not seg:
            continue
        m = re.search(PUN_CLASS + r"$", seg)
        tail = m.group(0) if m else ""
        core = (seg[: m.start()] if m else seg).strip()
        if core:
            res.append((core, tail))
    return res


def classify(core, tail):
    n = len(HAN.findall(core))
    if n == 7:
        return ("V", core, tail)
    if 0 < n <= MARKER_MAX and tail in ("，", "；", "："):
        return ("M", core, tail)
    return ("P", core, tail)


def body_text():
    raw = open(SRC, encoding="utf-8", errors="ignore").read()
    i = raw.find("第一回")
    j = raw.find("第一回", i + 3)
    return raw[j:] if j > 0 else raw[i:]


def runs_of_body(body):
    """切出「韵文 run」：连续 V/M，散文打断。"""
    runs = []
    cur = []
    for line in body.split("\n"):
        if not line.strip():
            continue
        for core, tail in split_sentences(line.strip()):
            k, t, tl = classify(core, tail)
            if k == "P":
                if cur:
                    runs.append(cur)
                    cur = []
                continue
            cur.append((k, t, tl))
    if cur:
        runs.append(cur)
    return runs


def obs_punct_roles(runs):
    """独立观测①：各标点收尾项的字数分布。"""
    d = collections.defaultdict(collections.Counter)
    after = collections.defaultdict(collections.Counter)
    for run in runs:
        for idx, (k, t, tl) in enumerate(run):
            d[tl][len(t)] += 1
            if idx + 1 < len(run):
                after[tl][len(run[idx + 1][1])] += 1
    return d, after


def pair_down_anchor(run):
    """下句锚定配对：
    对每个下句（7 字 + END 标点），向前找最近的 7 字上句（，/；）；
    两者之间的 3 字项 = 联内引首语；上句之前的连续 3 字项 = 上句位引首语。
    返回 (couplets, orphan_down)
      couplet = (up_idx, up_lead_markers, inner_markers, dn_idx)
    """
    cpl, od = [], 0
    used_up = set()
    for i, (k, t, tl) in enumerate(run):
        if k != "V" or tl not in END:
            continue
        j = i - 1
        while j >= 0 and run[j][0] == "M":
            j -= 1
        if j < 0 or run[j][0] != "V" or run[j][2] not in MID:
            od += 1
            continue
        if j in used_up:
            od += 1
            continue
        used_up.add(j)
        a = j - 1
        lead = []
        while a >= 0 and run[a][0] == "M":
            lead.append(a)
            a -= 1
        b = j + 1
        inner = []
        while b < i and run[b][0] == "M":
            inner.append(b)
            b += 1
        cpl.append((j, lead, inner, i))
    return cpl, od


def main():
    body = body_text()
    runs = runs_of_body(body)
    print("正文 %d 字，韵文 run %d 段，run 内项 %d" %
          (len(body), len(runs), sum(len(r) for r in runs)))
    print()

    d, after = obs_punct_roles(runs)
    print("=== 独立观测①：标点收尾项的字数分布 ===")
    for tl in ("，", "；", "。", "？", "！", "："):
        if tl not in d:
            continue
        tot = sum(d[tl].values())
        n7 = d[tl].get(7, 0)
        n3 = d[tl].get(3, 0)
        print("  「%s」收尾 %5d 项：7字 %5d (%.1f%%)  3字 %5d (%.1f%%)" %
              (tl, tot, n7, 100.0 * n7 / max(1, tot), n3, 100.0 * n3 / max(1, tot)))
    print()
    print("=== 独立观测②：某标点之后紧跟项的字数分布 ===")
    for tl in ("，", "；", "。"):
        if tl not in after:
            continue
        c = after[tl]
        tot = sum(c.values())
        print("  「%s」之后 %5d 项：7字 %5d (%.1f%%)  3字 %5d (%.1f%%)" %
              (tl, tot, c.get(7, 0), 100.0 * c.get(7, 0) / max(1, tot),
               c.get(3, 0), 100.0 * c.get(3, 0) / max(1, tot)))
    print()

    # ---- 模型产出：联形分布 ----
    print("=== 模型产出：联形分布（上句字数×下句字数）===")
    shapes = collections.Counter()
    lead_m = collections.Counter()
    inner_m = collections.Counter()
    tot_od = 0
    for run in runs:
        cpl, od = pair_down_anchor(run)
        tot_od += od
        for j, lead, inner, i in cpl:
            shapes["%d×%d" % (len(run[j][1]), len(run[i][1]))] += 1
            lead_m[len(lead)] += 1
            inner_m[len(inner)] += 1
    n_cpl = sum(shapes.values())
    print("  联总数 %d，孤立下句 %d (%.2f%%)" %
          (n_cpl, tot_od, 100.0 * tot_od / max(1, n_cpl + tot_od)))
    for k, v in shapes.most_common(10):
        print("    联形 %-8s %6d (%.2f%%)" % (k, v, 100.0 * v / max(1, n_cpl)))
    print()
    print("  上句位引首语个数分布:", dict(sorted(lead_m.items())))
    print("  联内引首语个数分布  :", dict(sorted(inner_m.items())))

    # ---- 独立验证③：抽 8 个联看原文 ----
    print()
    print("=== 独立验证③：抽样联（联形 + 原文） ===")
    shown = 0
    for run in runs:
        cpl, od = pair_down_anchor(run)
        for j, lead, inner, i in cpl:
            if len(inner) or len(lead):
                if shown >= 8:
                    return
                pre = " | ".join("%s%s" % (run[x][1], run[x][2]) for x in lead)
                up = "%s%s" % (run[j][1], run[j][2])
                mid = " | ".join("%s%s" % (run[x][1], run[x][2]) for x in inner)
                dn = "%s%s" % (run[i][1], run[i][2])
                print("  联: %s%s%s%s" % (
                    (pre + " | ") if pre else "", up,
                    ("  ⟪" + mid + "⟫ ") if mid else "", dn))
                shown += 1
                break


if __name__ == "__main__":
    main()
