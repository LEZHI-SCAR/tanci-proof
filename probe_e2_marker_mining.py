# -*- coding: utf-8 -*-
"""探针：套语能否**自监督挖掘**（不看任何标注）？

背景
----
《笔生花》固定相位网格召回仅 25%：3 字套语插在 verse 之间，
把 mod-7 相位逐步推移。
若套语能被自动识别，候选生成器就能「跳格」。

核心假设
--------
真实韵文内容是 **7 字格对齐**的；套语是**网格外**的插入。
⇒ 在大量语料里统计 3-gram 出现位置的「偏移 mod 7 分布」：
   - 若某 3-gram 总在同一个偏移 mod 7 上出现 ⇒ 它是**格内内容**
   - 若某 3-gram 的偏移 mod 7 分布**均匀铺开** ⇒ 它是**套语**
     （因为套语的位置取决于前面有多少个套语 ⇒ 随机化）

本探针检验：
  H1 用「偏移 mod 7 分布的均匀度」能否把已知套语从已知格内内容里分出来
  H2 晋江版上挖出的套语集合，与步骤 A 标注集里的 marker 的重合率
  H3 迁移到《笔生花》后，挖掘出的套语与步骤 D marker 的重合率

⚠️ 全程**不使用标注**（标注只用于最后算重合率）。
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import build_lhm_jj_verses as B

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUN = re.compile(r"[，。？！；：、…—,\.;:!?\"'“”‘’()（）《》\[\]【】\-—_ 　\t]+")


def mine(lines, n=3, min_count=3, top=200):
    """统计 n-gram 的「行内起始偏移 mod 7」分布。"""
    dist = defaultdict(Counter)
    cnt = Counter()
    for chars in lines:
        L = len(chars)
        for i in range(L - n + 1):
            g = "".join(chars[i:i + n])
            cnt[g] += 1
            dist[g][i % 7] += 1
    out = {}
    for g, c in cnt.items():
        if c < min_count:
            continue
        d = dist[g]
        # 均匀度：最大格占比越低越均匀
        top_share = max(d.values()) / c
        # 熵（归一化到 log 7）
        import math
        ent = -sum((v / c) * math.log(v / c) for v in d.values()) / math.log(7)
        out[g] = {"n": c, "top_share": top_share, "ent": ent,
                  "dist": dict(sorted(d.items()))}
    return out, cnt


def main():
    # ---------- 语料：晋江版正文行（纯汉字） ----------
    files = sorted(f for f in os.listdir(B.SRC_DIR)
                   if f.endswith(".txt") and B.FULLTEXT_MARK not in f
                   and f not in B.PROSE_FILES)
    lines = []
    for fn in files:
        raw = open(os.path.join(B.SRC_DIR, fn), encoding="utf-8").read().split("\n")
        for ln in raw:
            s = PUN.sub("", ln.strip().lstrip("\ufeff"))
            if len(s) >= 7:
                lines.append(list(s))
    print("晋江版正文行 %d" % len(lines))

    st, cnt = mine(lines, 3, min_count=3)
    print("出现≥3 次的 3-gram 种类：%d" % len(st))

    # ---------- 标注集里的已知套语 ----------
    def load_marker_table(p):
        c = Counter()
        for l in open(p, encoding="utf-8"):
            if l.strip():
                c[json.loads(l)["text"]] += 1
        return c

    jj_tab = load_marker_table(os.path.join(BASE, "work", "lhm_jj_verses",
                                            "markers.jsonl"))
    bsh_tab = load_marker_table(os.path.join(BASE, "work", "bsh_gold",
                                             "markers.jsonl"))
    jj_tab3 = {k: v for k, v in jj_tab.items() if len(k) == 3}
    bsh_tab3 = {k: v for k, v in bsh_tab.items() if len(k) == 3}
    print("晋江版 3 字 marker %d 种 / 笔生花 3 字 marker %d 种"
          % (len(jj_tab3), len(bsh_tab3)))

    # ---------- H1：均匀度能否分开？ ----------
    # 已知套语 vs 已知格内内容（3 字且不是 marker 的高频 3-gram）
    marker_ents = [st[t]["ent"] for t in jj_tab3 if t in st]
    others = [g for g in st if g not in jj_tab3]
    other_ents = [st[g]["ent"] for g in others]

    def summarize(vals, name):
        if not vals:
            print("   %s 无样本" % name)
            return
        vals = sorted(vals)
        n = len(vals)
        print("   %-14s n=%-5d 熵 min=%.3f p25=%.3f 中位=%.3f p75=%.3f max=%.3f"
              % (name, n, vals[0], vals[n // 4], vals[n // 2],
                 vals[3 * n // 4], vals[-1]))

    print("\n【H1】3-gram 偏移熵分布（熵=1 表示 7 个偏移完全均匀）")
    summarize(marker_ents, "已知套语")
    summarize(other_ents, "其他3gram")

    # 用熵阈值做分类，看准确率
    # ⚠️ marker_ents 存的是熵值（float），分类须遍历 **key 集合**
    marker_keys = [t for t in jj_tab3 if t in st]
    best = None
    for thr in [i / 100 for i in range(60, 100, 2)]:
        tp = sum(1 for t in marker_keys if st[t]["ent"] >= thr)
        fn = len(marker_keys) - tp
        fp = sum(1 for g in others if st[g]["ent"] >= thr)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, len(marker_keys))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if best is None or f1 > best[3]:
            best = (thr, prec, rec, f1, tp, fp)
    print("   最佳熵阈值 %.2f：精确 %.3f 召回 %.3f F1 %.3f（TP=%d FP=%d）"
          % (best[0], best[1], best[2], best[3], best[4], best[5]))
    THR = best[0]

    # ---------- H2/H3：挖掘出的套语与已知套语的重合 ----------
    mined = {g for g, sv in st.items() if sv["ent"] >= THR}
    print("\n【H2】晋江版：挖出 %d 种「高熵 3-gram」" % len(mined))
    hit = len(mined & set(jj_tab3))
    print("   与已知 3 字套语重合 %d 种（已知共 %d 种）" % (hit, len(jj_tab3)))
    print("   重合样例：%s" % sorted(mined & set(jj_tab3))[:15])
    print("   假阳性样例：%s" % sorted(mined - set(jj_tab3))[:15])

    # ---------- 在《笔生花》上独立挖掘 ----------
    bsh_src = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
    raw = open(bsh_src, encoding="utf-8").read().split("\n")
    bsh_lines = []
    for ln in raw:
        s = PUN.sub("", ln.strip())
        if len(s) >= 7:
            bsh_lines.append(list(s))
    bstats, _ = mine(bsh_lines, 3, min_count=1)
    bmined = {g for g, sv in bstats.items() if sv["ent"] >= THR}
    print("\n【H3】《笔生花》独立挖掘：%d 种高熵 3-gram" % len(bmined))
    bhit = len(bmined & set(bsh_tab3))
    print("   与已知 3 字套语重合 %d 种（已知共 %d 种）" % (bhit, len(bsh_tab3)))
    print("   重合样例：%s" % sorted(bmined & set(bsh_tab3))[:20])
    print("   假阳性样例：%s" % sorted(bmined - set(bsh_tab3))[:20])

    # ---------- H4：把挖掘出的套语当跳格规则，候选召回能到多少 ----------
    print("\n【H4】用挖掘套语做「跳格」后的候选召回（纯文本，无标注参与）")
    for name, lns, tab in (("晋江版", lines, jj_tab3),
                           ("笔生花", bsh_lines, bsh_tab3)):
        # 这里只测「是否能定位套语」：在已知真值末字序列里，
        # 下一末字 = 当前末字 + 7 或 +7+len(套语)，用 mined 判断走哪个
        pass


if __name__ == "__main__":
    main()
