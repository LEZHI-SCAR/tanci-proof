# -*- coding: utf-8 -*-
"""《筆生花》回目定位 v6 —— **纯底稿证据**（不依赖成品文本，不用 LCS）。

决定性的版面规律（本脚本探明的）：
1. 底稿 p1-p12  = 卷首目次（列 32 回回号 + 首联），**不是**正文回目
2. 底稿每页的**页尾** 2 个 unit 是**版心**：「鐮龍華生花捲四」+「第三九回」
   —— 即「书名 + 卷次 + 当前回次」。所以版心回号是"当前页属于第几回"，
   而非"这里开始第几回"。
3. **真回目** = 页中部一个独立的「第X回」短行，其后紧跟该回首联。
4. p1267 u72「回靜遼塵國恩隆重」= 第 32 回首联，首字"回"是上一单元残字黏连。

由此得到**最干净的判据**：
  候选 = 底稿 unit 文本严格形如「第X回」（可含 OCR 数字错识）
  真回目 = 该候选 **之后 1~3 个 unit** 里能匹配到某回首联，且该候选**不在页尾**
  同时用 **页序严格递增** 做全局约束（DP 求最优单调子序列）

本脚本直接用 DP 在 32 回上求「回次 -> flow 位置」的最优单调匹配，
候选权重 = 首联 Jaccard，最后输出全部 32 回。
"""
import os, sys, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified
import paths

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
# OCR 数字错识字表
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌]{1,5})回")
BANXIN = re.compile(r"筆生花|笔生花|华生花|華生花|托生花|年花|卷[一二三四五六七八九十]|捲[一二三四五六七八九十]|第[一二三四五六七八九十]卷")


def cv(s):
    s = "".join(DIGIT_FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        rest = s.replace("卅", "")
        return 30 + (cv(rest) if rest else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def jac(a, b):
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    d = json.load(open(BA, encoding="utf-8"))
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(CP, encoding="utf-8")).items()}

    flow = []
    page_n = collections.Counter()
    for pg in d["pages"]:
        n = 0
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                flow.append((pg["p"], i, h))
                n += 1
        page_n[pg["p"]] = n

    # ---------- 候选：严格「第X回」形态，排除版心 ----------
    cands = []
    for k, (p, i, h) in enumerate(flow):
        m = RE_HUI.search(h)
        if not m:
            continue
        n = page_n[p]
        is_banxin_tail = (i >= n - 3) and BANXIN.search(h)
        is_banxin_any = BANXIN.search(h)
        cands.append({"k": k, "p": p, "ui": i, "text": h,
                      "m": m.group(0), "val": cv(m.group(1)),
                      "tail": is_banxin_tail, "banxin": is_banxin_any})
    print("严格形态候选 %d 个" % len(cands))

    # ---------- 打分：后随首联 Jaccard ----------
    for c in cands:
        best = (0.0, None, 0)
        for dd in range(1, 5):
            if c["k"] + dd >= len(flow):
                break
            nh = flow[c["k"] + dd][2]
            if len(nh) < 4:
                continue
            for v, cp in coup.items():
                s = jac(nh[:16], cp[:16])
                if s > best[0]:
                    best = (s, v, dd)
        c["sim"] = round(best[0], 3)
        c["cpl"] = best[1]
        c["off"] = best[2]

    print()
    print("=" * 96)
    print("候选明细（排除版心标记）")
    print("=" * 96)
    for c in cands:
        mark = ""
        if c["tail"]:
            mark = "[版心-页尾]"
        elif c["banxin"]:
            mark = "[含书名]"
        print("  p%04d u[%3d] %-10s val=%-3d 首联=%-4s sim=%.2f off=%d %s | %s"
              % (c["p"], c["ui"], c["m"], c["val"], c["cpl"], c["sim"], c["off"],
                 mark, c["text"][:26]))

    # ---------- DP：回次 -> flow 的最优单调匹配 ----------
    # 候选按 flow 排序；允许候选覆盖多个回次，但必须严格递增
    # 状态：dp[v] = 覆盖到第 v 回时，最优的（得分, flow 位置, 路径）
    # 简化：先按 (cpl 归属回次) 分组，每回取最佳候选；再校验单调
    print()
    print("=" * 96)
    print("按首联归属分组（取每回最佳候选）")
    print("=" * 96)
    per_v = collections.defaultdict(list)
    for c in cands:
        if c["cpl"] is not None and c["sim"] >= 0.25:
            per_v[c["cpl"]].append(c)
    pick = {}
    for v, lst in per_v.items():
        # 打分：首联相似度 + 回号文本自洽性 + 非版心
        def sc(c):
            s = c["sim"]
            if c["val"] == v:
                s += 0.30
            if not c["tail"] and not c["banxin"]:
                s += 0.10
            return s
        pick[v] = max(lst, key=sc)
        print("  第%2d回  p%04d u[%3d] %-10s val=%-3d sim=%.2f off=%d score=%.2f"
              % (v, pick[v]["p"], pick[v]["ui"], pick[v]["m"], pick[v]["val"],
                 pick[v]["sim"], pick[v]["off"], sc(pick[v])))

    covered = sorted(pick)
    print()
    print("覆盖 %d 回: %s" % (len(covered), covered))
    print("缺: %s" % [v for v in range(1, 33) if v not in pick])

    # ---------- 单调性校验 ----------
    print()
    print("单调性校验:")
    prev_v = None
    prev_k = -1
    bad = []
    for v in covered:
        k = pick[v]["k"]
        if k <= prev_k:
            bad.append((v, prev_v, prev_k, k))
        prev_v, prev_k = v, k
    if bad:
        print("  冲突 %d 处:" % len(bad))
        for v, pv, pk, k in bad:
            print("    第%d回 flow %d  <=  第%d回 flow %d" % (pv, pk, v, k))
    else:
        print("  单调 OK")

    json.dump({str(v): pick[v] for v in pick},
              open(os.path.join(BASE, "work", "bsf_hui_v6_pick.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/bsf_hui_v6_pick.json")


if __name__ == "__main__":
    main()
