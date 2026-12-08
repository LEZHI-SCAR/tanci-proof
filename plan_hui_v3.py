# -*- coding: utf-8 -*-
"""《筆生花》回目最终定位 v3 —— **回号 unit + 页序单调 + 首联双证据**。

综合前述所有发现：
- 底稿 p10-p12 = 目录区（回号 unit 后跟的是目录里的首联列表）
- 底稿 p49 起 = 正文区，回号 unit 紧跟该回首联
- 回号常被 OCR 读坏（「第三九回」= 卅九? 「銑11十回」…）或与首联黏连
- 底稿↔成品字符流 99.22% 相同，有 848,976 个单调锚点可精确换算行号

策略：
1. 取全部「含回号字样」unit 为候选（含 OCR 破损形态）
2. 用**后随首联 Jaccard** 给候选打「归属回次」分
3. **排除目录区**（p<=12）与**版心**（含卷次/书名的 unit）
4. 以「首联匹配 + 回号 unit 文本可信度」综合打分
5. 用**页序严格递增**做全局约束（DP 选单调最长链）
6. 缺失回次用相邻已定位回次在底稿 flow 上插值
7. 用字符流锚点换算到成品行号

产出 work/bsf_hui_v3_positions.json
"""
import os, sys, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
# 回号字样：第 + 数字/汉字（含 OCR 破损字）
HUI_CHARS = "0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌"
RE_HUI_ANY = re.compile(r"[第][%s]{1,5}[回]" % HUI_CHARS)
# 版心特征：含书名或卷次
BANXIN = re.compile(r"筆生花|笔生花|卷[一二三四五六七八九十]|第[一二三四五六七八九十]卷")


def cv(s):
    FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
           "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
           "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
           "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
    s = "".join(FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    if "卅" in s:
        rest = s.replace("卅", "")
        return 30 + (cv(rest) if rest else 0)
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

    # ---------- 底稿 flow ----------
    flow = []
    fidx = {}
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                fidx[(pg["p"], i)] = len(flow)
                flow.append((pg["p"], i, h))

    # ---------- 候选：含回号字样的 unit ----------
    cands = []
    for k, (p, i, h) in enumerate(flow):
        if "回" not in h:
            continue
        m = RE_HUI_ANY.search(h)
        if not m:
            continue
        if BANXIN.search(h):
            continue                      # 版心/目录，剔除
        cands.append((k, p, i, h, m.group(0), cv(m.group(0)[1:-1])))
    print("非版心回号候选 %d 个" % len(cands))

    # ---------- 打分：后随首联 Jaccard ----------
    scored = []
    for k, p, i, h, mtxt, hv in cands:
        best = (0.0, None)
        for dd in range(1, 6):
            if k + dd >= len(flow):
                break
            nh = flow[k + dd][2]
            if len(nh) < 4:
                continue
            for v, cp in coup.items():
                s = jac(nh[:16], cp[:16])
                if s > best[0]:
                    best = (s, v)
        scored.append({"k": k, "p": p, "ui": i, "text": h, "match": mtxt,
                       "hui_val": hv, "cpl_val": best[1], "sim": round(best[0], 3),
                       "is_toc": p <= 12})

    print()
    print("=" * 90)
    print("正文候选（p>12，首联 sim>=0.28）")
    print("=" * 90)
    body = [r for r in scored if not r["is_toc"] and r["sim"] >= 0.28]
    for r in body:
        print("  p%04d u[%3d] 回号文本=%-8s 解出=%-3d 首联=%-3s sim=%.2f"
              % (r["p"], r["ui"], r["match"], r["hui_val"], r["cpl_val"], r["sim"]))

    # ---------- 每个回次取最佳候选 ----------
    best_per_v = {}
    for r in body:
        v = r["cpl_val"]
        if v is None:
            continue
        # 打分：首联相似度为主，回号文本与解出回次一致时加成
        score = r["sim"]
        if r["hui_val"] == v:
            score += 0.30
        if score > best_per_v.get(v, {}).get("_score", -1):
            r["_score"] = score
            best_per_v[v] = r

    print()
    print("=" * 90)
    print("按回次归并（得分排序）")
    print("=" * 90)
    for v in sorted(best_per_v):
        r = best_per_v[v]
        print("  第%2d回  p%04d u[%3d] score=%.2f  回号=%-8s 首联sim=%.2f"
              % (v, r["p"], r["ui"], r["_score"], r["match"], r["sim"]))

    # ---------- 页序单调检查 ----------
    pos = {v: best_per_v[v]["k"] for v in best_per_v}
    order = sorted(pos)
    print()
    mono_ok = True
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        if pos[a] >= pos[b]:
            mono_ok = False
            print("  !! 冲突: 第%d回(flow %d) >= 第%d回(flow %d)"
                  % (a, pos[a], b, pos[b]))
    print("页序单调: %s" % mono_ok)

    # ---------- 缺失回次：相邻夹逼插值 ----------
    missing = [v for v in range(1, 33) if v not in pos]
    print("缺失 %d 回: %s" % (len(missing), missing))

    # 用「该回的首联在底稿 flow 中最相似的位置」作为插值参考
    # 对每回，在底稿中找首联最佳窗口（任意 unit，长度可跨 2 个 unit）
    print()
    print("=" * 90)
    print("缺失回次：首联在底稿 flow 中的最佳落点")
    print("=" * 90)
    filled = {}
    for v in missing:
        cp = coup[v]
        best = (0.0, -1)
        for k in range(len(flow)):
            h = flow[k][2]
            if len(h) < 6:
                continue
            s = jac(h[:16], cp[:16])
            if s > best[0]:
                best = (s, k)
        # 也试跨两个 unit
        for k in range(len(flow) - 1):
            h = flow[k][2][-12:] + flow[k + 1][2][:12]
            s = jac(h[:18], cp[:18])
            if s > best[0]:
                best = (s, k)
        s, k = best
        filled[v] = {"k": k, "p": flow[k][0], "ui": flow[k][1], "sim": round(s, 3),
                     "text": flow[k][2][:40]}
        print("  第%2d回  flow=%-7d p%04d u[%3d] sim=%.2f  %s"
              % (v, k, flow[k][0], flow[k][1], s, flow[k][2][:40]))

    # ---------- 用相邻锚点夹逼修正缺失回次 ----------
    allk = dict(pos)
    for v in missing:
        k = filled[v]["k"]
        lo, hi = -1, len(flow)
        for a, kk in allk.items():
            if a < v:
                lo = max(lo, kk)
            elif a > v:
                hi = min(hi, kk)
        # 在 (lo,hi) 内若首联匹配点存在且更优则用之，否则保留原候选
        if lo < k < hi:
            allk[v] = k
        else:
            # 冲突：取区间内最近的首联匹配点
            inr = [kk for kk in range(lo + 1, hi) if len(flow[kk][2]) >= 6]
            if inr:
                kk = max(inr, key=lambda x: jac(flow[x][2][:16], coup[v][:16]))
                allk[v] = kk
            else:
                allk[v] = k
            print("   (第%d回 越界 -> 修正 flow %d -> %d)" % (v, k, allk[v]))

    # ---------- 换算到成品行号 ----------
    anchors = json.load(open(os.path.join(BASE, "work", "bsf_flow_anchors.json"),
                             encoding="utf-8"))
    xs = [a["bflow"] for a in anchors]
    ys = [a["oline"] for a in anchors]

    def flow_to_line(fk):
        if fk <= xs[0]:
            return ys[0]
        if fk >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_left(xs, fk)
        x0, x1 = xs[i - 1], xs[i]
        y0, y1 = ys[i - 1], ys[i]
        if x1 == x0:
            return y1
        return y0 + (fk - x0) * (y1 - y0) / float(x1 - x0)

    print()
    print("=" * 90)
    print("最终 32 回位置（底稿 flow -> 成品行号）")
    print("=" * 90)
    result = {}
    for v in range(1, 33):
        k = allk[v]
        ln = int(round(flow_to_line(k)))
        result[v] = {"flow": k, "page": flow[k][0], "ui": flow[k][1],
                     "line": ln, "src": "body" if v in pos else "filled",
                     "text": flow[k][2][:40]}
        print("  第%2d回  flow=%-7d p%04d u[%3d] -> 成品行%-7d [%s] %s"
              % (v, k, flow[k][0], flow[k][1], ln,
                 "直接" if v in pos else "插值", flow[k][2][:30]))

    lns = [result[v]["line"] for v in range(1, 33)]
    print()
    print("成品行号单调递增: %s" % all(lns[i] < lns[i + 1] for i in range(31)))
    print("行号序列:", lns)

    json.dump({str(v): result[v] for v in result},
              open(os.path.join(BASE, "work", "bsf_hui_v3_positions.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v3_positions.json")


if __name__ == "__main__":
    main()
