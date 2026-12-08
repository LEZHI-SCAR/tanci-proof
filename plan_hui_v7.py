# -*- coding: utf-8 -*-
"""《筆生花》回目定位 v7 —— **最终版**：排除卷首 + 全局单调 DP。

v6 的成果与遗留：
- 覆盖 28/32 回，冲突 9 处**全部**来自卷首目次（p10/p11）候选抢位
- 缺 4 回：18 / 21 / 24 / 28（其回号被 OCR 读坏成「第十大回」「第二十尺回」等）

本版：
1. 排除 p <= 12（卷首目次）
2. 对剩余候选用 **DP 在 32 回上求最优单调匹配**
   （代价 = 首联相似度不足的惩罚；奖励 = 回号自洽 + 非版心）
3. 仍未匹配的回次：在前后已定回次夹逼的 flow 区间内，
   用**首联相似度**搜最佳落点
4. 换算成品行号（字符流锚点），校验单调

产出 work/bsf_hui_v7_positions.json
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
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌]{1,5})回")
BANXIN = re.compile(r"生花|花卷|花捲|托花|年花|卷[一二三四五六七八九十]|捲[一二三四五六七八九十]|第[一二三四五六七八九十]卷")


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

    # ---------- 候选（排除卷首 p<=12）----------
    cands = []
    for k, (p, i, h) in enumerate(flow):
        if p <= 12:
            continue
        m = RE_HUI.search(h)
        if not m:
            continue
        n = page_n[p]
        tail = (i >= n - 3)
        has_banxin = bool(BANXIN.search(h))
        # 后随首联匹配
        best = (0.0, None, 0)
        for dd in range(1, 5):
            if k + dd >= len(flow):
                break
            nh = flow[k + dd][2]
            if len(nh) < 4:
                continue
            for v, cp in coup.items():
                s = jac(nh[:16], cp[:16])
                if s > best[0]:
                    best = (s, v, dd)
        cands.append({"k": k, "p": p, "ui": i, "text": h, "m": m.group(0),
                      "val": cv(m.group(1)), "sim": best[0], "cpl": best[1],
                      "off": best[2], "tail": tail, "banxin": has_banxin})
    print("正文候选 %d 个" % len(cands))

    # ---------- 每个候选的「归属回次」与「得分」----------
    for c in cands:
        score = c["sim"]
        if c["cpl"] is not None:
            score += 0.25                      # 有首联佐证
        if c["val"] == c["cpl"]:
            score += 0.35                      # 回号文本与首联一致
        if c["tail"]:
            score -= 0.45                      # 页尾 = 版心
        if c["banxin"]:
            score -= 0.35                      # 含书名卷次 = 版心
        c["score"] = score

    print()
    print("=" * 100)
    print("正文候选（score 排序，前 40）")
    print("=" * 100)
    for c in sorted(cands, key=lambda x: -x["score"])[:40]:
        print("  p%04d u[%3d] %-10s val=%-3d 首联=%-4s sim=%.2f score=%.2f%s"
              % (c["p"], c["ui"], c["m"], c["val"], c["cpl"], c["sim"], c["score"],
                 "  [版心]" if (c["tail"] or c["banxin"]) else ""))

    # ---------- DP：32 回 -> flow 的最优单调匹配 ----------
    # 只用「首联佐证」的候选参与 DP（cpl 不为 None 且 sim >= 0.25）
    usable = [c for c in cands if c["cpl"] is not None and c["sim"] >= 0.25]
    usable.sort(key=lambda x: x["k"])
    print()
    print("参与 DP 的候选 %d 个" % len(usable))

    # dp[v] = 处理到第 v 回时最优得分；同时记录路径
    NEG = -1e9
    dp = [NEG] * 34
    dp[0] = 0.0
    back = {}
    for c in usable:
        v = c["cpl"]
        if v is None or v < 1 or v > 32:
            continue
        # 该候选只能放在第 v 回的位置，且 flow 必须大于第 v-1 回的位置
        # 逐个 v 更新（回次递增）
        for vv in range(v, 33):
            pass
    # 正确做法：按 flow 顺序扫描，维护 dp[v] = 已匹配到第 v 回的最优得分
    dp = [NEG] * 34
    dp[0] = 0.0
    path = {0: []}
    for c in usable:
        v = c["cpl"]
        if v is None or v < 1 or v > 32:
            continue
        # 回次 v 只能从 dp[v-1] 转移（保证回次严格递增）
        # 但 flow 也必须递增 —— 同理由 dp[v-1] 的 flow 保证
        base = dp[v - 1]
        if base == NEG:
            continue
        ns = base + c["score"]
        if ns > dp[v]:
            dp[v] = ns
            path[v] = path[v - 1] + [c]
    print()
    print("DP 各回最优得分:")
    for v in range(1, 33):
        print("   第%2d回  score=%s  候选数=%d"
              % (v, ("%.2f" % dp[v]) if dp[v] > NEG else "  --", len(path.get(v, []))))

    # 找出 DP 能匹配的最长前缀/后缀 —— 用 dp 从后往前回溯最大 v
    bestv = max(v for v in range(33) if dp[v] > NEG)
    # 逐个回次独立取最优（dp[v] 的路径末端即第 v 回的候选）
    assign = {}
    for v in range(1, 33):
        if dp[v] > NEG and len(path[v]) == v:
            assign[v] = path[v][-1]
    print()
    print("路径长度==回次的回次: %s" % sorted(assign))

    # ---------- 单调性检查 ----------
    ks = [assign[v]["k"] if v in assign else -1 for v in range(1, 33)]
    mono = all(ks[i] < ks[i + 1] for i in range(31) if ks[i] >= 0 and ks[i + 1] >= 0)
    print("flow 单调: %s" % mono)

    # ---------- 剩余回次：夹逼 + 首联搜索 ----------
    print()
    print("=" * 100)
    print("剩余回次：夹逼区间内首联搜索")
    print("=" * 100)

    def search_cpl(cp, lo_f, hi_f):
        best = (0.0, -1)
        for k in range(max(0, lo_f), min(len(flow), hi_f)):
            h = flow[k][2]
            if len(h) < 6:
                continue
            s = jac(h[:16], cp[:16])
            if s > best[0]:
                best = (s, k)
        for k in range(max(0, lo_f), min(len(flow) - 1, hi_f)):
            h = flow[k][2][-10:] + flow[k + 1][2][:12]
            s = jac(h[:20], cp[:20])
            if s > best[0]:
                best = (s, k)
        for k in range(max(0, lo_f), min(len(flow) - 2, hi_f)):
            h = flow[k][2][-8:] + flow[k + 1][2][:10] + flow[k + 2][2][:6]
            s = jac(h[:22], cp[:22])
            if s > best[0]:
                best = (s, k)
        return best

    missing = [v for v in range(1, 33) if v not in assign]
    print("待补 %d 回: %s" % (len(missing), missing))
    for v in missing:
        lo, hi = 0, len(flow)
        for a, k in ((a2, assign[a2]["k"]) for a2 in assign):
            if a < v:
                lo = max(lo, k)
            elif a > v:
                hi = min(hi, k)
        s, k = search_cpl(coup[v], lo + 1, hi)
        assign[v] = {"k": k, "p": flow[k][0], "ui": flow[k][1], "m": "[插值]",
                     "val": v, "sim": round(s, 3), "cpl": v, "score": 0,
                     "tail": False, "banxin": False, "text": flow[k][2][:40]}
        print("  第%2d回 区间[flow %d,%d) 宽%-6d -> flow=%-7d p%04d u[%3d] sim=%.2f"
              % (v, lo, hi, hi - lo, k, flow[k][0], flow[k][1], s))
        print("        %s" % flow[k][2][:56])

    # ---------- 换算成品行号 ----------
    anchors = json.load(open(os.path.join(BASE, "work", "bsf_flow_anchors.json"),
                             encoding="utf-8"))
    xs = [a["bflow"] for a in anchors]
    ys = [a["oline"] for a in anchors]

    def f2l(fk):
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
    print("=" * 100)
    print("最终 32 回")
    print("=" * 100)
    result = {}
    for v in range(1, 33):
        c = assign[v]
        ln = int(round(f2l(c["k"])))
        result[v] = {"flow": c["k"], "page": c["p"], "ui": c["ui"], "line": ln,
                     "hui_text": c["m"], "sim": round(c["sim"], 3),
                     "src": "回号+首联" if c["m"] != "[插值]" else "首联插值",
                     "text": flow[c["k"]][2][:44]}
        print("  第%2d回 %-10s flow=%-7d p%04d u[%3d] -> 成品行%-7d  %s"
              % (v, result[v]["src"], c["k"], c["p"], c["ui"], ln, c["m"]))

    lns = [result[v]["line"] for v in range(1, 33)]
    print()
    print("成品行号单调递增: %s" % all(lns[i] < lns[i + 1] for i in range(31)))
    print("行号序列:", lns)

    json.dump({str(v): result[v] for v in result},
              open(os.path.join(BASE, "work", "bsf_hui_v7_positions.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v7_positions.json")


if __name__ == "__main__":
    main()
