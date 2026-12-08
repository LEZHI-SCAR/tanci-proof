# -*- coding: utf-8 -*-
"""《筆生花》回目定位 v8 —— **回号拆行形态** 全扫 + 单调 DP。

新发现（p444 揭示）：
底稿的回目 unit 会被 OCR 切碎，形态多样：
  「第三十一回」                       完整
  「第十一1」+「回諧風感驚失仙躍」     回号被拆 + 与正文黏连
  「第十」+「二」                      回号拆成两 unit（页尾版心）
  「回靜遼塵國恩隆重」                前一 unit 残字「回」黏在首联前
  「燃鐵虹生花」+「第十二」            版心：书名 + 卷次

因此判据必须放宽到「unit 中含第X回的可识别片段」。

本脚本：
1. 扫描全部 unit，识别「第+数字(+残字)」与「数字+回」两类回目形态
2. 排除版心（含书名 / 位于页尾最后 3 个 unit）
3. 用**首联 Jaccard** 定归属回次
4. **全局单调 DP**（修正 v7 的路径约束：允许任意起点，状态=末回次）
5. 剩余回次用夹逼 + 首联搜索补齐
6. 字符流锚点换算成品行号

产出 work/bsf_hui_v8_positions.json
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
DIGIT_CH = "0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌"
# 「第X」开头（可能后接残字或换行）
RE_DAI = re.compile(r"第([%s]{1,5})" % DIGIT_CH)
# 「X回」
RE_HUI = re.compile(r"([%s]{1,5})回" % DIGIT_CH)
BANXIN = re.compile(r"生花|花卷|花捲|托花|年花|卷[一二三四五六七八九十]|捲[一二三四五六七八九十]|第[一二三四五六七八九十]卷")
# 卷次（版心）
JUAN = re.compile(r"^[第卷捲][一二三四五六七八九十%d]{1,3}$")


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

    # ---------- 候选 ----------
    cands = []
    for k, (p, i, h) in enumerate(flow):
        if p <= 12:
            continue
        m = RE_HUI.search(h)
        kind = None
        val = 0
        if m:
            # 「X回」：必须整 unit 基本就是回号（去掉后剩余很少）
            rest = h[:m.start()] + h[m.end():]
            if len(rest) <= 2 and not re.search(r"[%s]" % DIGIT_CH, rest):
                kind = "完整"
                val = cv(m.group(1))
        if kind is None:
            md = RE_DAI.search(h)
            if md and len(h) <= 12:
                kind = "拆行"
                val = cv(md.group(1))
        if kind is None:
            continue
        if not (1 <= val <= 32):
            continue
        n = page_n[p]
        tail = (i >= n - 3)
        banxin = bool(BANXIN.search(h))
        # 首联佐证
        best = (0.0, None, 0)
        for dd in range(0, 4):
            if k + dd >= len(flow):
                break
            nh = flow[k + dd][2]
            if len(nh) < 4:
                continue
            for v, cp in coup.items():
                s = jac(nh[:16], cp[:16])
                if s > best[0]:
                    best = (s, v, dd)
        cands.append({"k": k, "p": p, "ui": i, "text": h, "kind": kind,
                      "val": val, "sim": best[0], "cpl": best[1], "off": best[2],
                      "tail": tail, "banxin": banxin})

    print("候选 %d 个" % len(cands))

    # ---------- 打分 ----------
    for c in cands:
        s = c["sim"]
        if c["cpl"] is not None:
            s += 0.25
        if c["cpl"] is not None and c["val"] == c["cpl"]:
            s += 0.40
        if c["tail"]:
            s -= 0.50
        if c["banxin"]:
            s -= 0.40
        if c["kind"] == "拆行":
            s -= 0.10
        c["score"] = s

    print()
    print("=" * 104)
    print("候选明细（按 flow 排序，score>=0.3）")
    print("=" * 104)
    for c in cands:
        if c["score"] < 0.3:
            continue
        print("  p%04d u[%3d] %-8s %-10s val=%-3d 首联=%-4s sim=%.2f score=%.2f%s"
              % (c["p"], c["ui"], c["kind"], c["text"][:10], c["val"],
                 c["cpl"], c["sim"], c["score"],
                 "  [版心]" if (c["tail"] or c["banxin"]) else ""))

    # ---------- 全局单调 DP ----------
    # 状态 dp[v]：已匹配到第 v 回（v=0 表示尚未开始），记录最优得分与末 flow
    usable = [c for c in cands if c["cpl"] is not None and c["sim"] >= 0.25]
    # 排除**卷首/绣像区**（p<=40）：那里有大量「第X回」字样但不是正文回目
    usable = [c for c in usable if c["p"] > 40]
    usable.sort(key=lambda x: x["k"])
    NEG = -1e18
    # dp[v] = (score, last_flow, path)
    dp = [(0.0, -1, [])] + [(NEG, -1, []) for _ in range(32)]
    for c in usable:
        v = c["cpl"]
        if v is None or not (1 <= v <= 32):
            continue
        for j in range(v - 1, -1, -1):
            if dp[j][0] == NEG:
                continue
            if dp[j][1] >= c["k"]:
                continue
            ns = dp[j][0] + c["score"]
            if ns > dp[v][0]:
                dp[v] = (ns, c["k"], dp[j][2] + [c])
    print()
    print("DP 结果（dp[v] = 匹配到第 v 回的最优得分）:")
    for v in range(1, 33):
        if dp[v][0] > NEG:
            c = dp[v][2][-1]
            print("   第%2d回 score=%.2f  p%04d u[%3d] %-10s 首联sim=%.2f"
                  % (v, dp[v][0], c["p"], c["ui"], c["text"][:10], c["sim"]))
        else:
            print("   第%2d回  -- 未匹配" % v)

    assign = {}
    for v in range(1, 33):
        if dp[v][0] > NEG:
            assign[v] = dp[v][2][-1]
    print()
    print("DP 覆盖 %d 回: %s" % (len(assign), sorted(assign)))
    print("待补: %s" % [v for v in range(1, 33) if v not in assign])

    # ---------- 待补回次：夹逼 + 首联搜索 ----------
    print()
    print("=" * 104)
    print("待补回次：夹逼 + 首联搜索")
    print("=" * 104)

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
        return best

    missing = [v for v in range(1, 33) if v not in assign]
    for v in missing:
        lo, hi = 0, len(flow)
        for a2, c in assign.items():
            if a2 < v:
                lo = max(lo, c["k"])
            elif a2 > v:
                hi = min(hi, c["k"])
        s, k = search_cpl(coup[v], lo + 1, hi)
        if k < 0:
            print("  第%2d回 区间[%d,%d) 宽%-6d -> **未找到**" % (v, lo, hi, hi - lo))
            continue
        assign[v] = {"k": k, "p": flow[k][0], "ui": flow[k][1], "text": flow[k][2][:40],
                     "kind": "插值", "val": v, "sim": round(s, 3), "cpl": v,
                     "off": 0, "tail": False, "banxin": False, "score": 0}
        print("  第%2d回 区间[%d,%d) 宽%-6d -> flow=%-7d p%04d u[%3d] sim=%.2f  %s"
              % (v, lo, hi, hi - lo, k, flow[k][0], flow[k][1], s, flow[k][2][:36]))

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
    print("=" * 104)
    print("最终 32 回")
    print("=" * 104)
    result = {}
    for v in range(1, 33):
        c = assign[v]
        ln = int(round(f2l(c["k"])))
        result[v] = {"flow": c["k"], "page": c["p"], "ui": c["ui"], "line": ln,
                     "kind": c["kind"], "hui_text": c["text"][:20],
                     "sim": round(c["sim"], 3),
                     "src": "回号+首联" if c["kind"] != "插值" else "首联插值"}
        print("  第%2d回 %-10s flow=%-7d p%04d u[%3d] -> 成品行%-7d %s"
              % (v, result[v]["src"], c["k"], c["p"], c["ui"], ln, c["text"][:24]))

    lns = [result[v]["line"] for v in range(1, 33)]
    print()
    print("成品行号单调递增: %s" % all(lns[i] < lns[i + 1] for i in range(31)))
    print("行号序列:", lns)

    json.dump({str(v): result[v] for v in result},
              open(os.path.join(BASE, "work", "bsf_hui_v8_positions.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v8_positions.json")


if __name__ == "__main__":
    main()
