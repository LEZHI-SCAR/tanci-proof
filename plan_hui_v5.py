# -*- coding: utf-8 -*-
"""《筆生花》回目最终定位 v5 —— **纯序列法**（不依赖首联字符串）。

至此已确立的事实：
- 底稿 p1-p12 = 卷首目次（列 32 回回号 + 首联），**不是**正文回目
- 底稿 p13+ = 正文；每页**版心**也印当前回次（单元在页首/页尾）
- **真回目** = 单元位于页面中部，其后紧跟该回首联
- 22 个真回目已用「成品中独立成行的回号」确认
- 底稿↔成品字符流 99.22% 相同，848,976 个单调锚点可精确换算行号

v5 的做法：
1. 取 22 个已确认真回目的**底稿 flow 位置**（严格递增）
2. 这 22 个位置对应的**回次**由「成品回号文本」按序列单调性判定
   （第一…二十二、二十五、二十七、二十九、三十 —— 本身严格递增）
3. 缺失的 10 个回次（12/14/15/18/21/23/24/26/28/30/32 中的空缺），
   在**前后真回目夹逼出的 flow 区间**内，用「该回首联」搜索落点
4. 换算成品行号，校验单调性

产出 work/bsf_hui_v5_positions.json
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


def cv(s):
    if s.isdigit():
        return int(s)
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
    flow_key = {}
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                flow_key[(pg["p"], i)] = len(flow)
                flow.append((pg["p"], i, h))

    # ---------- 1. 22 个已确认真回目 ----------
    real = json.load(open(os.path.join(BASE, "work", "bsf_real_hui_final.json"),
                          encoding="utf-8"))
    RE_ST = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")
    anchors_seq = []
    for r in sorted(real, key=lambda x: (x["p"], x["ui"])):
        k = flow_key.get((r["p"], r["ui"]))
        if k is None:
            continue
        m = RE_ST.match(r["prod"].strip())
        anchors_seq.append({"flow": k, "p": r["p"], "ui": r["ui"],
                            "line": r["line"], "text": r["prod"].strip(),
                            "val": cv(m.group(1)) if m else 0})
    print("真回目序列 %d 个（按 flow 递增）" % len(anchors_seq))
    for i, a in enumerate(anchors_seq):
        print("   #%2d flow=%-7d p%04d 成品行%-7d %-8s val=%d"
              % (i + 1, a["flow"], a["p"], a["line"], a["text"], a["val"]))

    # ---------- 2. 由「成品回号文本 + 单调性」定回次 ----------
    # 22 个真目目的成品回号文本解数序列：
    #   1,2,3,4,5,6,7,8,9,10,11,13,16,17,18,19,20,22,25,27,29,30
    # 它本身严格递增 => 与回次 1..32 做 LCS 对齐
    vals = [a["val"] for a in anchors_seq]
    n, m = len(vals), 32
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best = max(dp[i + 1][j], dp[i + 1][j + 1])
            if vals[i] == j + 1:
                best = max(best, dp[i + 1][j + 1] + 1)
            dp[i][j] = best
    assign = {}
    i = j = 0
    while i < n and j < m:
        if vals[i] == j + 1 and dp[i][j] == dp[i + 1][j + 1] + 1:
            assign[anchors_seq[i]["flow"]] = j + 1
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i + 1][j + 1]:
            i += 1
        else:
            j += 1
    print()
    print("LCS 对齐（LCS 长度=%d）:" % dp[0][0])
    for a in anchors_seq:
        v = assign.get(a["flow"])
        ok = "" if v == a["val"] else "  <文本读作%d" % a["val"]
        print("   flow=%-7d %-8s -> 第%s回%s" % (a["flow"], a["text"], v, ok))

    v2k = dict(assign)
    print()
    print("真回目覆盖回次 %d 个: %s" % (len(v2k), sorted(v2k)))
    missing = [v for v in range(1, 33) if v not in v2k]
    print("待补 %d 回: %s" % (len(missing), missing))

    # ---------- 3. 缺失回次：夹逼区间内搜首联 ----------
    print()
    print("=" * 94)
    print("缺失回次：夹逼区间内首联搜索")
    print("=" * 94)

    def search_cpl(cp, lo_f, hi_f):
        """在 flow[lo_f:hi_f] 搜首联最佳落点（单 unit 与跨 unit 两种）"""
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
        # 跨三 unit
        for k in range(max(0, lo_f), min(len(flow) - 2, hi_f)):
            h = flow[k][2][-8:] + flow[k + 1][2][:10] + flow[k + 2][2][:6]
            s = jac(h[:22], cp[:22])
            if s > best[0]:
                best = (s, k)
        return best

    filled = {}
    for v in missing:
        lo, hi = 0, len(flow)
        for a, k in v2k.items():
            if a < v:
                lo = max(lo, k)
            elif a > v:
                hi = min(hi, k)
        s, k = search_cpl(coup[v], lo + 1, hi)
        filled[v] = {"k": k, "sim": round(s, 3), "lo": lo, "hi": hi}
        print("  第%2d回 区间[flow %d,%d) 宽%-6d -> flow=%-7d p%04d u[%3d] sim=%.2f"
              % (v, lo, hi, hi - lo, k, flow[k][0] if k >= 0 else -1,
                 flow[k][1] if k >= 0 else -1, s))
        if k >= 0:
            print("        %s" % flow[k][2][:50])

    # ---------- 4. 合并 + 单调校验 ----------
    all_v = dict(v2k)
    for v, info in filled.items():
        all_v[v] = info["k"]

    ks = [all_v.get(v, -1) for v in range(1, 33)]
    conflicts = []
    for v in range(2, 33):
        if ks[v - 1] < 0 or ks[v] < 0:
            conflicts.append((v, ks[v - 1], ks[v]))
        elif ks[v - 1] >= ks[v]:
            conflicts.append((v, ks[v - 1], ks[v]))
    print()
    if conflicts:
        print("单调冲突 %d 处:" % len(conflicts))
        for v, a, b in conflicts:
            print("   第%d回 flow %s >= 第%d回 flow %s" % (v - 1, a, v, b))
    else:
        print("32 回 flow 序列单调递增: 是")

    # ---------- 5. 换算成品行号 ----------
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
    print("=" * 94)
    print("最终 32 回位置")
    print("=" * 94)
    result = {}
    for v in range(1, 33):
        k = all_v[v]
        ln = int(round(f2l(k)))
        src = "真回目" if v in v2k else "首联插值"
        result[v] = {"flow": k, "page": flow[k][0], "ui": flow[k][1],
                     "line": ln, "src": src, "text": flow[k][2][:44]}
        print("  第%2d回 %-9s flow=%-7d p%04d u[%3d] -> 成品行%-7d  %s"
              % (v, src, k, flow[k][0], flow[k][1], ln, flow[k][2][:32]))

    lns = [result[v]["line"] for v in range(1, 33)]
    print()
    print("成品行号单调递增: %s" % all(lns[i] < lns[i + 1] for i in range(31)))
    print("行号序列:", lns)

    json.dump({str(v): result[v] for v in result},
              open(os.path.join(BASE, "work", "bsf_hui_v5_positions.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v5_positions.json")


if __name__ == "__main__":
    main()
