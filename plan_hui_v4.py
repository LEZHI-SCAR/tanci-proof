# -*- coding: utf-8 -*-
"""《筆生花》回目最终定位 v4 —— 真回目 22 个 + 首联插值补 10 个。

已确立的事实（见 classify_hui.py / plan_hui_v3.py）：
- 底稿 p1-p12 = 卷首（目次区，含 32 回回号+首联，但不是正文回目）
- 底稿 p13-p36 = **第 1 回正文**（p37 u[1] 才是第 1 回的真回目行）
- 真回目的判据：底稿 unit 处于页面**中部** 且 成品中是**独立回号行**
- 22 个真回目已确定；缺 10 回（第 12/14/15/18/21/23/24/28/30/32 回）
  其回号被 OCR 读坏、与正文混排、或与首联粘连

补齐策略（按可靠性递减）：
A. **首联直落**：在底稿正文区（p>13）找该回首联的最强匹配点
B. **插值夹逼**：用相邻已知真回目的 flow 位置夹逼，首联匹配点须落在区间内
C. **底稿单位置**：用 plan_hui_clamp 得到的该回页码作为起点

最后用字符流锚点换算成品行号，并校验单调性。
"""
import os, sys, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified
import paths

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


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
    page_len = collections.Counter()
    for pg in d["pages"]:
        n = 0
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                flow.append((pg["p"], i, h))
                n += 1
        page_len[pg["p"]] = n

    # ---------- 已知真回目（来自 classify_hui 的独立回号行）----------
    real = json.load(open(os.path.join(BASE, "work", "bsf_real_hui_final.json"),
                          encoding="utf-8"))
    # 真回目 unit 在 flow 中的索引
    flow_key = {}
    for k, (p, i, h) in enumerate(flow):
        flow_key[(p, i)] = k

    known = {}
    for r in real:
        k = flow_key.get((r["p"], r["ui"]))
        if k is None:
            continue
        known[k] = r["prod"].strip()
    # 判定回次：靠首联反查
    def guess_v(text, prod_line):
        """用成品行号附近的成品首联反查回次"""
        return None

    # 先用底稿后随首联定回次
    known_v = {}
    for k, prod in known.items():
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
        known_v[k] = best
    print("已知真回目 unit %d 个" % len(known))
    for k in sorted(known):
        s, v = known_v[k]
        print("   flow=%-7d p%04d u[%3d] %-8s 首联->第%-3s回 sim=%.2f"
              % (k, flow[k][0], flow[k][1], known[k], v, s))

    # 回次 -> flow 位置
    v2k = {}
    for k, (s, v) in known_v.items():
        if v is None:
            continue
        if v not in v2k or s > known_v[v2k[v]][0]:
            v2k[v] = k
    print()
    print("由首联定回次覆盖 %d 回: %s" % (len(v2k), sorted(v2k)))

    # 成品里「独立回号行」给出的回次（按行号顺序与首联共同校正）
    lines = open(paths.find("繡像筆生花-機械校對版.txt"), encoding="utf-8").read().split("\n")
    RE_ST = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")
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

    # 回号 unit 的页序 -> 回次顺序：真回目按 flow 递增天然对应回次递增
    ordered = sorted(known_v.items(), key=lambda x: x[0])
    print()
    print("真回目按 flow 顺序（应与回次顺序一致）:")
    for idx, (k, (s, v)) in enumerate(ordered):
        print("   #%2d flow=%-7d p%04d 成品回号=%-8s 首联->第%s回 sim=%.2f"
              % (idx + 1, k, flow[k][0], known[k], v, s))

    # ---------- 缺失回次的首联落点 ----------
    missing = [v for v in range(1, 33) if v not in v2k]
    print()
    print("缺失回次: %s" % missing)

    # **关键**：22 个真回目按 flow 递增排列，其成品回号文本给出的回次序列
    # 也是严格递增的（第一…二十二、二十五、二十七、二十九、三十）。
    # 因此真回目 -> 回次 的映射由**序列位置**决定，而非首联反查。
    # 我们用「成品回号文本解数」+「首联反查」双票，冲突时以序列单调性裁决。
    CNU = "零一二三四五六七八九"

    def cv_cn(s):
        if s.isdigit():
            return int(s)
        if len(s) == 1:
            return CNU.index(s) if s in CNU else 0
        if s.count("十") == 1:
            a, b = s.split("十", 1)
            av = CNU.index(a) if a and a in CNU else 1
            bv = CNU.index(b) if b and b in CNU else 0
            return av * 10 + bv
        return 0

    seq = []
    for k, prod in sorted(known.items(), key=lambda x: x[0]):
        m = RE_ST.match(prod)
        seq.append((k, cv_cn(m.group(1)) if m else 0, prod))
    print()
    print("真回目序列（flow序 -> 成品回号解数）:")
    for i, (k, v, prod) in enumerate(seq):
        print("   #%2d flow=%-7d  %-8s -> %d" % (i + 1, k, prod, v))

    # 真回目的「期望回次」= 按序列单调性补全 1..32
    # 已知 22 个真回目落在回次 1..32 的某个严格递增子序列上；
    # 用「序列两端的回次 + 缺失个数」夹逼出每个真回目的回次。
    # 简单可靠法：真回目之间的空隙 = 回次差。
    # 我们用 LCS 思想：把 seq 的解数序列与 1..32 做单调对齐，最大化匹配。
    target_seq = list(range(1, 33))
    # DP: 最大化 (真回目数) 且保持相对顺序
    n, m = len(seq), 32
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best = dp[i + 1][j]
            if dp[i + 1][j + 1] > best:
                best = dp[i + 1][j + 1]
            if 0 < seq[i][1] == j + 1 and dp[i + 1][j + 1] + 1 > best:
                best = dp[i + 1][j + 1] + 1
            dp[i][j] = best
    # 回溯
    assign = {}
    i, j = 0, 0
    while i < n and j < m:
        if 0 < seq[i][1] == j + 1 and dp[i][j] == dp[i + 1][j + 1] + 1:
            assign[seq[i][0]] = j + 1
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i + 1][j + 1]:
            i += 1
        else:
            j += 1
    print()
    print("LCS 对齐后真回目回次:")
    for k, v, prod in seq:
        print("   flow=%-7d  %-8s -> 第%s回 %s"
              % (k, prod, assign.get(k, "?"), "" if assign.get(k) == v else "(与文本不符)"))

    # 用 LCS 结果覆盖首联反查（序列单调性更可靠）
    v2k = {}
    for k, v in assign.items():
        v2k[v] = k
    # 首联反查补充 LCS 未覆盖的（理论上不会少）
    for v, k in list(v2k.items()):
        pass
    print()
    print("真回目覆盖回次: %s" % sorted(v2k))
    known_ks = sorted(v2k.values())

    def best_cpl_pos(cp, lo_f, hi_f):
        """在 flow[lo_f:hi_f] 中找该首联最佳落点"""
        best = (0.0, -1)
        for k in range(max(0, lo_f), min(len(flow), hi_f)):
            h = flow[k][2]
            if len(h) < 6:
                continue
            s = jac(h[:16], cp[:16])
            if s > best[0]:
                best = (s, k)
        # 跨两 unit
        for k in range(max(0, lo_f), min(len(flow) - 1, hi_f)):
            h = flow[k][2][-10:] + flow[k + 1][2][:12]
            s = jac(h[:20], cp[:20])
            if s > best[0]:
                best = (s, k)
        return best

    filled = {}
    for v in missing:
        # 夹逼区间：找 v 的前后已知回次
        lo, hi = 0, len(flow)
        for a, k in v2k.items():
            if a < v:
                lo = max(lo, k)
            elif a > v:
                hi = min(hi, k)
        s, k = best_cpl_pos(coup[v], lo + 1, hi)
        filled[v] = {"k": k, "sim": round(s, 3), "lo": lo, "hi": hi}
        print("  第%2d回 区间[flow %d,%d) -> 最佳首联 flow=%-7d p%04d u[%3d] sim=%.2f  %s"
              % (v, lo, hi, k, flow[k][0], flow[k][1], s, flow[k][2][:40] if k >= 0 else ""))

    # ---------- 合并成 32 回完整 flow 序列 ----------
    all_v = dict(v2k)
    for v, info in filled.items():
        all_v[v] = info["k"]

    # 校验单调
    ks = [all_v.get(v, -1) for v in range(1, 33)]
    bad = [(v, ks[v - 1], ks[v]) for v in range(2, 33)
           if ks[v - 1] < 0 or ks[v] < 0 or ks[v - 1] >= ks[v]]
    print()
    if bad:
        print("单调冲突 %d 处:" % len(bad))
        for v, a, b in bad:
            print("   第%d回 flow %d >= 第%d回 flow %d" % (v - 1, a, v, b))
    else:
        print("32 回 flow 序列单调递增: 是")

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
    print("=" * 96)
    print("最终 32 回：底稿位置 -> 成品行号")
    print("=" * 96)
    result = {}
    for v in range(1, 33):
        k = all_v[v]
        ln = int(round(f2l(k)))
        src = "真回目" if v in v2k else "首联插值"
        result[v] = {"flow": k, "page": flow[k][0], "ui": flow[k][1],
                     "line": ln, "src": src, "text": flow[k][2][:44]}
        print("  第%2d回 %-9s flow=%-7d p%04d u[%3d] -> 成品行%-7d  %s"
              % (v, src, k, flow[k][0], flow[k][1], ln, flow[k][2][:34]))

    lns = [result[v]["line"] for v in range(1, 33)]
    print()
    print("成品行号单调递增: %s" % all(lns[i] < lns[i + 1] for i in range(31)))
    print("行号序列:", lns)

    json.dump({str(v): result[v] for v in result},
              open(os.path.join(BASE, "work", "bsf_hui_v4_positions.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v4_positions.json")


if __name__ == "__main__":
    main()
