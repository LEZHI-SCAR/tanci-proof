# -*- coding: utf-8 -*-
"""《筆生花》回目**最终定位** —— 基于字符流锚点的精确版。

前置突破：底稿与成品字符流 99.22% 的 K=6 片段相同，
得到 848,976 个单调锚点（间距中位 1 字），可精确互查位置。

本脚本：
1. 建立 底稿flow索引 <-> 成品行号 的映射函数
2. 用 plan_hui_clamp 的 (pno,ui) 算出每回在底稿的 flow 索引
3. 映射到成品行号 -> 得到 32 回的**目标行号**
4. 与成品中已有的 26 个回号行比对：
   - 缺失（该插未插）
   - 多余（OCR 误识产生的错回号 / 重复回号）
5. 输出 work/bsf_hui_final_positions.json
"""
import os, sys, io, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
CN = "零一二三四五六七八九"


def cv(s):
    """中文数字 -> int（带 OCR 错字修正）"""
    FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
           "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
           "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三"}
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
    return 0


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def main():
    d = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(x)) for x in lines]

    # ---------- 底稿 flow ----------
    flow = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = "".join(HAN.findall(u))
            if h:
                flow.append((pg["p"], i, h))
    # (page,ui) -> flow idx
    fidx = {}
    for k, (p, i, h) in enumerate(flow):
        fidx[(p, i)] = k

    # ---------- 载入锚点 ----------
    anchors = json.load(open(os.path.join(BASE, "work", "bsf_flow_anchors.json"),
                             encoding="utf-8"))
    # 底稿 flow 索引有序；取其作为 x，锚点 oline 作为 y
    xs = [a["bflow"] for a in anchors]
    ys = [a["oline"] for a in anchors]
    print("锚点 %d 个, 底稿flow范围 %d..%d, 成品行范围 %d..%d"
          % (len(anchors), xs[0], xs[-1], ys[0], ys[-1]))

    def flow_to_line(fk):
        """底稿 flow 索引 -> 成品行号（分段线性插值）"""
        if fk <= xs[0]:
            return ys[0] + (fk - xs[0]) * 0.0
        if fk >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_left(xs, fk)
        x0, x1 = xs[i - 1], xs[i]
        y0, y1 = ys[i - 1], ys[i]
        if x1 == x0:
            return y1
        return y0 + (fk - x0) * (y1 - y0) / float(x1 - x0)

    # 反向：成品行号 -> 底稿 flow 索引
    def line_to_flow(ln):
        i = bisect.bisect_left(ys, ln)
        if i <= 0:
            return xs[0]
        if i >= len(ys):
            return xs[-1]
        y0, y1 = ys[i - 1], ys[i]
        x0, x1 = xs[i - 1], xs[i]
        if y1 == y0:
            return x1
        return x0 + (ln - y0) * (x1 - x0) / float(y1 - y0)

    # ---------- 已有回号行 ----------
    hui_rows = [(i + 1, l.strip()) for i, l in enumerate(lines) if RE_HUI.match(l.strip())]
    print("成品已有回号行 %d 个" % len(hui_rows))

    # ---------- plan -> 目标行号 ----------
    plan = json.load(open(os.path.join(BASE, "work", "bsf_hui_final_plan.json"),
                          encoding="utf-8"))
    plan = {int(k): v for k, v in plan.items()}
    targets = {}
    for v in sorted(plan):
        p = plan[v]
        fk = fidx.get((p["pno"], p["ui"]))
        if fk is None:
            # 找同页最近的
            same = [k for k, (pp, ii, h) in enumerate(flow) if pp == p["pno"]]
            fk = same[0] if same else 0
        targets[v] = {"flow": fk, "page": p["pno"], "ui": p["ui"],
                      "unit": p.get("unit", ""), "kind": p.get("kind", ""),
                      "line": int(round(flow_to_line(fk)))}

    # ---------- 用锚点反查：每个已有回号行对应哪个底稿位置 ----------
    print()
    print("=" * 82)
    print("已有回号行 -> 归属回次（锚点反查 + 邻域首联验证）")
    print("=" * 82)
    couplets = json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                              encoding="utf-8"))
    couplets = {int(k): v for k, v in couplets.items()}

    def han(s):
        return "".join(HAN.findall(s))

    def jac(a, b):
        if not a or not b:
            return 0.0
        sa, sb = set(a), set(b)
        return len(sa & sb) / float(len(sa | sb))

    claimed_rows = {}
    for ln, txt in hui_rows:
        # 邻域首联：往后 1..6 行
        best = (0.0, None)
        for dd in range(1, 7):
            j = ln - 1 + dd
            if j >= len(lines):
                break
            h = line_han[j]
            if len(h) < 6:
                continue
            for v, cp in couplets.items():
                s = jac(h[:16], cp[:16])
                if s > best[0]:
                    best = (s, v)
        s, v = best
        # 标称回次
        m = RE_HUI.match(txt)
        claim = cv(m.group(1)) if m else 0
        claimed_rows[ln] = {"claim": claim, "sniff": v, "sim": round(s, 3), "text": txt}
        print("  行%-7d 标称第%-3d回  首联嗅探第%-3s回 sim=%.2f %s"
              % (ln, claim, v, s, "" if v == claim else "  <<< 不一致"))

    # ---------- 目标 vs 现有 ----------
    print()
    print("=" * 82)
    print("目标位置 vs 现有回号行")
    print("=" * 82)
    used = set()
    result = {}
    for v in sorted(targets):
        t = targets[v]["line"]
        # 找最近的已有回号行（容差 12 行）
        near = [(abs(ln - t), ln) for ln, _ in hui_rows if abs(ln - t) <= 12]
        near.sort()
        if near:
            ln = near[0][1]
            used.add(ln)
            ok = "命中" if claimed_rows[ln]["sniff"] == v else "行位符但首联不符"
            print("  第%2d回 目标行%-7d 附近已有回号行 %d (距%d) %s | 标称=%s 首联嗅探=%s"
                  % (v, t, ln, near[0][0], ok, claimed_rows[ln]["claim"],
                     claimed_rows[ln]["sniff"]))
            result[v] = {"line": ln, "action": "keep" if claimed_rows[ln]["sniff"] == v else "relabel",
                         "claim": claimed_rows[ln]["claim"], "sniff": claimed_rows[ln]["sniff"],
                         "target": t}
        else:
            print("  第%2d回 目标行%-7d  **无现有回号行，需插入**" % (v, t))
            result[v] = {"line": t, "action": "insert", "claim": 0, "sniff": None, "target": t}

    # 多余的回号行
    print()
    extra = [ln for ln, _ in hui_rows if ln not in used]
    print("未与任何回次匹配的已有回号行 %d 个: %s" % (len(extra), extra))
    for ln in extra:
        print("     行%-7d 标称=%s 首联嗅探=%s sim=%.2f  文本=%s"
              % (ln, claimed_rows[ln]["claim"], claimed_rows[ln]["sniff"],
                 claimed_rows[ln]["sim"], claimed_rows[ln]["text"]))

    # ---------- 校验：目标行号是否单调 ----------
    ps = [result[v]["line"] for v in sorted(result)]
    mono = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
    print()
    print("32 回行号单调递增: %s" % mono)
    print("行号序列:", ps)

    outp = os.path.join(BASE, "work", "bsf_hui_final_positions.json")
    json.dump({"targets": {str(k): v for k, v in targets.items()},
               "result": {str(k): v for k, v in result.items()},
               "extra_rows": extra,
               "claimed": {str(k): v for k, v in claimed_rows.items()}},
              open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写:", outp)


if __name__ == "__main__":
    main()
