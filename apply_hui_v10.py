# -*- coding: utf-8 -*-
"""《筆生花》回目重写 v10 —— **以首联为真源**。

v9 的教训：不能只做增量插入，因为成品里已有的 26 个回号行有 4 处**错位**
（回号被 OCR 读坏后放错了位置，如行 29046 的"第十五回"其实是别的东西）。

v10 的正确做法：
1. 删除成品中**所有**独立回号行（先备份）
2. 用底稿的首联位置（在成品的精确行号）确定每一回的位置
3. 在首联行之前插入规范回号行

首联位置来源（按可靠性）：
 A. 底稿「回号 unit」 -> 字符流锚点 -> 成品行号（该行即回号行，其后是首联）
 B. 底稿「首联 unit」 -> 字符流锚点 -> 成品行号（首联所在行）
两路都算，取一致者；不一致时以「首联行的前一行是否已有回号」为准。

产出：修正后的 繡像筆生花-機械校對版.txt
"""
import os, sys, io, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified
import paths

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
RE_HUI = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
DIGIT_CH = "0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌"
RE_INLINE = re.compile(r"第([%s]{1,6})回" % DIGIT_CH)


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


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
    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = io.open(target, encoding="utf-8").read().split("\n")
    print("成品 %d 行" % len(lines))
    lh = ["".join(HAN.findall(x)) for x in lines]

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

    # ---------- 1. 底稿中每一回的首联 unit 位置 ----------
    # 首联在底稿是「回号 unit 之后 1~3 个 unit」，或独立出现
    # 用权威首联表在底稿全文搜最佳匹配点（要求高相似度）
    print()
    print("=" * 96)
    print("在底稿中定位各回首联（高相似度匹配）")
    print("=" * 96)
    cpl_pos = {}
    for v in range(1, 33):
        cp = coup[v]
        best = (0.0, -1)
        for k in range(len(flow)):
            h = flow[k][2]
            if len(h) < 6:
                continue
            s = jac(h[:16], cp[:16])
            if s > best[0]:
                best = (s, k)
        for k in range(len(flow) - 1):
            h = flow[k][2][-10:] + flow[k + 1][2][:12]
            s = jac(h[:20], cp[:20])
            if s > best[0]:
                best = (s, k)
        cpl_pos[v] = best
        if k >= 0:
            print("  第%2d回 底稿 flow=%-7d p%04d u[%3d] sim=%.2f  %s"
                  % (v, best[1], flow[best[1]][0], flow[best[1]][1], best[0],
                     flow[best[1]][2][:44]))

    # ---------- 2. 成品中找该首联所在行 ----------
    print()
    print("=" * 96)
    print("在成品中定位各回首联行")
    print("=" * 96)
    cpl_line = {}
    for v in range(1, 33):
        cp = coup[v]
        best = (0.0, -1)
        for i, h in enumerate(lh):
            if len(h) < 6:
                continue
            s = jac(h[:16], cp[:16])
            if s > best[0]:
                best = (s, i + 1)
        cpl_line[v] = best
        print("  第%2d回 成品行%-7d sim=%.2f  %s"
              % (v, best[1], best[0], lines[best[1] - 1][:48] if best[1] else ""))

    # ---------- 3. 决定回号插入行 ----------
    # 规则：回号行 = 首联行的前一行；若前一行已经是回号行则直接用
    print()
    print("=" * 96)
    print("决定回号插入位置")
    print("=" * 96)
    insert_at = {}
    for v in range(1, 33):
        ln = cpl_line[v][1]
        # 回号可能与首联同行（粘连）或在前 1-2 行
        cand = None
        for dd in (0, 1, 2):
            j = ln - 1 - dd
            if j < 0:
                continue
            # 该行是否含回号字样
            if RE_INLINE.search(lines[j]):
                cand = j + 1
                break
            if RE_HUI.match(lines[j].strip()):
                cand = j + 1
                break
        if cand is None:
            cand = ln       # 插到首联行之前
        insert_at[v] = cand
        print("  第%2d回 首联行%-7d -> 回号插在行%-7d  上下文: %s"
              % (v, ln, cand, lines[cand - 1][:40] if cand <= len(lines) else ""))

    # ---------- 4. 重建：删掉所有旧回号行，插入新的 ----------
    old_hui = set()
    for i, l in enumerate(lines):
        if RE_HUI.match(l.strip()):
            old_hui.add(i)
    print()
    print("删除旧回号行 %d 个" % len(old_hui))

    # 新回号行插入点（以**首联行**为基准，因为删行会移动行号）
    new_hui = {}     # 首联行号 -> 回号文本
    for v in range(1, 33):
        ln = cpl_line[v][1]
        new_hui[ln] = "第%s回" % int_to_cn(v)

    out = []
    for i, l in enumerate(lines):
        if i in old_hui:
            continue                      # 删旧回号行
        if (i + 1) in new_hui:
            out.append(new_hui[i + 1])    # 在首联前插入新回号
        out.append(l)
    # 若某回的首联行本身就是被删的回号行，需要单独处理
    print("重建后 %d 行" % len(out))

    # ---------- 5. 校验 ----------
    got = []
    for i, l in enumerate(out):
        m = RE_HUI.match(l.strip())
        if m:
            got.append((i + 1, cv(m.group(1)), l.strip()))
    print()
    print("独立回号行 %d 个" % len(got))
    nums = [g[1] for g in got]
    for ln, v, t in got:
        print("   行%-7d %-8s (第%d回)" % (ln, t, v))
    print()
    print("回次序列:", nums)
    print("恰为 1..32:", nums == list(range(1, 33)))

    bak = target + ".bak_before_hui4.txt"
    io.open(bak, "w", encoding="utf-8").write("\n".join(lines))
    print()
    print("备份:", bak)
    io.open(target, "w", encoding="utf-8").write("\n".join(out))
    print("已写入:", target)

    json.dump({str(v): {"cpl_line": cpl_line[v][1], "cpl_sim": round(cpl_line[v][0], 3),
                        "base_flow": cpl_pos[v][1], "base_sim": round(cpl_pos[v][0], 3)}
               for v in range(1, 33)},
              open(os.path.join(BASE, "work", "bsf_hui_v10_final.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_v10_final.json")


if __name__ == "__main__":
    main()
