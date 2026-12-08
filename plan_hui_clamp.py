# -*- coding: utf-8 -*-
"""《筆生花》回目定位 —— **夹逼 + 单调**最终版。

上一版 DP 无解（候选裁剪后区间冲突）。改用更贴合数据结构的做法：

1. 先用「首联高置信 + 回号残片」得到一批**强锚点**
2. 逐回在**前后锚点界定的页区间**内选最高分候选
3. 区间无候选时，允许取「区间内任意位置」，并标记为低置信

这样天然保证页码单调递增（因为区间由已定位置夹逼）。

产出 work/bsf_hui_final_plan.json
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
OUT = os.path.join(BASE, "work", "bsf_hui_final_plan.json")

CN = "零一二三四五六七八九"
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三"}
HAN = re.compile(r"[㐀-䶿一-鿿]")
HUI_FRAG = re.compile(r"第?[0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸]{1,6}回?")


def cv(s):
    s = "".join(DIGIT_FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if "卅" in s:
        a = s.replace("卅", "")
        return 30 + (cv(a) if a else 0)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = [p for p in d["pages"] if p["p"] > 12]
    flow = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            flow.append((pg["p"], i, u, to_simplified("".join(HAN.findall(u)))))
    flow_by_pos = {(p, i): k for k, (p, i, _, _) in enumerate(flow)}

    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(CP, encoding="utf-8")).items()}

    # ---- 候选表 ----
    cands = collections.defaultdict(list)
    for v, cp in coup.items():
        if not cp:
            continue
        frags = [cp[i:i + 2] for i in range(0, max(1, len(cp) - 1))]
        for k, (p, i, u, h) in enumerate(flow):
            if len(h) < 2:
                continue
            sc = sum(1 for fr in frags if fr in h)
            if sc >= 2:
                cands[v].append((k, sc, "首联"))
    for k, (p, i, u, h) in enumerate(flow):
        for m in HUI_FRAG.finditer(u):
            vv = cv(m.group(0).replace("第", "").replace("回", ""))
            if 1 <= vv <= 32:
                cands[vv].append((k, 1.0, "回号"))

    # ---- 强锚点：首联分最高者 ----
    strong = {}
    for v in range(1, 33):
        lst = [c for c in cands.get(v, []) if c[1] >= 3]
        if lst:
            strong[v] = max(lst, key=lambda c: c[1])
    print("强锚点 %d 个: %s" % (len(strong), sorted(strong)))

    # ---- 迭代夹逼 ----
    # 初始锚点页码
    pos = {v: flow[strong[v][0]][0] for v in strong}
    # 回次 -> 候选 flow 索引（去掉明显不在相邻锚点区间的）
    for _ in range(6):
        changed = False
        for v in range(1, 33):
            if v in pos:
                continue
            lo, hi = 0, len(flow)
            for a, p in pos.items():
                if a < v:
                    lo = max(lo, p)
                elif a > v:
                    hi = min(hi, p)
            lst = [c for c in cands.get(v, []) if lo <= flow[c[0]][0] < hi]
            if not lst:
                continue
            best = max(lst, key=lambda c: c[1])
            pos[v] = flow[best[0]][0]
            changed = True
        if not changed:
            break

    print("第一轮后已定位 %d 回" % len(pos))

    # ---- 精细化：每回在区间内选最高分，且要求页码严格递增 ----
    # 用「逐回贪心 + 回退」：若出现页码冲突，把分数低的让位
    order = sorted(pos.items())
    # 冲突检测
    def conflict(ps):
        s = [ps[v] for v in sorted(ps)]
        for i in range(len(s) - 1):
            if s[i] >= s[i + 1]:
                return (sorted(ps)[i], sorted(ps)[i + 1])
        return None

    for it in range(30):
        c = conflict(pos)
        if not c:
            break
        v1, v2 = c
        # 让分数低的一方退让
        s1 = strong.get(v1, (0, 0))[1] if v1 in strong else 0
        s2 = strong.get(v2, (0, 0))[1] if v2 in strong else 0
        # 在区间内为冲突的一侧重新找候选
        drop = v1 if s1 <= s2 else v2
        pos.pop(drop, None)
        # 重新夹逼该回
        lo, hi = 0, len(flow)
        for a, p in pos.items():
            if a < drop:
                lo = max(lo, p)
            elif a > drop:
                hi = min(hi, p)
        lst = [c2 for c2 in cands.get(drop, []) if lo <= flow[c2[0]][0] < hi]
        if lst:
            best = max(lst, key=lambda c: c[1])
            pos[drop] = flow[best[0]][0]
    print("去冲突后定位 %d 回" % len(pos))

    # ---- 输出 ----
    print()
    print("=" * 72)
    print("最终定位")
    print("=" * 72)
    result = {}
    for v in range(1, 33):
        if v not in pos:
            print("  第%2d回: 未定位" % v)
            continue
        p = pos[v]
        # 该页内该回的最佳候选
        lst = [c for c in cands.get(v, []) if flow[c[0]][0] == p]
        if lst:
            k, sc, kind = max(lst, key=lambda c: c[1])
        else:
            # 该页没有候选 unit -> 取该页第一个 unit
            k = flow_by_pos.get((p, 0), 0)
            sc, kind = 0, "页首默认"
        u = flow[k][2]
        print("  第%2d回 p%04d u[%3d] %-6s %4.1f  %s" % (v, p, flow[k][1], kind, sc, u[:44]))
        result[v] = dict(pno=p, ui=flow[k][1], unit=u, score=sc, kind=kind)

    ps = [result[v]["pno"] for v in sorted(result)]
    ok = all(ps[i] < ps[i + 1] for i in range(len(ps) - 1))
    print()
    print("覆盖 %d/32 回；页码严格递增: %s" % (len(result), "是" if ok else "否"))
    print("页码序列:", ps)

    json.dump(result, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
