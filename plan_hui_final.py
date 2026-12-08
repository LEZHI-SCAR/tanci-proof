# -*- coding: utf-8 -*-
"""《筆生花》回目补全 —— 最终定位与修复。

本轮已弄清的机制（全部经实测验证）：
1. **底稿 work/book_base.json 里回号 unit 是存在的**，共 135 处「第X回」形态
   但其中约 120 处是**版心**（每页都印当前回次+书名+卷次）
2. 真回目标题只有 16 处能通过**首联校验**（其后 1–2 个 unit 匹配该回首联）
3. 另外 11 回的回目被 OCR **拆散**：
   - 「第X回」与首联**黏在同一 unit**（如 p1267 u[72]「回靜遼塵國恩隆重」）
   - 回号被拆成两个 unit（如 p1267 u[71]「第三十二一」+ u[72]「回…」）
4. 回号本身也会被 OCR 误识：「吉」=十、「於」=十、「士」=十、
   「元/尺/允/外」=九、「大」=六、「式」=八、「其」=七

定位算法：
  对每一回 v，在「左右已知锚点」界定的页区间内，
  找**与该回首联字符集最相似的 unit**，
  再在该 unit 及其前后 2 个 unit 内寻找「第X回」形态的残片。
  综合「首联相似度」与「回号残片距离」打分。

产出 work/bsf_hui_final_plan.json
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.join(BASE, "work", "book_base.json")
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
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


def jacc(a, b):
    if not a or not b:
        return 0.0
    A, B = set(a), set(b)
    return len(A & B) / len(A | B)


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = [p for p in d["pages"] if p["p"] > 12]
    coup = {int(k): v for k, v in
            json.load(open(COUP, encoding="utf-8")).items()}

    # 流式索引
    flow = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            flow.append((pg["p"], i, u, "".join(HAN.findall(u))))

    # ---- 阶段1：高置信锚点（首联校验） ----
    scored = json.load(open(os.path.join(BASE, "work", "bsf_real_hui_titles.json"),
                            encoding="utf-8"))
    anchors = {}
    for r in scored:
        if r["score"] >= 0.15 and r["hui"] and 1 <= r["hui"] <= 32:
            if r["hui"] not in anchors or r["score"] > anchors[r["hui"]]["score"]:
                anchors[r["hui"]] = r

    def flow_idx(pno, ui):
        for k, f in enumerate(flow):
            if f[0] == pno and f[1] == ui:
                return k
        return None

    apos = {v: flow_idx(r["pno"], r["ui"]) for v, r in anchors.items()}
    apos = {v: k for v, k in apos.items() if k is not None}
    print("锚点 %d 个: %s" % (len(apos), sorted(apos)))

    # ---- 阶段2：逐回定位 ----
    plan = {}
    for v in range(1, 33):
        cp = coup.get(v, "")
        # 夹逼区间：对锚点回本身，区间为 (前一锚点, 后一锚点)；
        # 对非锚点回，区间为 (最近的前一锚点, 最近的下一锚点)
        lo, hi = 0, len(flow)
        prev_k = None
        next_k = None
        for a, k in sorted(apos.items()):
            if a < v:
                if prev_k is None or k > prev_k:
                    prev_k = k
            elif a > v:
                if next_k is None or k < next_k:
                    next_k = k
        if v in apos:
            # 锚点自身：直接采用锚点位置
            k = apos[v]
            plan[v] = dict(pno=flow[k][0], ui=flow[k][1], unit=flow[k][2],
                           hui_text=flow[k][2].strip(), couplet_hit=0,
                           mode="锚点")
            print("第%2d回: p%04d u[%3d]  %s  [锚点]"
                  % (v, plan[v]["pno"], plan[v]["ui"], plan[v]["unit"][:44]))
            continue
        lo = prev_k if prev_k is not None else 0
        hi = next_k if next_k is not None else len(flow)
        # 首联片段命中
        frags = [cp[i:i + 3] for i in range(0, max(1, len(cp) - 2))] if cp else []
        hit = collections.Counter()
        for k in range(lo, hi):
            h = flow[k][3]
            if len(h) < 3:
                continue
            for fr in frags:
                if fr in h:
                    hit[k] += 1
        if not hit:
            print("第%2d回: 首联无命中 (区间 %d-%d)" % (v, lo, hi))
            continue
        best_k, best_sc = hit.most_common(1)[0]
        # 回号残片：在最佳命中行附近 ±3 内找「第X回」
        cand = []
        for k in range(max(lo, best_k - 3), min(hi, best_k + 4)):
            pno, ui, u, h = flow[k]
            for m in HUI_FRAG.finditer(u):
                frag = m.group(0)
                vv = cv(frag.replace("第", "").replace("回", ""))
                cand.append((k, frag, vv))
        # 选 vv==v 且离 best_k 最近的
        exact = [c for c in cand if c[2] == v]
        if exact:
            k, frag, _ = min(exact, key=lambda c: abs(c[0] - best_k))
            plan[v] = dict(pno=flow[k][0], ui=flow[k][1], unit=flow[k][2],
                           hui_text=frag, couplet_hit=best_sc,
                           anchor=(flow[best_k][0], flow[best_k][1]),
                           mode="独立回号" if flow[k][2].strip().startswith("第")
                           and flow[k][2].strip().endswith("回") else "回号残片")
        else:
            k = best_k
            plan[v] = dict(pno=flow[k][0], ui=flow[k][1], unit=flow[k][2],
                           hui_text=None, couplet_hit=best_sc,
                           anchor=(flow[best_k][0], flow[best_k][1]),
                           mode="仅首联")
        print("第%2d回: p%04d u[%3d] 命中%d  %s  [%s]"
              % (v, plan[v]["pno"], plan[v]["ui"], best_sc,
                 plan[v]["unit"][:44], plan[v]["mode"]))

    print()
    got = sorted(plan)
    print("已定位 %d 回: %s" % (len(got), got))
    print("未定位: %s" % [v for v in range(1, 33) if v not in plan])

    json.dump(plan, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
