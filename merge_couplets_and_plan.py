# -*- coding: utf-8 -*-
"""合并三个来源的首联，形成 32 回的**权威首联总表**，并做最终定位。

三个来源：
1. 《全文整理》**目录区**（行 36–98）：每回 1 行「第X回 + 首联」，最完整
2. 《全文整理》**正文**回目行（行 102+）：「第X回 + 首联」
3. 已有的 bsf_first_couplets.json（正文回目行提取）

然后在底稿（影印本 OCR）里定位每回的回目标题。

产出：
  work/bsf_couplets_merged.json   32 回首联总表
  work/bsf_hui_final_plan.json    最终定位方案
"""
import os, sys, re, io, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
FULL = paths.find("繡像筆生花-全文整理.txt")
OUT_CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
OUT_PLAN = os.path.join(BASE, "work", "bsf_hui_final_plan.json")

CN = "零一二三四五六七八九"
DIGIT_FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
             "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一",
             "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
             "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
             "兩": "两", "兩": "两"}
HAN = re.compile(r"[㐀-䶿一-鿿]")
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,6})回")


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


def build_couplets():
    """从《全文整理》目录区 + 正文区提取首联。"""
    L = io.open(FULL, encoding="utf-8", errors="ignore").read().split("\n")
    cand = collections.defaultdict(list)
    for i, ln in enumerate(L):
        s = ln.strip()
        m = RE_HUI.match(s)
        if not m:
            continue
        v = cv(m.group(1))
        if not (1 <= v <= 32):
            continue
        h = "".join(HAN.findall(s[m.end():]))
        if len(h) >= 4:
            cand[v].append((i + 1, h[:16]))
    # 目录区在前 100 行，正文区在后
    merged = {}
    for v, lst in cand.items():
        # 取最长的一条（首联完整）
        best = max(lst, key=lambda x: len(x[1]))
        merged[v] = best[1]
    return merged, cand


def main():
    merged, cand = build_couplets()
    print("《全文整理》提取到的回次: %s" % sorted(merged))
    print("缺: %s" % [v for v in range(1, 33) if v not in merged])

    # 与已有表合并
    old_p = os.path.join(BASE, "work", "bsf_first_couplets.json")
    if os.path.exists(old_p):
        old = json.load(open(old_p, encoding="utf-8"))
        for k, val in old.items():
            v = int(k)
            if not isinstance(val, str):
                continue
            if v not in merged or len(merged[v]) < len(val):
                merged[v] = val[:16]
    print("合并后覆盖: %s" % sorted(merged))
    json.dump({str(k): v for k, v in sorted(merged.items())},
              open(OUT_CP, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ---- 在底稿里定位 ----
    d = json.load(open(BA, encoding="utf-8"))
    pages = [p for p in d["pages"] if p["p"] > 12]
    flow = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            flow.append((pg["p"], i, u, "".join(HAN.findall(u))))
    # 转简体后比较
    flow_s = [(p, i, u, to_simplified(h)) for p, i, u, h in flow]

    coup = {k: to_simplified(v) for k, v in merged.items()}

    # 阶段1：首联命中（用 2 字片段计票，最稳健）
    scores = {}
    for v, cp in coup.items():
        if not cp:
            continue
        frags = [cp[i:i + 2] for i in range(0, max(1, len(cp) - 1))]
        if not frags:
            continue
        cnt = collections.Counter()
        for k, (p, i, u, h) in enumerate(flow_s):
            if len(h) < 2:
                continue
            sc = sum(1 for fr in frags if fr in h)
            if sc >= 2:
                cnt[k] = sc
        scores[v] = cnt
        if cnt:
            top = cnt.most_common(3)
            print("第%2d回 首联最佳: %s" % (
                v, "  ".join("p%04d u[%d](%d)" % (flow_s[k][0], flow_s[k][1], sc)
                             for k, sc in top)))
        else:
            print("第%2d回 首联无 >=2 命中" % v)

    # 阶段2：回号残片
    HUI_FRAG = re.compile(r"第?[0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸]{1,6}回?")
    frag_hits = collections.defaultdict(list)
    for k, (p, i, u, h) in enumerate(flow):
        for m in HUI_FRAG.finditer(u):
            fr = m.group(0)
            vv = cv(fr.replace("第", "").replace("回", ""))
            if 1 <= vv <= 32:
                frag_hits[vv].append((k, fr))

    # 阶段3：结合两者 + 单调性，选最终位置
    chosen = {}
    for v in range(1, 33):
        cands = []
        for k, sc in scores.get(v, {}).items():
            p, i, u, h = flow_s[k]
            # 附近 3 个 unit 内的回号残片
            best_frag = None
            for dk in range(-3, 4):
                kk = k + dk
                if 0 <= kk < len(flow):
                    for k2, fr in frag_hits.get(v, []):
                        if k2 == kk:
                            best_frag = (kk, fr)
            cands.append((sc, k, p, i, u, best_frag))
        if not cands:
            # 无首联命中：仅靠回号残片 + 页序插值
            fr = frag_hits.get(v, [])
            if fr:
                k, s = fr[0]
                chosen[v] = dict(pno=flow[k][0], ui=flow[k][1], unit=flow[k][2],
                                 mode="仅回号残片", frag=s, score=0)
            continue
        cands.sort(reverse=True)
        sc, k, p, i, u, bf = cands[0]
        chosen[v] = dict(pno=p, ui=i, unit=u, mode="首联定位",
                         couplet_score=sc,
                         frag=bf[1] if bf else None,
                         frag_pos=(flow[bf[0]][0], flow[bf[0]][1]) if bf else None)

    print()
    print("=" * 68)
    print("最终定位")
    print("=" * 68)
    for v in sorted(chosen):
        c = chosen[v]
        print("  第%2d回 p%04d u[%3d] %-9s %s"
              % (v, c["pno"], c["ui"], c["mode"], c["unit"][:46]))
    print()
    print("已定位 %d / 32 回: %s" % (len(chosen), sorted(chosen)))
    print("未定位: %s" % [v for v in range(1, 33) if v not in chosen])

    json.dump(chosen, open(OUT_PLAN, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT_PLAN)


if __name__ == "__main__":
    main()
