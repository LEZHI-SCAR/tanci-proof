# -*- coding: utf-8 -*-
"""底稿《筆生花》**目录区 / 正文区** 边界判定 + 各回首联在正文的精确落点。

背景：plan_hui_clamp 的「首联」型锚点大量落在**目录区**（目录里也逐回列了首联），
导致目标行号指向目录而非正文。
本脚本改用**覆盖率**匹配（要求首联 2 字片段覆盖 >= 阈值），
并按页统计命中分布，用以识别目录页范围。
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = d["pages"]
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(CP, encoding="utf-8")).items()}

    # 全部 unit（带页号）
    units = []
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                units.append((pg["p"], i, h))
    print("unit 总数 %d" % len(units))

    # 每回首联的 2 字片段
    frag = {}
    for v, cp in coup.items():
        fs = [cp[i:i + 2] for i in range(len(cp) - 1)]
        frag[v] = fs

    # 命中：某 unit 覆盖了首联 >= 65% 的 2 字片段
    hits = collections.defaultdict(list)
    for p, i, h in units:
        hs = set(h[i:i + 2] for i in range(len(h) - 1))
        for v, fs in frag.items():
            if not fs:
                continue
            cov = sum(1 for f in fs if f in hs) / float(len(fs))
            if cov >= 0.65:
                hits[v].append((p, i, cov, h))

    # ---------- 页分布：判定目录区 ----------
    print()
    print("=" * 86)
    print("各回首联命中页分布（用于识别目录区）")
    print("=" * 86)
    toc_pages = collections.Counter()
    body_hit = {}
    for v in range(1, 33):
        lst = hits.get(v, [])
        pages_v = sorted(set(x[0] for x in lst))
        # 取覆盖率最高的一批
        if not lst:
            print("  第%2d回: 无命中" % v)
            continue
        best_cov = max(x[2] for x in lst)
        top = [x for x in lst if x[2] >= best_cov - 0.001]
        tp = sorted(set(x[0] for x in top))
        body_hit[v] = tp
        for p in tp:
            toc_pages[p] += 1
        print("  第%2d回 cov=%.2f 命中页=%s" % (v, best_cov, tp))

    print()
    print("按页统计命中回数（目录页会被 32 回同时命中）:")
    for p, c in sorted(toc_pages.items()):
        if c >= 3:
            print("   p%04d  被 %d 回命中" % (p, c))

    json.dump({str(v): body_hit[v] for v in body_hit},
              open(os.path.join(BASE, "work", "bsf_couplet_pages.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/bsf_couplet_pages.json")


if __name__ == "__main__":
    main()
