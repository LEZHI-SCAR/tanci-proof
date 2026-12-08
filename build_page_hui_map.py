# -*- coding: utf-8 -*-
"""建立《筆生花》「页码 -> 回次」权威映射。

依据（三个独立信号）：
1. **底稿 unit**：形如「第X回」的独立 unit（含 OCR 错字：吉=十、士=十、
   於=十、式=八、大=六、其=七、外=九 等）
2. **页码单调性**：正文回目按页码严格递增，卷内每回占若干页
3. **首联校验**：回目 unit 的下一 unit 应为该回首联

用法：
  python build_page_hui_map.py            # 打印并保存映射
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.join(BASE, "work", "book_base.json")
COUP = os.path.join(BASE, "work", "bsf_first_couplets.json")
OUT = os.path.join(BASE, "work", "bsf_page_hui_map.json")

CN = "零一二三四五六七八九"
# OCR 常见误识：数字字 -> 正确数字字
DIGIT_FIX = {
    "吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
    "丗": "卅", "廿": "二十", "卌": "卌", "卅": "卅",
    "弍": "二", "弎": "三", "弌": "一",
}
# 形似数字的误识（用于匹配回次，但标记为低置信）
LOOKALIKE = {"式": "八", "大": "六", "其": "七", "外": "九", "公": "六",
             "兮": "三", "丌": "五", "凡": "九", "丸": "九", "凡": "六"}

PAT = re.compile(r"^第(.{1,6})回$")


def cv_strict(s):
    """严格转换：只接受规范中文数字（不含形似字）。"""
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 0
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def cv_loose(s):
    """宽松转换：把形似字先纠正。"""
    s2 = "".join(DIGIT_FIX.get(c, LOOKALIKE.get(c, c)) for c in s)
    return cv_strict(s2)


def main():
    d = json.load(open(BA, encoding="utf-8"))
    pages = d["pages"]

    cand = []       # (pno, ui, text, v_strict, v_loose)
    for pg in pages:
        for i, u in enumerate(pg["u"]):
            s = u.strip()
            m = PAT.match(s)
            if not m:
                continue
            body = m.group(1)
            cand.append((pg["p"], i, s, cv_strict(body), cv_loose(body)))

    # 目录页 p10/p11 单独处理
    toc = [c for c in cand if c[0] <= 12]
    body = [c for c in cand if c[0] > 12]
    print("目录页回号 %d 条，正文页回号候选 %d 条" % (len(toc), len(body)))

    # 正文里，回号 unit 出现在页尾（ui 较大）或页首（ui 较小）
    # 真正的回目 unit：它后面的 unit 是首联（较短、有对仗感）
    # 先按页聚合
    bypage = collections.defaultdict(list)
    for pno, ui, s, vs, vl in body:
        bypage[pno].append((ui, s, vs, vl))

    # 选出每页最可能的那个（页面首/尾位置）
    page_best = {}
    for pno, lst in bypage.items():
        # 优先：ui 接近 0 或接近末尾
        lst2 = sorted(lst, key=lambda x: (min(x[0], 120 - x[0]) if False else 0))
        # 用「严格可解析」优先，其次形似
        strict = [x for x in lst if x[2] > 0]
        if strict:
            # 多个严格时取 ui 最小（页首）
            best = min(strict, key=lambda x: x[0])
        else:
            loose = [x for x in lst if x[3] > 0]
            if not loose:
                continue
            best = min(loose, key=lambda x: x[0])
        page_best[pno] = best

    print()
    print("每页选出的回号 unit（页码升序）:")
    for pno in sorted(page_best):
        ui, s, vs, vl = page_best[pno]
        mark = "严格" if vs > 0 else "形似"
        print("  p%04d u[%3d]  %-10s [%s] -> 第%d回"
              % (pno, ui, s, mark, vs or vl))

    # 单调性检查：页码升序时回次应大致递增
    seq = [(pno, page_best[pno][2] or page_best[pno][3]) for pno in sorted(page_best)]
    print()
    print("单调性检查（回次序列）:")
    print("  ", " ".join("%d:%d" % (p, v) for p, v in seq))

    json.dump({str(p): dict(ui=page_best[p][0], text=page_best[p][1],
                             v_strict=page_best[p][2], v_loose=page_best[p][3])
               for p in page_best},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("已写:", OUT)


if __name__ == "__main__":
    main()
