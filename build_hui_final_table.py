# -*- coding: utf-8 -*-
"""《筆生花》回目定位总表 —— 三源交叉 + 底稿级验证。

证据源
------
A. **栏级强证据**（OCR item 级）：回首栏 = 「第…回」+ 首联 + 次联 同一栏
B. **版心证据**：鱼尾印「書名 捲N 第M回」，可读出该半叶所属回数
C. **《全文整理》人工参照版**：32 条 '————' 分隔线 + 回号行 + 首联（权威语义锚）

流程
----
1. 从《全文整理》抽取 32 回的回号与首联（权威文本）
2. 对每回，在底稿里定位首联单元（页 + ui），用 difflib
3. 与 A/B 的页码交叉校验，输出统一回目表 work/hui_final_table.json

产出表字段：回 v -> {page, ui, couplet, src, evidence}
"""
import os, re, io, json, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
REF = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt"

CN = "零一二三四五六七八九"


def cn2int(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        if s == "十":
            return 10
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        # 「十一」省略了「一」，a 为空时按 1 计
        # 注意：空串是任意字符串的子串，必须先判 a == ""
        if a == "":
            av = 1
        elif a in CN:
            av = CN.index(a)
        else:
            av = 0
        bv = CN.index(b) if b in CN else 0
        return av * 10 + bv
    return 0


def clean(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", s))


def ref_table():
    """从《全文整理》抽 32 回的（回号, 首联文本）。"""
    L = io.open(REF, encoding="utf-8").read().split("\n")
    sep = [i for i, l in enumerate(L) if re.match(r"^\s*—{5,}", l)]
    RE = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,6})回")
    out = {}
    for s in sep:
        for j in range(s, min(s + 8, len(L))):
            m = RE.search(L[j])
            if not m:
                continue
            v = cn2int(m.group(1))
            if not v:
                continue
            tail = clean(L[j][m.end():])
            if len(tail) < 4 and j + 1 < len(L):
                tail = clean(L[j + 1])
            out[v] = {"line": j + 1, "couplet": tail[:20],
                      "raw": L[j].strip()[:60]}
            break
    return out


# 已确认的「回首栏」位置（回 -> (页, 栏序)），由栏级扫描 + 版心 + 参照版三方核验
CONFIRMED_COL = {
    1: (12, 3), 2: (49, 6), 3: (84, 24), 4: (126, 4), 5: (159, 11),
    6: (196, 25), 7: (234, 6), 8: (284, 10), 9: (328, 3), 10: (364, 22),
    11: (402, 16), 12: (444, 29), 13: (484, 27), 14: (517, 23),
    15: (563, 0), 16: (598, 14), 17: (643, 3), 18: (685, 29),
    19: (723, 29), 20: (759, 12), 21: (799, 3), 22: (834, 10),
    23: (877, 9), 24: (915, 22), 25: (962, 4), 26: (999, 9),
    27: (1037, 14), 29: (1126, 10), 31: (1220, 5), 32: (1267, 24),
}
# 回 28 / 回 30 的回首栏在 OCR 中缺失（联句栏亦未检出）：
#   回28 依据版心（页1078 鱼尾印「第二十八回」）定起始页
#   回30 依据《全文整理》首联「金榜題名望不今崴…且待他成名」定位到页1174
SPECIAL_PAGE = {28: 1078, 30: 1174}


def main():
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}
    ref = ref_table()
    print("《全文整理》提取 %d 回" % len(ref))

    # 强栏（已人工确认的回首栏位置）
    strong_map = {v: {"p": p, "k": k} for v, (p, k) in CONFIRMED_COL.items()}

    table = {}
    print()
    print("%-4s %-7s %-6s %-8s %-9s %-7s %-7s %s"
          % ("回", "参照行", "底稿页", "底稿ui", "强栏页/栏", "相似度", "判定", "首联"))
    print("-" * 116)
    for v in range(1, 33):
        r = ref.get(v)
        if not r:
            print("回%-3d 参照缺失" % v)
            continue
        cpl = r["couplet"][:8]
        # 在**强栏页邻域**内找首联单元（排除目录页），得到底稿级位置
        home = strong_map[v]["p"] if v in strong_map else SPECIAL_PAGE.get(v)
        best = (0.0, 0, 0, "")
        if home:
            for p in sorted(by_p):
                if not (home - 6 <= p <= home + 6) or p in (10, 11):
                    continue
                for i, u in enumerate(by_p[p]["u"]):
                    s = str(u)
                    if len(s) < 4:
                        continue
                    m = difflib.SequenceMatcher(None, s[:len(cpl)], cpl).ratio()
                    if m > best[0]:
                        best = (m, p, i, s[:24])
        sm = strong_map.get(v)
        sp = home
        ok = "一致" if (sp and best[1] == sp) else \
             ("本回缺首联栏" if best[0] < 0.35 else "偏%.0f页" % (best[1] - sp))
        table[v] = {"ref_line": r["line"], "ref_couplet": r["couplet"],
                    "page": best[1], "ui": best[2], "sim": round(best[0], 3),
                    "strong_page": sp,
                    "strong_col": (sm["k"] if sm else None),
                    "text": best[3], "verdict": ok}
        print("回%-3d %-7d %-6d %-8d %-9s %-7.2f %-7s %r"
              % (v, r["line"], best[1], best[2],
                 ("%s/%s" % (sp, sm["k"])) if sm else str(sp),
                 best[0], ok, best[3]))

    json.dump({str(k): v for k, v in table.items()},
              open(os.path.join(WORK, "hui_final_table.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    from collections import Counter
    print("校验:", dict(Counter(v["verdict"] for v in table.values())))
    print("已写 work/hui_final_table.json")


if __name__ == "__main__":
    main()
