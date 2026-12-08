# -*- coding: utf-8 -*-
"""扫描底稿全部**回号 unit**（严格形态），建立硬锚点。

底稿里回号是独立 unit，形态多样：
  「第一回」「第三十一回」「第三九回」「銑11十回」（OCR 数字错识）
  也可能回号与首联黏连在同一 unit
本脚本用宽松模式枚举所有「第X回」形态 unit，按页序输出。

产出 work/bsf_hui_units_scan.json
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
# 宽松：允许 OCR 错字
LOOSE = re.compile(
    r"[第]?[\u4e00-\u9fff\d]{0,3}[回]")


def cv(s):
    FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
           "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
           "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
           "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一"}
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
    if "卅" in s:
        return 30 + (cv(s.replace("卅", "")) if s.replace("卅", "") else 0)
    return 0


def main():
    d = json.load(open(BA, encoding="utf-8"))
    # 所有 unit，标注是否「短」（回号一般是独立短行）
    rows = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if not h:
                continue
            m = re.search(r"第([0-9一二三四五六七八九十百零兩两]{1,4})回", h)
            if m:
                rows.append((pg["p"], i, "严格", cv(m.group(1)), h))
                continue
            # 宽松：短 unit 以「回」结尾
            if len(h) <= 6 and h.endswith("回"):
                rows.append((pg["p"], i, "宽松", 0, h))
                continue
            # 黏连：unit 内含「回」且长度 <= 14
            if 0 < len(h) <= 14 and "回" in h:
                rows.append((pg["p"], i, "黏连", 0, h))

    print("候选回号 unit %d 个" % len(rows))
    by_kind = collections.Counter(r[2] for r in rows)
    print("形态分布:", dict(by_kind))

    print()
    print("=" * 92)
    print("严格形态（可解出回次）")
    print("=" * 92)
    strict = [r for r in rows if r[2] == "严格"]
    for p, i, k, v, h in strict:
        print("  p%04d u[%3d]  第%-3d回   %s" % (p, i, v, h[:40]))

    print()
    print("=" * 92)
    print("宽松形态（短 unit 结尾为「回」，回次待定）")
    print("=" * 92)
    loose = [r for r in rows if r[2] == "宽松"]
    for p, i, k, v, h in loose:
        print("  p%04d u[%3d]  %s" % (p, i, h[:40]))

    print()
    print("=" * 92)
    print("黏连形态")
    print("=" * 92)
    glue = [r for r in rows if r[2] == "黏连"]
    for p, i, k, v, h in glue:
        print("  p%04d u[%3d]  %s" % (p, i, h[:40]))

    json.dump([{"p": p, "ui": i, "kind": k, "val": v, "text": h}
               for p, i, k, v, h in rows],
              open(os.path.join(BASE, "work", "bsf_hui_units_scan.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/bsf_hui_units_scan.json")


if __name__ == "__main__":
    main()
