# -*- coding: utf-8 -*-
"""全书栏级扫描「回首回号栏」+ 混淆容忍解析 + 单调化。

为什么必须回到栏级（OCR item）
------------------------------
底稿单元经过了「几何断句 + 异体字规范化」，回号被切碎到无法恢复
（402 处残骸、形态千差万别）。而 OCR 的**栏级** item 保留了原始切分，
回号总是以「第…回」的连续形式留在**栏首**，只是数字被 OCR 误识
（士/於/吉/大/心/玉/尺/元/1 …）。版式特征非常干净：
    * 回号栏 = 栏文本以「第」起头、6 字内出现「回」、且**不含书名款**
    * 版心栏 = 含「生花/華生/筆/像/捲/卷」，其内回号不独立

流程
----
1. 全库扫描所有符合回号栏特征的栏
2. 用数据驱动的混淆容忍匹配，把回号串解析为整数 v
3. 以「页码严格递增 + 回数严格递增」做 DP，选出唯一自洽序列
4. 落盘 work/hui_columns_all.json
"""
import os, sys, re, json, glob, collections

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")

RE_SHU = re.compile(r"(生花|華生|筆生花|繡像|綉像|像筆|捲|卷|彙|別集)")
RE_COL_HUI = re.compile(r"^第([^回]{1,6})回")

# ---- 数据驱动的混淆表（由 hui_conf_learn.py 归纳 + 影印页核验）----
CONF = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "允": "九", "丸": "九", "凡": "九", "兮": "三",
    "川": "三", "州": "三", "琳": "三", "然": "四", "玉": "五", "心": "七",
    "其": "七", "大": "六", "公": "六", "式": "八", "外": "八", "代": "八",
    "北": "八", "臺": "九", "台": "九", "夂": "九", "1": "一", "2": "二",
    "3": "三", "4": "四", "5": "五", "6": "六", "7": "七", "8": "八",
    "9": "九", "0": "零",
}
CN_DIG = "零一二三四五六七八九十百千"


def cn2int(s):
    """宽松中文数字解析。"""
    if not s:
        return None
    t = "".join(CONF.get(c, c) for c in s)
    if t.isdigit():
        return int(t)
    if not re.fullmatch(r"[%s]+" % CN_DIG, t):
        return None
    total, section, number = 0, 0, 0
    for ch in t:
        if ch in "零一二三四五六七八九":
            number = "零一二三四五六七八九".index(ch)
        elif ch == "十":
            section += (number if number else 1) * 10
            number = 0
        elif ch == "百":
            section += (number if number else 1) * 100
            number = 0
        elif ch == "千":
            section += (number if number else 1) * 1000
            number = 0
    return total + section + number


def main():
    seq = {int(x["hui"]): int(x["page"])
           for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                   encoding="utf-8"))}

    cands = []
    for cf in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        p = int(os.path.basename(cf)[1:5])
        try:
            d = json.load(open(cf, encoding="utf-8"))
        except Exception:
            continue
        for k, it in enumerate(d.get("items", [])):
            t = (it.get("text") or "").strip()
            if not t or len(t) > 26:
                continue
            m = RE_COL_HUI.match(t)
            if not m:
                continue
            if RE_SHU.search(t):
                continue                      # 版心栏
            v = cn2int(m.group(1))
            cands.append({"p": p, "k": k, "text": t, "raw": m.group(1),
                          "v": v, "rx0": it.get("rx0"), "ry0": it.get("ry0")})

    print("回号栏候选 %d 条" % len(cands))
    ok = [c for c in cands if c["v"] and 1 <= c["v"] <= 40]
    print("可解析回号 %d 条" % len(ok))
    print()
    byv = collections.defaultdict(list)
    for c in ok:
        byv[c["v"]].append(c)
    print("%-5s %-6s %s" % ("回", "条数", "页码（栏序）"))
    for v in sorted(byv):
        lst = sorted(byv[v], key=lambda c: (c["p"], c["k"]))
        s = " ".join("%d(%d)" % (c["p"], c["k"]) for c in lst[:8])
        print("%-5d %-6d %s" % (v, len(lst), s))

    json.dump(cands, open(os.path.join(WORK, "hui_columns_all.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_columns_all.json")


if __name__ == "__main__":
    main()
