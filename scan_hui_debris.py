# -*- coding: utf-8 -*-
"""全库扫描：找出所有「第X回」残骸单元，按页序排列，为序列对齐做准备。

问题
----
成品回号从 32 个掉到 18 个。查因不是标点阶段，而是**底稿**阶段：
底稿里回号单元的形态千差万化——
    '第五回'      规范
    '第十一1'     数字错 + 与下一单元粘连
    '第二吉一回'  数字错（吉=廿）
    '一百元十五'  数字错
    '三十1回'     数字错
    '第二於四回'  数字错
    '趙樂寧生花祐捲四祐第三十回'  版心款与回号混排
    '笨十川回'    数字错
所以只有 18 个能命中严格正则 `^第X回$`。

本脚本把这些残骸全部扫出来，输出页序序列，供 align_hui_seq.py
与权威序列 1..33 做序列比对（补齐 + 纠错）。
"""
import os, sys, json, re, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

# 回号形态：含「回」，且同行其余部分是数字/中文数字/噪声
RE_HUI_ANY = re.compile(r"回")
CN_NUM = "一二三四五六七八九十百零兩两廿卅弍弎"
# 明显是版心/正文提及的排除项
# 注意：不能包含「一回」「十回」这类 —— 「第一回」「第十回」是**真回号**。
EXCLUDE = re.compile(
    r"回[續续]|看回|此回|下回|上回|前回|兩回|一回生|回身|回頭|回轉|回話|"
    r"回思|回顧|回想|回覆|回答|回禀|回報|回信|回禮|回帖|回書|回春|回門|"
    r"回朝|回光|回天|回煞|回神|回巢|回洞|回思量|回春")


def classify(text):
    """判断一个单元是否为回号残骸，返回 (是否, 提取到的数字串)。"""
    t = str(text).strip()
    if "回" not in t:
        return False, ""
    if EXCLUDE.search(t):
        return False, ""
    # 长度上限：回号+少量噪声
    if len(t) > 12:
        # 允许 '趙樂寧生花祐捲四祐第三十回' 这类混排：末尾含第X回
        m = re.search(r"第([%s0-9]{1,4})回\s*$" % CN_NUM, t)
        if m:
            return True, m.group(1)
        return False, ""
    m = re.search(r"第?([%s0-9]{1,4})回" % CN_NUM, t)
    if m:
        return True, m.group(1)
    # 无「第」但结尾是「回」，前面全是数字：'笨十川回' '三十1回' '然11十】回'
    m = re.search(r"([%s0-9】]{1,5})回\s*$" % CN_NUM, t)
    if m:
        return True, m.group(1)
    return False, ""


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    pages = base["pages"]
    hits = []
    for pg in pages:
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            ok, num = classify(u)
            if ok:
                hits.append({"p": int(pg["p"]), "i": i,
                             "text": str(u), "num": num})

    print("底稿 body 中回号残骸单元 %d 个" % len(hits))
    print()
    by_p = collections.defaultdict(list)
    for h in hits:
        by_p[h["p"]].append(h)
    for p in sorted(by_p):
        for h in by_p[p]:
            print("  页%-6d ui%-4d %-24r  提取=%r" % (h["p"], h["i"],
                                                      h["text"][:22], h["num"]))
    print()
    print("涉及页数 %d" % len(by_p))
    json.dump(hits, open(os.path.join(BASE, "work", "hui_debris_all.json"),
                         "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/hui_debris_all.json")


if __name__ == "__main__":
    main()
