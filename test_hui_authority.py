# -*- coding: utf-8 -*-
"""离线验证 hui_authority.process 的效果（不涉及标点模型，纯底稿测试）。

检查项：
  1. 成品中的「第X回」是否只剩 1..33 且无重复
  2. 版心噪声行是否被剔除干净
  3. 正文中的「第X回」提及是否保留
"""
import json, os, re, sys, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import hui_authority

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")
RE_SHU = re.compile(r"(筆生花|生花|繡像|綉像)")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    # 造一个最小的 (text, punct) 结构
    inp = [(pg["p"], [(t, "") for t in pg["u"]]) for pg in pages]
    out = hui_authority.process(inp, drop_shumei=True)

    nums = []
    for pno, units in out:
        for text, pu in units:
            s = text.strip()
            m = RE_HUI.match(s)
            if m:
                nums.append((pno, s, hui_authority.cn_to_int(m.group(1))))
    print()
    print("成品中的回目行数: %d" % len(nums))
    cnt = collections.Counter(v for _, _, v in nums)
    dup = {k: c for k, c in cnt.items() if c > 1}
    print("回号集合: %s" % sorted(cnt))
    print("重复: %s" % (dup if dup else "无"))
    missing = [x for x in range(1, 34) if x not in cnt]
    print("缺失(1-33): %s" % missing)
    extra = [x for x in cnt if x > 33]
    print("超出33: %s" % extra)

    # 版心残留检查
    shu_left = []
    for pno, units in out:
        for text, pu in units:
            if RE_SHU.search(text) and len(text.strip()) <= 16:
                shu_left.append((pno, text.strip()))
    print()
    print("残留书名款行: %d" % len(shu_left))
    for x in shu_left[:12]:
        print("   ", x)

    # 页尾最后 3 单元残留检查
    tail_hui = []
    for pno, units in out:
        if len(units) < 3:
            continue
        for text, pu in units[-3:]:
            if RE_HUI.match(text.strip()):
                tail_hui.append((pno, text.strip()))
    print("页尾末3单元中的回目行: %d" % len(tail_hui))
    for x in tail_hui[:12]:
        print("   ", x)


if __name__ == "__main__":
    main()
