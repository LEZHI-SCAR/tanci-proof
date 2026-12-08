# -*- coding: utf-8 -*-
"""诊断：当前成品中各回首联的最佳匹配行（用于回号插入）。

背景
----
《筆生花》成品的历史版本（72542 行 / 32 回号）= build_book4 + apply_hui_v10 两步产物：
  step1 build_book4.py punct  -> 加标点
  step2 apply_hui_v10.py      -> 删除所有回号行，按首联位置重新插入规范回号
我这次用 p8 重跑时只做了 step1，step2 被漏掉 -> 回号只剩 18 个。

本脚本先验证「按首联文本在成品中定位」这条路在 p8 新成品上仍然可用，
并检查单调性（回 v 的位置必须严格晚于回 v-1）。
"""
import os, sys, io, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_HUI = re.compile(r"^\s*第([0-9一二三四五六七八九十百零两]{1,6})回\s*$")


def jacc(a, b):
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        BASE, "..", "..", "..", "..", "文稿夹", "新书", "繡像筆生花-邱心如",
        "繡像筆生花-機械校對版.txt")
    target = os.path.abspath(target)
    lines = io.open(target, encoding="utf-8").read().split("\n")
    lh = [to_simplified("".join(HAN.findall(x))) for x in lines]
    print("成品 %s" % target)
    print("行数 %d" % len(lines))

    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    print("联句表 %d 条" % len(coup))

    # 现有回号行
    old_hui = [(i + 1, lines[i].strip()) for i in range(len(lines))
               if RE_HUI.match(lines[i].strip())]
    print("现有独立回号行 %d 个: %s" % (len(old_hui), [h[1] for h in old_hui]))

    print()
    print("=" * 100)
    print("各回首联在成品中的最佳匹配行（仅取 top3）")
    print("=" * 100)
    prev = 0
    ok = 0
    mono = True
    res = {}
    for v in range(1, 33):
        cp = coup.get(v, "")
        if not cp:
            continue
        cands = []
        for i, h in enumerate(lh):
            if len(h) < 6:
                continue
            s1 = jacc(h[:16], cp[:16])
            s2 = jacc(h[:10], cp[:10])
            sc = max(s1, s2)
            if sc > 0.30:
                cands.append((sc, i))
        cands.sort(reverse=True)
        top = cands[:3]
        # 单调约束：取第一个 > prev 的候选
        pick = None
        for sc, i in sorted(cands, key=lambda x: -x[0]):
            if i > prev:
                pick = (sc, i)
                break
        if pick is None and top:
            pick = top[0]
            mono = False
        if pick:
            res[v] = pick[1]
            prev = pick[1]
            ok += 1
        print("  第%2d回  联句=%s" % (v, cp[:24]))
        print("        top3=%s" % [(round(sc, 2), i + 1, lines[i][:22]) for sc, i in top])
        print("        选定 行%-7d sim=%.2f %s"
              % (pick[1] + 1, pick[0], lines[pick[1]][:26]) if pick else "        选定 None")

    print()
    print("定位成功 %d/32, 单调递增 %s" % (ok, mono))
    print("行号序列:", [res[v] + 1 for v in sorted(res)])
    json.dump({str(v): res[v] + 1 for v in res},
              open(os.path.join(BASE, "work", "diag_hui_match.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
