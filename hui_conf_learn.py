# -*- coding: utf-8 -*-
"""从底稿中**学习** OCR 数字混淆映射表。

思路
----
权威页表 work/hui_final_seq.json 给出 33 回的起始页，按页单调填充可得
「每页属于第几回」（页级真值，版心鱼尾独立佐证）。

扫全库所有「回号状」单元，抽出其中的数字串 obs，并记录该页的期望回数 v。
当 len(obs) == len(canon(v)) 时，逐位对齐：
    obs[i] == canon[i]            -> 正确字
    obs[i] != canon[i]            -> 记录混淆 obs[i] -> canon[i]
这样得到的混淆表是**从真实数据里长出来的**，不靠手写猜测。

产出：work/hui_conf_map.json   {错字: [正确字, ...]}   + 统计
"""
import os, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")

DIGCH = "零一二三四五六七八九十百千廿卅弌弍弎0123456789"
RE_NUM = re.compile(r"[%s]+" % DIGCH)
RE_HUISTART = re.compile(r"第")


def int_to_cn(n):
    D = "零一二三四五六七八九"
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    return str(n)


def main():
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}
    seq = {int(x["hui"]): int(x["page"])
           for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                   encoding="utf-8"))}

    # 页 -> 期望回数（单调填充）
    exp = {}
    h = 0
    for p in sorted(by_p):
        while h + 1 in seq and seq[h + 1] <= p:
            h += 1
        exp[p] = h

    # 收集所有含「回」且含数字的单元
    rows = []
    for p in sorted(by_p):
        pg = by_p[p]
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            s = str(u).strip()
            if "回" not in s or not RE_HUISTART.search(s):
                continue
            if len(s) > 20:
                continue
            nums = RE_NUM.findall(s)
            if not nums:
                continue
            rows.append((p, i, s, nums, exp[p]))

    print("回号状单元 %d 条" % len(rows))

    conf = collections.defaultdict(collections.Counter)
    exact = 0
    for p, i, s, nums, e in rows:
        if e == 0:
            continue
        canon = int_to_cn(e)
        # 数字串里最长的一段与 canon 等长时最可信
        best = None
        for nb in nums:
            if len(nb) == len(canon):
                best = nb
                break
        if best is None:
            # 允许长度差 1：取最长者
            best = max(nums, key=len)
            if abs(len(best) - len(canon)) > 1:
                continue
        if len(best) != len(canon):
            continue
        for a, b in zip(best, canon):
            if a == b:
                continue
            conf[a][b] += 1
        if best == canon:
            exact += 1

    print("严格正确 %d 条" % exact)
    print()
    print("混淆映射（错字 -> 可能正确字，按频次）：")
    out = {}
    for k in sorted(conf, key=lambda x: -sum(conf[x].values())):
        items = conf[k].most_common()
        out[k] = [c for c, _ in items]
        print("  %-3s -> %-24s  (%s)" % (
            k, ", ".join("%s:%d" % (c, n) for c, n in items),
            " ".join(s for s, _ in items)))

    json.dump(out, open(os.path.join(WORK, "hui_conf_map.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_conf_map.json")

    # 顺带统计：含数字但完全对不上的样本
    print()
    print("未对齐样本（前 60 条，含页/单元/原文/期望回）：")
    n = 0
    for p, i, s, nums, e in rows:
        if e == 0:
            continue
        canon = int_to_cn(e)
        joined = "".join(nums)
        ok = any(len(nb) == len(canon) and
                 all(a == b or (b in out.get(a, [])) for a, b in zip(nb, canon))
                 for nb in nums)
        if ok:
            continue
        print("  页%-5d ui%-4d %-24r 期望回%-3d canon=%-5s nums=%s"
              % (p, i, s[:22], e, canon, nums))
        n += 1
        if n >= 60:
            break
    print("未对齐共 %d 条" % n)


if __name__ == "__main__":
    main()
