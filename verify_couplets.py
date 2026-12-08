# -*- coding: utf-8 -*-
"""交叉验证：联句表 vs 旧版成品（32 回号已正确插入的版本）。

背景
----
旧成品 繡像筆生花-機械校對版.txt.bak_before_p8 有 32 个独立回号行，
每个回号行的**下一行**就是该回的首联 —— 这是现成的黄金标注。
用它验证 work/bsf_couplets_merged.json（32 条联句）是否正确，
并给出每回首联的**成品原文**（可直接用于底稿匹配）。

产出 work/hui_couplets_verified.json
"""
import os, sys, io, re, json, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九十百零两"
RE_HUI = re.compile(r"^\s*第([" + CN + r"]{1,6})回\s*$")


def cn_to_int(d):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total = section = number = 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            unit = U[ch]
            if unit == 10:
                section += (number if number else 1) * 10
                number = 0
            else:
                section += number * unit
                number = 0
            total += section
            section = 0
    return total + section + number


def ratio(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    old_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        BASE, "..", "..", "..", "..", "文稿夹", "新书", "繡像筆生花-邱心如",
        "繡像筆生花-機械校對版.txt.bak_before_p8")
    old_path = os.path.abspath(old_path)
    lines = io.open(old_path, encoding="utf-8").read().split("\n")
    print("旧成品 %s（%d 行）" % (os.path.basename(old_path), len(lines)))

    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}

    # 抽取每个回号行及其后 2 行
    found = {}
    for i, ln in enumerate(lines):
        m = RE_HUI.match(ln)
        if not m:
            continue
        v = cn_to_int(m.group(1))
        nxt = []
        for j in range(i + 1, min(i + 3, len(lines))):
            h = to_simplified("".join(HAN.findall(lines[j])))
            if h:
                nxt.append(h)
        found[v] = {"line": i + 1, "text": ln.strip(), "after": nxt}
    print("独立回号行 %d 个: %s" % (len(found), sorted(found)))

    print()
    print("=" * 108)
    print("联句表校验（旧成品首联 vs 联句表）")
    print("=" * 108)
    verified = {}
    for v in range(1, 33):
        f = found.get(v)
        ref = coup.get(v)
        if not f:
            print("回%-3d  旧成品无此回号" % v)
            continue
        after = f["after"]
        head = after[0] if after else ""
        sc = ratio(head, ref[:7]) if ref and head else 0.0
        mark = "OK " if sc >= 0.55 else ("弱 " if sc >= 0.35 else "**不符**")
        print("回%-3d 行%-7d 首联=%-14r 联句表=%-14r sim=%.2f %s"
              % (v, f["line"], head[:12], (ref or "")[:12], sc, mark))
        verified[v] = {"line": f["line"], "head": head,
                       "head_full": after[0] if after else "",
                       "tail": after[1] if len(after) > 1 else "",
                       "ref": ref, "sim": round(sc, 3),
                       "verified": sc >= 0.55}
    good = sum(1 for v in verified if verified[v]["verified"])
    print()
    print("校验通过 %d / 32" % good)
    bad = [v for v in verified if not verified[v]["verified"]]
    print("不符: %s" % bad)
    json.dump(verified, open(os.path.join(BASE, "work", "hui_couplets_verified.json"),
                              "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/hui_couplets_verified.json")


if __name__ == "__main__":
    main()
