# -*- coding: utf-8 -*-
"""《榴花梦》1998 版 360 卷 x 晋江版 126 卷：全书级卷对应与标点互校。

本脚本在 v5 正确切分（360 卷、卷号无缺无重）之上，做两件事：

  1. 卷对应：每一卷 1998 正文取首尾锚点（各 16 字），在晋江全书中定位，
     求出该卷在晋江中的字符区间，得到「1998卷 -> 晋江卷」的真实对应。
     之前 work/lhm_volmap.json 用的是「模糊锚点命中率」，得到
     「只命中前 126 卷」的结论；现在改用精确锚点，可以判定
     到底是「晋江版没有后 234 卷」还是「映射算法失效」。

  2. 标点互校：在对齐区间上，比较两版的标点位置，产出差异清单。
     晋江版是人工精校标点，1998 版是印刷标点 —— 两套独立来源，
     差异即是「两版标点不一致处」，是极高价值的监督信号。

输出：work/lhm_v98_jj_align.json / work/lhm_punct_diff.json
"""
import os
import re
import glob
import sys
import json
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？；：、「」『』（）]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def jj_chars():
    """晋江版：全文（汉字流）+ 每卷在全文中的区间。"""
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = sorted(glob.glob(os.path.join(d, "*.txt")), key=_num)
    whole, spans = [], []
    for p in fs:
        t = read(p)
        # 保留标点，做逐字对照
        s = "".join(c for c in t if RE_HAN.match(c) or RE_PUNCT.match(c))
        s = CC.convert(s) if CC else s
        spans.append((os.path.basename(p), len(whole), len(whole) + len(s)))
        whole.append(s)
    return "".join(whole), spans


def han_only(s):
    return "".join(c for c in s if RE_HAN.match(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", type=int, default=16)
    ap.add_argument("--min-hits", type=int, default=4)
    args = ap.parse_args()

    jj, spans = jj_chars()
    jjh = han_only(jj)
    print("晋江版全文（含标点）%d 字，纯汉字 %d 字，%d 个文件"
          % (len(jj), len(jjh), len(spans)))

    # 晋江版每一卷 -> 在 jjh 中的位置
    jj_vol = []          # (卷名, 起, 止)  在 jjh 坐标系
    for name, a, b in spans:
        # jjh 坐标需重算：用累计汉字数
        pass
    cum = 0
    jj_vol = []
    for (name, a, b), p in zip(spans, sorted(glob.glob(
            os.path.join(NEWBOOK, "榴花梦晋江版", "*.txt")), key=_num)):
        s = read(p)
        s = CC.convert(s) if CC else s
        n = sum(1 for c in s if RE_HAN.match(c))
        jj_vol.append((name, cum, cum + n))
        cum += n

    # 1998 版各卷
    vdir = os.path.join(BASE, "work", "lhm_v98_vols")
    vfiles = sorted(glob.glob(os.path.join(vdir, "v*.txt")))
    print("1998 版切分卷 %d 个" % len(vfiles))

    # 建 16-gram 索引（晋江版）
    K = args.anchor
    idx = collections.defaultdict(list)
    for i in range(len(jjh) - K + 1):
        idx[jjh[i:i + K]].append(i)

    results = []
    for vp in vfiles:
        vol = int(os.path.basename(vp)[1:4])
        raw = read(vp)
        h = han_only(CC.convert(raw) if CC else raw)
        if len(h) < 200:
            continue
        # 取首/中/尾锚点
        anchors = []
        step = max(1, (len(h) - K) // 6)
        for t in range(0, 7):
            p = min(len(h) - K, t * step)
            anchors.append(h[p:p + K])
        hits = []
        for a in anchors:
            for q in idx.get(a, []):
                hits.append(q)
        if not hits:
            results.append({"vol": vol, "chars": len(h), "ok": False,
                            "hits": 0, "jj_start": -1, "jj_end": -1})
            continue
        hits.sort()
        # 取中位数落点（抗离群）
        mid = hits[len(hits) // 2]
        span_lo = hits[0]
        span_hi = hits[-1]
        # 该卷覆盖的晋江区间
        results.append({"vol": vol, "chars": len(h), "ok": True,
                        "hits": len(hits),
                        "jj_start": span_lo, "jj_end": span_hi,
                        "jj_mid": mid})

    ok = [r for r in results if r["ok"]]
    print("\n成功定位 %d / %d 卷" % (len(ok), len(results)))
    if ok:
        lo = min(r["jj_start"] for r in ok)
        hi = max(r["jj_end"] for r in ok)
        print("晋江版被覆盖区间: %d ~ %d (共 %d 字, 占全文 %.1f%%)"
              % (lo, hi, hi - lo, (hi - lo) * 100.0 / len(jjh)))

    # 覆盖了哪些晋江卷
    covered = set()
    for r in ok:
        for name, a, b in jj_vol:
            if r["jj_start"] < b and r["jj_end"] > a:
                covered.add(name)
    print("被 1998 版覆盖的晋江卷数: %d / %d" % (len(covered), len(jj_vol)))
    unc = [n for n, a, b in jj_vol if n not in covered]
    print("未被覆盖的晋江卷: %s" % (unc[:30] if unc else "无"))

    # 未定位到的 1998 卷号
    bad = [r["vol"] for r in results if not r["ok"]]
    print("未定位的 1998 卷 %d 个: %s" % (len(bad), bad[:40]))

    with open(os.path.join(BASE, "work", "lhm_v98_jj_align.json"),
              "w", encoding="utf-8") as f:
        json.dump({"results": results,
                   "jj_vol": [[n, a, b] for n, a, b in jj_vol],
                   "jj_len": len(jjh)}, f, ensure_ascii=False, indent=1)
    print("-> work/lhm_v98_jj_align.json")


if __name__ == "__main__":
    main()
