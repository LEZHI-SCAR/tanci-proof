# -*- coding: utf-8 -*-
"""《榴花梦》三版同源度精确测量（修正版）。

要点：
  1. 晋江版索引必须包含 序/目录 文件 —— 否则誊印本首册（以自序开头）匹配率暴跌
  2. 誊印本 OCR 出来是「简体混杂」，必须与晋江版做同样的 s2t 归一
  3. 逐册报告，识别「哪几册对不上」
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

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def pages(s):
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "", s)


def s2t(s):
    return CC.convert(s) if CC else s


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def jj_files():
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "全文" not in os.path.basename(p)]
    # 序/目录在前，按文件名数字排序
    return sorted(fs, key=_num)


def zg_files():
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    return sorted(fs, key=lambda p: int(re.match(r"(\d+)", os.path.basename(p)).group(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--probe", type=int, default=12)
    args = ap.parse_args()
    K = args.K

    # ---- 晋江版全文（含序、目录）----
    parts, spans = [], []
    pos = 0
    for p in jj_files():
        s = han(s2t(read(p)))
        spans.append((os.path.basename(p), pos, pos + len(s)))
        parts.append(s)
        pos += len(s)
    jj = "".join(parts)
    print("晋江版全文（含序目录）转繁 %d 字，来源 %d 文件" % (len(jj), len(parts)))

    idx = {}
    for i in range(len(jj) - K + 1):
        idx.setdefault(jj[i:i + K], i)
    print("K=%d 索引 %d 条" % (K, len(idx)))

    # ---- 誊印本逐册 ----
    print("\n%-34s %8s %9s %8s  %s" % ("册", "汉字", "命中", "命中率", "晋江版落点"))
    rows = []
    for p in zg_files()[:args.probe]:
        s = han(s2t(pages(read(p))))
        hits = [(i, idx[s[i:i + K]]) for i in range(len(s) - K + 1)
                if s[i:i + K] in idx]
        rate = len(hits) / max(1, len(s) - K + 1)
        # 单调过滤
        mono, best = [], -1
        for i, q in hits:
            if q > best:
                mono.append((i, q))
                best = q
        span = (mono[0][1], mono[-1][1]) if mono else (-1, -1)
        print("%-34s %8d %9d %7.2f%%  [%d..%d] 锚点%d"
              % (os.path.basename(p)[:32], len(s), len(hits), rate * 100,
                 span[0], span[1], len(mono)))
        rows.append({"file": os.path.basename(p), "chars": len(s),
                     "hits": len(hits), "rate": rate, "mono": len(mono),
                     "jj_start": span[0], "jj_end": span[1]})
    return rows


if __name__ == "__main__":
    main()
