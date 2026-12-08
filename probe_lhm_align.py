# -*- coding: utf-8 -*-
"""
《榴花梦》三版对照的同源检测与卷次映射探针。

三版：
  晋江版   126 卷，简体，人工标点  -> 金标准（标点）
  1998版   10 册，简体，RapidOCR，有标点 -> 参照
  誊印全本  93 主体册 + 93 校勘附册，繁体，无标点 -> 真实推理输入

方法：字符流 K-gram 锚点。先把简体转繁（opencc），消除繁简差异。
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
    _cc = opencc.OpenCC("s2t")
except Exception:
    _cc = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return _cc.convert(s) if _cc else s


def strip_page_marks(s):
    """去掉 '========== 第 NNNN 页 ==========' 页标记。"""
    return re.sub(r"=+\s*第\s*\d+\s*页\s*=+\n?", "\n", s)


def strip_annot(s):
    """去掉 OCR 生成的 '无识别文字' 之类提示行。"""
    s = re.sub(r"^无识别文字\s*$", "", s, flags=re.M)
    s = re.sub(r"^第[一二三四五六七八九十百零]+页\s*$", "", s, flags=re.M)
    return s


def han_only(s):
    """只留汉字与换行，其余（数字、拉丁、标点）丢弃 —— 用于 K-gram 匹配。"""
    return "".join(ch for ch in s if "一" <= ch <= "鿿")


def build_index(text, K):
    """字符流 K-gram -> 首个出现位置（保持顺序用全表另建）。"""
    idx = {}
    for i in range(len(text) - K + 1):
        k = text[i:i + K]
        if k not in idx:
            idx[k] = i
    return idx


def match_positions(text, index, K):
    """返回 text 中每个位置在 index 主体里的位置（无则 -1），单调过滤后的锚点。"""
    out = []
    for i in range(len(text) - K + 1):
        p = index.get(text[i:i + K])
        if p is not None:
            out.append((i, p))
    # 单调过滤（LIS 思想：保留最长单调子序列的贪心近似）
    anchors = []
    best = -1
    for i, p in out:
        if p > best:
            anchors.append((i, p))
            best = p
    return anchors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--probe", type=int, default=6,
                    help="探测多少册誊印本")
    args = ap.parse_args()
    K = args.K

    # ---- 1. 晋江版全文（卷序拼接）----
    jj_dir = os.path.join(NEWBOOK, "榴花梦晋江版")
    jj_files = sorted(
        [p for p in glob.glob(os.path.join(jj_dir, "*.txt"))
         if "全文" not in os.path.basename(p) and "目录" not in os.path.basename(p)
         and "序" not in os.path.basename(p)],
        key=lambda p: int(re.match(r"(\d+)", os.path.basename(p)).group(1)))
    print("晋江版分卷 %d 个" % len(jj_files))

    jj_parts, jj_spans = [], []
    pos = 0
    for p in jj_files:
        raw = read(p)
        s = han_only(s2t(raw))
        jj_parts.append(s)
        jj_spans.append((os.path.basename(p), pos, pos + len(s)))
        pos += len(s)
    jj_full = "".join(jj_parts)
    print("晋江版全文（转繁后汉字流） %d 字" % len(jj_full))

    jj_index = build_index(jj_full, K)
    print("K=%d 索引 %d 条" % (K, len(jj_index)))

    # ---- 2. 誊印本 ----
    zg_dir = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    zg_files = sorted(
        [p for p in glob.glob(os.path.join(zg_dir, "*.txt"))
         if "附册" not in os.path.basename(p)],
        key=lambda p: int(re.match(r"(\d+)", os.path.basename(p)).group(1)))
    print("誊印本主体册 %d 个" % len(zg_files))

    # 全局粗匹配：先取全部誊印本的 K-gram 集合在晋江版中的命中比例
    print("\n=== 逐册探针（前 %d 册）===" % args.probe)
    print("%-30s %9s %9s %8s %10s" % ("册", "汉字数", "命中锚点", "命中率", "晋江版位置"))
    results = []
    for p in zg_files[:args.probe]:
        raw = strip_annot(strip_page_marks(read(p)))
        s = han_only(raw)
        anchors = match_positions(s, jj_index, K)
        hit = len(anchors)
        rate = hit / max(1, len(s) - K + 1)
        if anchors:
            # 众数偏移
            offs = collections.Counter(a[0] - a[1] for a in anchors).most_common(3)
            pos_desc = "JJ@%d" % anchors[0][1]
        else:
            offs = []
            pos_desc = "-"
        print("%-30s %9d %9d %7.2f%% %10s"
              % (os.path.basename(p)[:28], len(s), hit, rate * 100, pos_desc))
        results.append({"file": os.path.basename(p), "chars": len(s),
                        "anchors": hit, "rate": rate,
                        "offsets": offs, "first_jj": anchors[0][1] if anchors else -1})
    return results


if __name__ == "__main__":
    main()
