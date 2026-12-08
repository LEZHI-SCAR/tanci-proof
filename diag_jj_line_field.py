# -*- coding: utf-8 -*-
"""诊断：步骤 A 标注集的 `line` 字段在长行上是否失真。

发现（verify_e2_grid_cands.py 失败行样例）
--------------------------------------------
源文 029_第二十七卷.txt 物理 L99 有 **10 个韵句**（70 字），
但步骤 A 的 verses.jsonl 里 `line=99` 竟有 **76 个韵句**（ord 0~75），
而这些韵句实际分布在物理 L99~L102+。
⇒ 标注集的 `line` 字段在**超长段**上失真 ⇒ 不能用作「行」粒度的键。

影响面
------
若 `line` 失真，则：
  · 任何「按 line 分组」的推理都会把多行混成一行
  · 候选生成器的「行内格数 % 7 == 0」判别会被误触发
  · 回溯验收（步骤 A 的 ①全量回溯）为何仍能通过？—— 需查

本脚本量化：
  ① 每个 (file, line) 的 verse 数分布（多少行是「异常长行」）
  ② 标注集的 line 是否单调可逆（按 ord 顺序的 line 序列）
  ③ 用「重建文本」与「源文物理行」比对，验证 line 是否真的错位
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import build_lhm_jj_verses as B

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main():
    d = os.path.join(BASE, "work", "lhm_jj_verses")
    vers = [json.loads(l) for l in open(os.path.join(d, "verses.jsonl"),
                                        encoding="utf-8") if l.strip()]

    # ---------- ① 每行的 verse 数分布 ----------
    byline = defaultdict(list)
    for r in vers:
        byline[(r["file"], r["line"])].append(r)
    cnt = Counter(len(v) for v in byline.values())
    print("【①】(file,line) 分组后的 verse 数分布 top15：")
    for k, v in cnt.most_common(15):
        print("    %4d 句/行  →  %6d 行  (%.2f%%)"
              % (k, v, 100.0 * v / len(byline)))
    big = sum(v for k, v in cnt.items() if k > 8)
    print("    >8 句的行：%d / %d = %.2f%%" %
          (big, len(byline), 100.0 * big / len(byline)))
    big = sum(v for k, v in cnt.items() if k > 20)
    print("    >20 句的行：%d / %d = %.2f%%" %
          (big, len(byline), 100.0 * big / len(byline)))

    # ---------- ② line 是否单调 ----------
    print("\n【②】同一 file 内，ord 顺序上的 line 序列是否单调不减")
    byfile = defaultdict(list)
    for r in vers:
        byfile[r["file"]].append(r)
    bad_files = 0
    for fn, rs in byfile.items():
        rs.sort(key=lambda x: x["ord_in_line"] if "ord_in_line" in x else 0)
        # 原始记录顺序（即插入顺序）应与 (line, ord) 一致
        lines_seq = [r["line"] for r in rs]
        if lines_seq != sorted(lines_seq):
            bad_files += 1
    print("    插入顺序中 line 非单调的文件：%d / %d" % (bad_files, len(byfile)))

    # ---------- ③ 用源文物理行重建，验证 ----------
    print("\n【③】抽样验证：重建该行的 verse 序列 vs 源文物理行")
    for fn, ln in (("029_第二十七卷.txt", 99), ("003_第一卷.txt", 4),
                   ("048_第四十六卷.txt", 43)):
        key = (fn, ln)
        if key not in byline:
            print("    %s L%d 不在标注集" % (fn, ln))
            continue
        rs = sorted(byline[key], key=lambda x: x["ord_in_line"])
        txt = "".join(r["text"] for r in rs)
        raw = open(os.path.join(B.SRC_DIR, fn), encoding="utf-8").read().split("\n")
        src = HAN.findall(raw[ln - 1])
        # 找这段 verse 序列在源文里的物理行范围
        st = "".join(src)
        pos = st.find("".join(rs[0]["text"]))
        end = st.find("".join(rs[-1]["text"]))
        print("    %s L%d：标注 %d 句（%d 字）  源文该行 %d 字"
              % (fn, ln, len(rs), len(txt), len(src)))
        print("       源文首句位置 %d，末句位置 %d ⇒ 跨了 %d 个物理行"
              % (pos, end, (end - pos) // 28 + 1 if pos >= 0 and end > pos else -1))

    # ---------- ④ 全书：标注行 vs 源文行的字数是否吻合 ----------
    print("\n【④】逐 (file,line) 核对：标注字数 vs 源文物理行字数")
    file_cache = {}
    mismatch = 0
    total = 0
    examples = []
    for (fn, ln), rs in list(byline.items()):
        if fn not in file_cache:
            file_cache[fn] = open(os.path.join(B.SRC_DIR, fn),
                                  encoding="utf-8").read().split("\n")
        raw = file_cache[fn]
        if ln - 1 >= len(raw):
            continue
        src = HAN.findall(raw[ln - 1])
        ann = sum(len(r["text"]) for r in rs)
        total += 1
        if ann != len(src):
            mismatch += 1
            if len(examples) < 8:
                examples.append((fn, ln, ann, len(src)))
    print("    不吻合的 (file,line)：%d / %d = %.3f%%" %
          (mismatch, total, 100.0 * mismatch / max(1, total)))
    for fn, ln, ann, sl in examples:
        print("       %s L%d：标注 %d 字 vs 源文 %d 字" % (fn, ln, ann, sl))


if __name__ == "__main__":
    main()
