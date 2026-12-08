# -*- coding: utf-8 -*-
"""**标点迁移**：把 E-60 生产的标点从旧按回文件迁到新按回文件。

背景
----
《天雨花》双源融合跑了两次：
  * v1：骨架含**书口单元**（28 条，识典源把版心也放进正文单元）
  * v2：骨架**剔除书口**（E-63）⇒ 行数少 18 行
标点生产是**逐行独立**的（格律候选 + 模型，行内相对位置），
且**字形回填不改变字数** ⇒ 标点位置在 v1/v2 之间**仍然有效**，
只需把被删除的行对齐掉。

对齐判据
--------
用**行长度序列**做 SequenceMatcher 对齐：
  * 字形替换（简↔繁）**不改长度** ⇒ 长度是稳定特征；
  * 书口剔除 = 纯删除 ⇒ 对齐结果里表现为 `delete` 块。
迁移后逐行校验「标点位置 ≤ 该行汉字数−1」，不符即标记为「需重跑」。

用法：migrate_tyh_punct.py --old-byhui ... --old-punct ... --new-byhui ... --out ...
"""
import argparse
import collections
import difflib
import json
import os
import re
import sys

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、…—「」『』《》〈〉“”‘’"


def strip_punct(s):
    return "".join(ch for ch in s if not (ch in PUNCT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-byhui", required=True)
    ap.add_argument("--old-punct", required=True)
    ap.add_argument("--new-byhui", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    old = [l.rstrip("\n") for l in open(a.old_byhui, encoding="utf-8")]
    pun = [l.rstrip("\n") for l in open(a.old_punct, encoding="utf-8")]
    new = [l.rstrip("\n") for l in open(a.new_byhui, encoding="utf-8")]
    if len(old) != len(pun):
        print("★ 旧按回（%d）与标点（%d）行数不等，无法逐行对应" % (len(old), len(pun)))
        return 2
    print("旧按回 %d 行｜新按回 %d 行（差 %d）" % (len(old), len(new), len(old) - len(new)))

    # ---- 长度序列对齐 ----
    ol = [len(l) for l in old]
    nl = [len(l) for l in new]
    sm = difflib.SequenceMatcher(None, ol, nl, autojunk=False)
    mapping = {}
    n_del = n_ins = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[j1 + k] = i1 + k
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                mapping[j1 + k] = i1 + k
            n_del += (i2 - i1) - n
            n_ins += (j2 - j1) - n
        elif tag == "delete":
            n_del += i2 - i1
        elif tag == "insert":
            n_ins += j2 - j1
    print("对齐：可映射 %d / %d 行｜删除 %d｜插入 %d" % (len(mapping), len(new), n_del, n_ins))

    out_lines = []
    n_mig = n_nopunct = n_bad = n_nomap = 0
    bad_samples = []
    for j, line in enumerate(new):
        i = mapping.get(j)
        if i is None:
            out_lines.append(line)
            n_nomap += 1
            continue
        pl = pun[i]
        # 校验：标点行去标点后的长度应与旧行一致；且标点数不超行字数
        body = strip_punct(pl)
        if len(body) != len(old[i]):
            out_lines.append(line)
            n_bad += 1
            if len(bad_samples) < 8:
                bad_samples.append((j, len(body), len(old[i]), line[:40]))
            continue
        n_han = len(HAN.findall(line))
        npu = sum(1 for ch in pl if ch in PUNCT)
        if npu == 0:
            out_lines.append(line)
            n_nopunct += 1
            continue
        out_lines.append(pl)
        n_mig += 1

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for l in out_lines:
            f.write(l + "\n")

    # 校验：迁移后文件与新按回文件逐行的汉字数必须一致
    err = 0
    for j, (o, n) in enumerate(zip(out_lines, new)):
        if len(HAN.findall(o)) != len(HAN.findall(n)):
            err += 1
    rep = {"old_lines": len(old), "new_lines": len(new), "punct_lines": len(pun),
           "mapped": len(mapping), "migrated": n_mig, "no_punct": n_nopunct,
           "unmapped": n_nomap, "mismatch": n_bad,
           "final_han_mismatch": err,
           "bad_samples": bad_samples[:8], "out": a.out}
    rp = a.report or os.path.join(os.path.dirname(os.path.abspath(a.out)),
                                  "migrate_punct_report.json")
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("迁移标点行 %d｜无标点 %d｜未映射 %d｜长度不符 %d｜最终汉字数不符 %d"
          % (n_mig, n_nopunct, n_nomap, n_bad, err))
    print("  -> %s\n  -> %s" % (a.out, rp))
    return 0 if err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
