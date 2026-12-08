# -*- coding: utf-8 -*-
"""E-69：《天雨花·雙源》成品标点换装（A → C 变体，混合域补联末）。

**改动面**：只替换正文的标点（C = mixed-grid th_mixed=0.30），
回目块 / 说明头 / 缩进 / 校记零改动；汉字流零改动（换装后逐行校验）。

**为什么这样做**（而不是重跑整条组装链）：
上一轮成品的组装没有独立脚本（内联完成），重建有引入新差异的风险；
而 C 相对 A 的差异**只在混合行（%7==0 且 >35 字）的标点**，
按 HAN 流对齐逐行替换是最小改动面。

**安全约束**：
1. 换装前后逐行 HAN 流必须完全一致（否则拒绝写出）；
2. 替换行数必须恰好等于 punct2 非 @@ 行数（多一行/少一行都拒绝）；
3. 旧成品已备份 `work/delivered_backup_20261110_e69/`。
"""
import re
import sys

HAN = re.compile(r"[\u4e00-\u9fff]")

DELIV = r"D:\文稿夹\新书\天雨花-機械校對版·雙源.txt"
OLD_P = r"D:\Program Files\WorkBuddy\bshtmp\work\tyh_punct_E69_A2.txt"
NEW_P = r"D:\Program Files\WorkBuddy\bshtmp\work\tyh_punct_E69_C2.txt"
OUT = r"D:\文稿夹\新书\天雨花-機械校對版·雙源.txt"


def han(s):
    return "".join(HAN.findall(s))


def main():
    delv = [l.rstrip("\n") for l in open(DELIV, encoding="utf-8")]
    oldp = [l.rstrip("\n") for l in open(OLD_P, encoding="utf-8")]
    newp = [l.rstrip("\n") for l in open(NEW_P, encoding="utf-8")]
    assert len(oldp) == len(newp), "A/C 行数不等"
    n_body_old = sum(1 for l in oldp if not l.startswith("@@"))
    print("成品 %d 行 | punct %d 行（正文 %d）" % (len(delv), len(oldp), n_body_old))

    # 正文行映射表：punct 非 @@ 行序号 -> 新文本
    new_body = [(i, l) for i, l in enumerate(newp) if not l.startswith("@@")]

    out = []
    j = 0            # punct 正文行指针
    n_rep = n_ins = 0
    started = False
    for d in delv:
        hd = han(d)
        # 说明头：原样保留（汉字流不会与正文首行相同）
        if not started and not hd:
            out.append(d)
            continue
        if not started and j == 0:
            # 正文尚未开始（还在头部/回目）——尝试匹配第一行正文
            pass
        if j < len(new_body):
            i, _np = new_body[j]
            old_line = oldp[i]
            if hd == han(old_line):
                started = True
                # 替换：保留成品的缩进（前导全角空格）
                indent = d[:len(d) - len(d.lstrip("　"))] if d else ""
                # 缩进可能含普通空格；按「非汉字前缀」取
                m = re.match(r"^[\s　]*", d)
                indent = m.group(0) if m else ""
                out.append(indent + _np)
                j += 1
                n_rep += 1
                continue
        if started:
            # 已进入正文后出现的非匹配行 = 回目/联插入行，原样保留
            n_ins += 1
            out.append(d)
        else:
            out.append(d)
    # 校验
    if j != len(new_body):
        print("★ 只匹配到 %d / %d 行正文 —— 拒绝写出" % (j, len(new_body)))
        return 2
    # 汉字流一致性
    bad = 0
    for a, b in zip(delv, out):
        if han(a) != han(b):
            bad += 1
    if bad:
        print("★ 汉字流不一致行 %d —— 拒绝写出" % bad)
        return 3
    ndiff = sum(1 for a, b in zip(delv, out) if a != b)
    print("替换 %d 行正文｜保留插入行 %d｜改动行 %d｜汉字流不一致 0 ✔"
          % (n_rep, n_ins, ndiff))
    if ndiff == 0:
        print("无差异（C 与现行一致？）—— 不写出")
        return 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for l in out:
            f.write(l + "\n")
    print("-> %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
