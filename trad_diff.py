# -*- coding: utf-8 -*-
"""原生繁体 vs 机械转换繁体 的用字差异分析。

问题
----
用户建议纳入「校对完善的繁体古典小说」以帮助识别繁体刊印版扫描件。
但现行管线用 opencc s2t 把简体语料**机械转换**为繁体。问题是：
    机械转换的繁体 ≠ 原生繁体
因为存在「一简对多繁」（著/着、乾/干、裡/裏/里、發/髮、麵/面…）
与「同字异体」（羣/群、牀/床、繡/绣…）两类差异。机械转换按词组规则
选一个，而真实刻本/校对本有各自的用字习惯。

若两者差异显著，则原生繁体语料提供的是 opencc 无法生成的信号，
必须纳入训练集；否则纳入只是重复。

方法
----
对同一本书的简体版与原生繁体版：
  1. 用 opencc s2t 转换简体版 -> X
  2. 与原生繁体版逐位置对齐（用 difflib.SequenceMatcher）
  3. 统计替换对中「转换器选错」的比例，并列出高频分歧字
"""
import os
import config_paths as _cfg
import os, sys, re, glob, difflib, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opencc

BASE = _cfg.BASE
EPUB_TXT = os.path.join(BASE, "work", "epub_txt")
RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def han_only(s):
    return "".join(ch for ch in s if RE_HAN.match(ch))


def load(path):
    return open(path, encoding="utf-8", errors="ignore").read()


def compare(simp_path, trad_path, cc, max_chars=20000, min_run=6):
    """返回 (统计dict, 高频分歧列表)。

    注意：difflib 的 SequenceMatcher 是 O(n^2) 最坏情况，CPU 被训练占满时
    必须限制字符数，否则会超时。故默认只取前 20000 字。
    """
    simp = han_only(load(simp_path))[:max_chars]
    trad = han_only(load(trad_path))[:max_chars]
    conv = han_only(cc.convert(simp))
    # 去掉转换结果里的简体残留，使长度可比
    n = min(len(conv), len(trad))
    conv, trad = conv[:n], trad[:n]
    sm = difflib.SequenceMatcher(None, conv, trad, autojunk=False)
    diffs = collections.Counter()
    total_match = 0
    total_align = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            total_match += i2 - i1
            total_align += i2 - i1
            continue
        total_align += max(i2 - i1, j2 - j1)
        # 收集替换块内的字对
        a = conv[i1:i2]
        b = trad[j1:j2]
        if len(a) == len(b):
            for x, y in zip(a, b):
                if x != y:
                    diffs[(x, y)] += 1
        else:
            for x in set(a):
                for y in set(b):
                    if x != y:
                        diffs[(x, y)] += 1
    return {"match_ratio": total_match / max(1, total_align),
            "diff_pairs": diffs,
            "n": n}, diffs.most_common(30)


def main():
    cc = opencc.OpenCC("s2t")
    pairs = []
    # EPUB 目录里同名（简体 / 繁體）配对
    for simp in sorted(glob.glob(os.path.join(EPUB_TXT, "*.txt"))):
        bn = os.path.basename(simp)
        if "（繁體）" in bn:
            continue
        trad = os.path.join(EPUB_TXT, bn.replace(".txt", "（繁體）.txt"))
        if os.path.exists(trad):
            pairs.append((simp, trad))
    # 红楼梦影 vs 红楼梦（简体 EPUB）
    hlm = os.path.join(EPUB_TXT, "红楼梦.txt")
    hong = os.path.join(_cfg.NEWBOOK, r"红楼梦影\02_读点古籍版\全本.txt")
    if os.path.exists(hlm) and os.path.exists(hong):
        pairs.append((hlm, hong))

    print("找到 %d 对可比较的简繁对照" % len(pairs))
    print("=" * 92)
    all_diff = collections.Counter()
    for sp, tp in pairs:
        st, _ = compare(sp, tp, cc)
        bn = os.path.basename(sp)
        print("%-38s 对齐字符 %7d  逐字一致率 %5.1f%%"
              % (bn[:38], st["n"], st["match_ratio"] * 100))
        all_diff.update(st["diff_pairs"])
    print()
    print("=" * 92)
    print("跨书累计的「转换器与原生繁体不一致」字对 Top 40：")
    print("  转换结果 -> 原生繁体   次数")
    tot = sum(all_diff.values())
    for (a, b), c in all_diff.most_common(40):
        print("    %s -> %s   %6d  (%.2f%%)" % (a, b, c, c * 100.0 / max(1, tot)))
    print()
    print("分歧字对种类: %d，总分歧次数: %d" % (len(all_diff), tot))


if __name__ == "__main__":
    main()
