# -*- coding: utf-8 -*-
"""《再生缘》精校本 -> 训练语料（pdata9 的新增池）。

为什么这样做（结论性依据）
--------------------------
实测（《probe_zy_ceiling.py》）：
    * 字符多重集交集 0.939  -> 文本内容高度同源
    * 最佳序列比对一致率中位 0.62 -> **字符级对齐上限仅 62%**
    * 12 字片段定位成功率 1/10 -> 逐字标点迁移不可行
结论：抄本 OCR 上做「精校标点迁移」在数据层不成立。
但**精校本自身**是 65 万字「人工精校标点」的**简体**语料，
s2t 后即为**高质量繁体弹词标点语料**——此前完全未进训练集，
正好补上用户强调的「繁体训练集优先级」缺口。

产出：pdata9 的 tanci_trad 池
"""
import os
import re
import sys
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

LABELS = ["NONE", "，", "。", "？", "！"]
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def tokenize_labeled(s):
    """-> (字符流, 标签数组)。标点挂前一个字；标点字本身不入流。"""
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = LABELS.index(ch)
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


def main():
    src = os.path.join(NEWBOOK, "再生缘-陈端生.txt")
    raw = read(src)

    # 切分：序言区（约 1966 字）与正文区
    i = raw.find("第一回")
    j = raw.find("第一回", i + 3)
    head, body = raw[:i], raw[j:] if j > 0 else raw[i:]
    print("序言区 %d 字，正文区 %d 字" % (len(head), len(body)))

    segs = []
    for name, s in (("序言", head), ("正文", body)):
        toks, labs = tokenize_labeled(s)
        t = s2t("".join(toks))
        la = np.array(labs, dtype=np.int64)
        n_punct = int((la > 0).sum())
        n_han = sum(1 for c in t if "一" <= c <= "鿿")
        print("  %-4s %6d 字（含换行），汉字 %6d，标点 %6d（每 %.1f 字一个）"
              % (name, len(t), n_han, n_punct,
                 n_han / max(1, n_punct)))
        segs.append(("%s" % name, t, la))

    # ---- 质量检查：标点类型分布 / 句长分布 ----
    for name, t, la in segs:
        cnt = collections.Counter(la.tolist())
        print("\n[%s] 标签分布: %s" % (name,
              {LABELS[k]: v for k, v in sorted(cnt.items())}))
        # 句长 = 相邻标点间的字数
        lens = []
        cur = 0
        for ch, l in zip(t, la):
            if ch == "\n":
                cur = 0
                continue
            cur += 1
            if l > 0:
                lens.append(cur)
                cur = 0
        lens.sort()
        if lens:
            print("  句长: 中位 %d  均值 %.2f  P10 %d  P90 %d  共 %d 句"
                  % (lens[len(lens) // 2], sum(lens) / len(lens),
                     lens[len(lens) // 10], lens[len(lens) * 9 // 10], len(lens)))

    # ---- 导出为 npz（与 pdata6 同格式：x=字符id, y=标签）----
    import prep_punct_data6 as P6
    print("\n导出为 pdata9 的 zy_trad 池...")
    out = os.path.join(BASE, "work", "zy_trad.npz")
    # 复用 pdata6 的词表机制：这里先存字符流 + 标签，词表在拼装阶段统一
    chars, ys = [], []
    for name, t, la in segs:
        chars.append(t)
        ys.append(la)
    np.savez_compressed(out,
                        chars=np.array("".join(chars), dtype=object),
                        y=np.array(np.concatenate(ys), dtype=np.int64),
                        segs=np.array([n for n, _, _ in segs], dtype=object))
    print("  -> %s  (%d 字, %d 标点)"
          % (out, len("".join(chars)), int((np.concatenate(ys) > 0).sum())))

    # 样本核对
    print("\n样本（前 300 字，繁）：")
    print("  ", segs[1][1][:300])


if __name__ == "__main__":
    main()
