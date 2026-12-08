# -*- coding: utf-8 -*-
"""步骤 E-3a：候选级训练数据构造。

把步骤 A（晋江版）的标注集转成 p10 候选判定头可用的训练数据。

产出格式（与 p10 的 train.npz / test.npz 同构 + 一个候选 mask）
-----------------------------------------------------------------
  work/lhm_cand_p10/
    vocab.json
    train.npz   x(int32 字符 id) / y(int64 标点标签) / c(uint8 候选位)
    test.npz    同上
    meta.json

口径
----
  x[i]      第 i 个字符的 id（纯汉字流，标点不入流，0 = 换行）
  y[i]      第 i 个字符**之后**的标点标签（p10 原口径：标点挂前一个字）
             0=NONE 1=， 2=。 3=？ 4=！
  c[i]      候选位：1 = 该位置是格律候选；0 = 不是

  ⇒ **训练时只在 c[i]==1 的位置计算 loss**
    这就是「候选判定头」的机制：
    从「逐 token 自由预测」改成「在格律候选上判别」。

════════════════════════════════════════════════════════════════════
⚠️ v2 修正（2026-10-30）：标签改为**从源文直接推导**，不再累加标注偏移
════════════════════════════════════════════════════════════════════
v1 的做法：从 verses.jsonl 按 ord_in_line 累加 nchar 推出每个韵句的
标签位置。**这是错的** —— 累加只遍历 role=='verse' 的记录，
而全书有 **143 行是 (marker, verse) 混排**（曲牌/套数与韵句同行），
marker 的汉字数被漏加 ⇒ 该行后续韵句的标签整体**前移**。
实测：留出集 43/2,515 行标签错位。

v2 的做法：**直接扫描源文行的标点位置**。
  源文行 → 剥标点得汉字流 → 记下每个标点落在汉字流的第几位
这样标签与 x 的对齐是**构造性保证**，不依赖任何标注的偏移簿记。
标注集仍保留两个用途：
  ① 决定**哪些行进训练集**（只取有标注的行 = 韵文行 + 卷首页 8 字行）；
  ② 作为**交叉核对**（与源文推导结果对比，报告一致率），
     用来证明源文推导没有引入新错误。

同时做了两处口径归一：
  * 半角标点 ( , . ! ? ) 归一到全角（全书 125 处）
  * 5 类之外的标点（：24 、11 ；4 —15）**不建标签**（p10 类型头只有 5 类）
    ⇒ 这 54 处在数据里表现为 NONE。
"""
import config_paths as _cfg
import os
import re
import sys
import json
import argparse
from collections import Counter, defaultdict

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT
import build_lhm_jj_verses as B

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

# p10 的 5 类标签：0=NONE 1=， 2=。 3=？ 4=！
PUN_L2I = {"，": 1, "。": 2, "？": 3, "！": 4}
# 半角 → 全角归一（全书 125 处）
PUN_ALIAS = {",": "，", ".": "。", "!": "！", "?": "？"}
# 5 类之外、只记录不建标签的标点（全书 54 处）
PUN_OTHER = set("：、；—…")

# 留出卷（测试集）。取**最后 12 个卷文件**。
# ⚠️ 不要手写卷名 —— 文件名前缀编号与卷号错位
#    （如「089_第八十七卷.txt」的前缀 089 ≠ 卷号 87），
#    手写必然踩坑（已踩过一次：留出集为空）。
#    改为按文件名排序取尾部 N 个。
HOLDOUT_N = 12
HOLDOUT_FILES = []          # 运行时填充


def pick_holdout(src_dir=None):
    src_dir = src_dir or SRC_DIR
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".txt")
                   and B.FULLTEXT_MARK not in f and f not in B.PROSE_FILES)
    return files[-HOLDOUT_N:]


def source_chars_and_labels(raw_line):
    """源文行 → (汉字流 list, {汉字下标: 标点标签})。

    ⚠️ 标点挂在**前一个汉字**上（与 p10 的 labs[-1] = L2I[ch] 一致）。
    ⚠️ 5 类之外的标点不建标签（表现为 NONE）。
    """
    chars = []
    lab = {}
    for ch in raw_line:
        if HAN.match(ch):
            chars.append(ch)
            continue
        c = PUN_ALIAS.get(ch, ch)
        if c in PUN_L2I and chars:
            lab[len(chars) - 1] = PUN_L2I[c]
    return chars, lab


def annotation_labels(records):
    """由标注记录按 ord_in_line 累加推出的标签（**仅用于交叉核对**）。

    v1 的做法在这里被保留下来，作为「标注簿记口径」的对照。
    """
    label = {}
    off_han = 0
    for r in sorted(records, key=lambda x: x.get("ord_in_line", 0)):
        n_han = r.get("nchar", len(r.get("text", "")))
        tail = r.get("punct", "")
        if tail in PUN_L2I:
            label[off_han + n_han - 1] = PUN_L2I[tail]
        off_han += n_han
    return label


# ★ E-60（2026-11-10）：标注集与源文目录**参数化**，
#   使 1998 排印本标注集（work/lhm_v98_punct_cands/）可直接用于训练。
#   默认值保持原行为（晋江版）不变。
ANNO_DIR = os.path.join(BASE, "work", "lhm_jj_verses")
SRC_DIR = B.SRC_DIR


def load_records(anno_dir=None):
    anno_dir = anno_dir or ANNO_DIR
    vers = [json.loads(l) for l in
            open(os.path.join(anno_dir, "verses.jsonl"),
                 encoding="utf-8") if l.strip()]
    mk_path = os.path.join(anno_dir, "markers.jsonl")
    mk = []
    if os.path.exists(mk_path):
        mk = [json.loads(l) for l in open(mk_path, encoding="utf-8") if l.strip()]
    byline = defaultdict(list)
    for r in vers + mk:
        byline[(r["file"], r["line"])].append(r)
    return byline


def build_line_records(anno_dir=None, src_dir=None):
    """从源文 + 标注集重建「行」级记录。

    返回 list of dict：
      {file, line, chars(list[str] 纯汉字流),
       cand(set[int] 候选的**汉字流**下标),
       label(dict[int] 汉字流下标 -> 标点标签)}
    """
    byline = load_records(anno_dir)
    src_dir = src_dir or SRC_DIR
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".txt")
                   and B.FULLTEXT_MARK not in f and f not in B.PROSE_FILES)
    out = []
    for fn in files:
        raw = open(os.path.join(src_dir, fn), encoding="utf-8").read().split("\n")
        for ln in range(1, len(raw) + 1):
            key = (fn, ln)
            if key not in byline:
                continue
            line = raw[ln - 1]

            # --- 候选（格位口径 → 汉字流口径）---
            cands_cell, _info = GT.candidates_text(line)
            s = GT.strip_punct(line)
            cells, _n = GT.cells_of(s)
            cand_han = set()
            for ci in cands_cell:
                hi = GT.to_han_index(cells, ci)
                if hi >= 0:
                    cand_han.add(hi)

            # --- 汉字流 + 标签（**源文推导**）---
            chars, label = source_chars_and_labels(line)
            if not chars:
                continue
            out.append({"file": fn, "line": ln, "chars": chars,
                        "cand": cand_han, "label": label,
                        "anno": annotation_labels(byline[key])})
    return out


def serialize(records, vocab, add_new=True):
    """把行记录拼成 x / y / c 三条数组（行间用 \\n 分隔）。"""
    xs, ys, cs = [], [], []
    for rec in records:
        for i, ch in enumerate(rec["chars"]):
            if add_new and ch not in vocab:
                vocab[ch] = len(vocab)
            xs.append(vocab.get(ch, 0))
            ys.append(rec["label"].get(i, 0))
            cs.append(1 if i in rec["cand"] else 0)
        xs.append(0)          # 换行
        ys.append(0)
        cs.append(0)
    import numpy as np
    return (np.array(xs, dtype=np.int32),
            np.array(ys, dtype=np.int64),
            np.array(cs, dtype=np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_cand_p10"))
    ap.add_argument("--anno-dir", default=None,
                    help="标注集目录（默认 work/lhm_jj_verses；"
                         "1998 排印本标注集用 work/lhm_v98_punct_cands）")
    ap.add_argument("--src-dir", default=None,
                    help="源文目录（默认 晋江版；1998 用 work/lhm_v98_vols）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    recs = build_line_records(args.anno_dir, args.src_dir)
    print("行记录 %d" % len(recs))

    # --- 交叉核对：源文推导 vs 标注累加 ---
    diff_lines = 0
    diff_pos = 0
    for r in recs:
        a = r["anno"]
        b = r["label"]
        if set(a) != set(b) or any(a[k] != b[k] for k in a if k in b):
            diff_lines += 1
            diff_pos += len(set(a) ^ set(b))
    print("交叉核对：源文推导 vs 标注累加 —— 差异行 %d / %d (%.3f%%)，差异位 %d"
          % (diff_lines, len(recs), 100.0 * diff_lines / len(recs), diff_pos))
    print("  （v1 的标签就是标注累加 ⇒ 这 %d 行的 v1 标签是错的，已修）" % diff_lines)

    global HOLDOUT_FILES
    HOLDOUT_FILES = pick_holdout(args.src_dir)
    hold = set(HOLDOUT_FILES)
    tr = [r for r in recs if r["file"] not in hold]
    te = [r for r in recs if r["file"] in hold]
    print("留出卷 %d 个：%s" % (len(HOLDOUT_FILES),
                                ", ".join(HOLDOUT_FILES[:3]) + " …"))
    print("训练行 %d   测试行 %d" % (len(tr), len(te)))
    assert te, "测试集为空 —— 留出卷匹配失败"

    vocab = {"\n": 0}
    xtr, ytr, ctr = serialize(tr, vocab)
    xte, yte, cte = serialize(te, vocab)

    import numpy as np
    np.savez_compressed(os.path.join(args.out, "train.npz"),
                        x=xtr, y=ytr, c=ctr)
    np.savez_compressed(os.path.join(args.out, "test.npz"),
                        x=xte, y=yte, c=cte)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    def stat(tag, x, y, c):
        n_c = int(c.sum())
        n_p = int((y > 0).sum())
        hit = int(((y > 0) & (c == 1)).sum())
        print("\n%s统计：" % tag)
        print("  字符数 %d" % len(x))
        print("  候选位 %d (%.2f%% of 字符)" % (n_c, 100.0 * n_c / len(x)))
        print("  真值标点位 %d (%.2f%%)" % (n_p, 100.0 * n_p / len(x)))
        print("  候选覆盖的真值标点 %d / %d = %.4f%%  ← **候选召回上限**"
              % (hit, n_p, 100.0 * hit / max(1, n_p)))
        print("  候选中的真值占比 %.2f%%  ← **判定头信噪比**"
              % (100.0 * hit / max(1, n_c)))
        print("  标签分布 %s" % {i: int((y == i).sum()) for i in range(5)})
        return hit, n_p, n_c

    hit, n_p, n_c = stat("训练集", xtr, ytr, ctr)
    hit2, n_p2, n_c2 = stat("测试集", xte, yte, cte)

    meta = {
        "version": "v2-source-derived-labels",
        "holdout_files": HOLDOUT_FILES,
        "train_lines": len(tr), "test_lines": len(te),
        "train_chars": int(len(xtr)), "test_chars": int(len(xte)),
        "train_cand": n_c, "train_punct": n_p,
        "cand_recall_train": hit / max(1, n_p),
        "cand_recall_test": hit2 / max(1, n_p2),
        "cand_precision_test": hit2 / max(1, n_c2),
        "anno_crosscheck_diff_lines": diff_lines,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n产物已写入 %s" % args.out)


if __name__ == "__main__":
    main()
