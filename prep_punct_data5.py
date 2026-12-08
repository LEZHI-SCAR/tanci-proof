# -*- coding: utf-8 -*-
"""构建 pdata5：与 pdata3/pdata4/p5 **共用同一份词表**的数据集。

根因回顾（p6 塌缩）：
pdata3 的 vocab 是 {汉字: id}，id 按 Unicode 排序；
pdata4 的 vocab 把 ASCII 标点排在前面，所有汉字 id 整体偏移 ~135。
train_punct_bert 里 `CharEncoder` 用 id 还原字符再 tokenize，
所以**换一份 vocab 就等于换了输入编码**。
p5 在 pdata3 上训练后拿 pdata4 的词表续训 → 模型看到乱序字符 →
边界头学不出任何正类（实测 p6 在 pdata3/pdata4 上 F1 都是 0.0000）。

修复：词表**固定**为 pdata3 的那份；新字符一律追加到尾部，
保证已有 id 完全不变。语料结构沿用 pdata4 的繁体优先采样。

用法：
  python prep_punct_data5.py --out pdata5 --total 6000000 --vocab-from pdata3
"""
import os, sys, re, json, random, argparse, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import prep_punct_data4 as P4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epub-dir", default=os.path.join(BASE, "work", "corpus_epub_all"))
    ap.add_argument("--total", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--out", default=os.path.join(BASE, "pdata5"))
    ap.add_argument("--vocab-from", default="pdata3")
    args = ap.parse_args()

    import opencc
    cc = opencc.OpenCC("s2t")
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---------- 1. 收集语料（与 pdata4 完全一致的口径） ----------
    files = []
    for rel, cls in P4.CLASSIFY.items():
        p = os.path.join(P4.SRC, rel.replace("/", os.sep))
        if os.path.exists(p):
            files.append((p, cls))
    epub_files, n_drop = P4.pick_epub_files(args.epub_dir)
    files.extend(epub_files)
    print("语料文件 %d 本（简繁去冗余 %d 对）" % (len(files), n_drop))

    files = P4.refine_trad_subclass(files, cc)
    pool = P4.collect(files, cc)
    print()
    print("各类语料池:", {k: len(v) for k, v in pool.items()})

    # ---------- 2. 按配额采样（沿用 pdata4） ----------
    chars, labels = P4.sample_to_target(pool, P4.MIX, args.total, rng)
    print()
    print("采样字符 %d" % len(chars))

    # ---------- 3. 固定词表映射 ----------
    vp = os.path.join(BASE, args.vocab_from, "vocab.json")
    base_vocab = json.load(open(vp, encoding="utf-8"))
    fixed = {c: int(i) for c, i in base_vocab.items()}
    next_id = max(fixed.values()) + 1
    print("固定词表（%s）: %d 条，最大 id %d" % (args.vocab_from, len(fixed), next_id - 1))

    new_chars = set()
    for ch in chars:
        if ch not in fixed and ch not in new_chars:
            new_chars.add(ch)
    for i, ch in enumerate(sorted(new_chars)):
        fixed[ch] = next_id + i
    print("新增字符 %d 个 -> 追加到 id %d 起" % (len(new_chars), next_id))
    print("最终词表 %d 条" % len(fixed))

    ids = []
    unk = 0
    for ch in chars:
        i = fixed.get(ch)
        if i is None:
            unk += 1
            i = fixed.get("\n", 0)
        ids.append(int(i))
    if unk:
        print("未知字符 %d 个（映射为 \\n）" % unk)

    # ---------- 4. 切分 & 落盘 ----------
    n = len(ids)
    cut = int(n * 0.9)
    tr_c, tr_l = ids[:cut], labels[:cut]
    te_c, te_l = ids[cut:], labels[cut:]

    import numpy as np
    np.savez_compressed(os.path.join(args.out, "train.npz"),
                        x=np.array(tr_c, dtype=np.int32),
                        y=np.array(tr_l, dtype=np.int8))
    np.savez_compressed(os.path.join(args.out, "test.npz"),
                        x=np.array(te_c, dtype=np.int32),
                        y=np.array(te_l, dtype=np.int8))
    json.dump(fixed, open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    json.dump(dict(total=n, train=len(tr_c), test=len(te_c),
                   vocab=len(fixed), vocab_from=args.vocab_from,
                   new_chars=len(new_chars), mix=P4.MIX, drop_pairs=n_drop),
              open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    c = collections.Counter(labels)
    tot = max(1, sum(c.values()))
    print()
    print("样本 %d (train %d / test %d)  词表 %d"
          % (n, len(tr_c), len(te_c), len(fixed)))
    print("标签分布:", "  ".join("%s=%.2f%%" % (P4.LABELS[i], 100.0 * c.get(i, 0) / tot)
                                  for i in range(len(P4.LABELS))))
    print("已写:", args.out)


if __name__ == "__main__":
    main()
