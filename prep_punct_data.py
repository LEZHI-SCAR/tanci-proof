# -*- coding: utf-8 -*-
"""标点恢复数据集准备（字符级序列标注）。

形式化：
  输入 token 流 = 汉字序列（去掉所有标点），换行保留为特殊 token
  标签        = 每个 token 之后应接的标点类别 {NONE, ，, 。, ？, ！}
                只有在「句末位置」是非 NONE

训练语料的句界来自原文标点；推理时句界来自《笔生花》影印本的几何留白
（原书圈点），模型只需在句界上选标点类型。

输出 pdata/{train,test}.npz : x=int32 token id, y=int8 label id
     pdata/vocab.json       : token -> id（确定性构造）
"""
import os, re, json
import numpy as np
import opencc

SRC = r"D:\文稿夹\新书"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\pdata"
os.makedirs(OUT, exist_ok=True)

LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {l: i for i, l in enumerate(LABELS)}

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_SPLIT = re.compile(r"([^。！？，、；：\n]{1,150})([。！？，、；：])")
RE_META = re.compile(r"^(创建时间|修改时间|文件名|来源|作者|书名)\s*[:：]")


def norm_text(s):
    s = s.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for l in (x.rstrip() for x in s.split("\n")):
        if RE_META.match(l.strip()):
            continue
        out.append(l)
    return "\n".join(out)


def encode(s):
    """-> (tokens, labels)。label 挂在句末 token 上。"""
    toks, labs = [], []
    for m in RE_SPLIT.finditer(s):
        body, mark = m.group(1), m.group(2)
        for pi, part in enumerate(body.split("\n")):
            if pi > 0:
                toks.append("\n"); labs.append(0)
            for c in part:
                if RE_HAN.match(c):
                    toks.append(c); labs.append(0)
        if toks and mark in L2I:
            labs[-1] = L2I[mark]
    return toks, labs


TRAIN = [
    "女仙外史.txt",
    "镜花缘.txt",
    "续金瓶梅-丁耀亢.txt",
    "金瓶梅-兰陵笑笑生 崇祯本.txt",
    "金瓶梅词话-兰陵笑笑生 万历本.txt",
    "红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt",
    "西厢记-牡丹亭-长生殿-桃花扇.txt",
    "归莲梦.txt",
    "帝范.txt",
    "帝鉴图说.txt",
    "臣轨.txt",
]
# 注意：`0198、再生缘.txt` 与留出测试的《再生缘-陈端生.txt》**是同一本书**
# （实测 A 文件 93.4% 的片段出现在 B 中），放入训练集会造成数据泄漏，
# 使留出评估数字虚高。此处刻意排除。
TEST = ["再生缘-陈端生.txt"]


def main():
    cc = opencc.OpenCC("s2t")

    raw = {}
    for tag, files in (("train", TRAIN), ("test", TEST)):
        X, Y = [], []
        for rel in files:
            p = os.path.join(SRC, rel.replace("/", os.sep))
            if not os.path.exists(p):
                print("!! 缺失", rel); continue
            s = cc.convert(norm_text(open(p, encoding="utf-8", errors="ignore").read()))
            t, l = encode(s)
            X.extend(t); Y.extend(l)
            nb = sum(1 for v in l if v > 0)
            print("  %-44s tok=%7d 句界=%6d (%.1f%%)"
                  % (rel[:42], len(t), nb, nb / max(1, len(t)) * 100))
        raw[tag] = (X, Y)
        print("%s -> %d tokens, %d 句界\n" % (tag, len(X), int((np.array(Y) > 0).sum())))

    # ---------- 确定性词表（训练集字符全集） ----------
    chars = set(raw["train"][0]) | {"\n"}
    vocab = {"\n": 0}
    for c in sorted(chars):
        if c != "\n":
            vocab[c] = len(vocab)
    json.dump(vocab, open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=True)

    for tag in ("train", "test"):
        X, Y = raw[tag]
        xa = np.array([vocab.get(c, 0) for c in X], dtype=np.int32)
        ya = np.array(Y, dtype=np.int8)
        np.savez_compressed(os.path.join(OUT, "%s.npz" % tag), x=xa, y=ya)
    print("词表 %d" % len(vocab))


if __name__ == "__main__":
    main()
