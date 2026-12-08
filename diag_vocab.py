# -*- coding: utf-8 -*-
"""诊断 p6 塌缩：检查 CharEncoder 的 id 语义是否跨数据集一致。

关键疑点：
- train_punct_bert 用 `enc = CharEncoder(vocab)` 把 dataset 的 id 还原成字符
- 然后 `tokenizer.tokenize(ch)` 做子词切分
- 若 CharEncoder 还原出的字符与 p5 训练时一致，模型输入分布应相同

要验证的：
1. pdata3 与 pdata4 的 vocab.json 中，同一 id 是否对应同一字符
2. 若不一致 -> 续训时输入分布错乱 -> 塌缩
3. 另外检查标签分布是否与 pdata3 一致（pdata4 NONE 87.7% vs pdata3 84.9%）
"""
import os, json, sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import train_punct_bert as T


def load_vocab(d):
    v = json.load(open(os.path.join(BASE, d, "vocab.json"), encoding="utf-8"))
    return v


def main():
    v3 = load_vocab("pdata3")
    v4 = load_vocab("pdata4")
    print("pdata3 vocab %d 条, pdata4 vocab %d 条" % (len(v3), len(v4)))

    # vocab 结构？
    k0 = list(v3.items())[:3]
    print("pdata3 vocab 前3项:", k0)

    # CharEncoder 的结构
    import inspect
    print()
    print("CharEncoder 源码:")
    print(inspect.getsource(T.CharEncoder))

    # 若 vocab 是 {char: id}，则直接比较 id->char 映射
    def id2char(v):
        if isinstance(v, dict):
            if all(isinstance(k, int) for k in list(v)[:5]):
                return {int(k): c for k, c in v.items()}
            return {int(i): c for c, i in v.items()}
        return None

    m3, m4 = id2char(v3), id2char(v4)
    if m3 and m4:
        common = set(m3) & set(m4)
        diff = [i for i in common if m3[i] != m4[i]]
        print()
        print("共同 id 数 %d, 其中**字符不同**的 %d 个" % (len(common), len(diff)))
        for i in sorted(diff)[:15]:
            print("  id %5d: pdata3=%r  pdata4=%r" % (i, m3[i], m4[i]))

        # 交集字符是否 id 一致
        byc3, byc4 = {}, {}
        for i, c in m3.items():
            byc3.setdefault(c, i)
        for i, c in m4.items():
            byc4.setdefault(c, i)
        shared = set(byc3) & set(byc4)
        idmismatch = [c for c in shared if byc3[c] != byc4[c]]
        print()
        print("共同字符 %d 个, 其中 id 不同的 %d 个" % (len(shared), len(idmismatch)))
        for c in sorted(idmismatch)[:15]:
            print("  %r: pdata3 id=%d  pdata4 id=%d"
                  % (c, byc3[c], byc4[c]))


if __name__ == "__main__":
    main()
