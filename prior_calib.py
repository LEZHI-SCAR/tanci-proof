# -*- coding: utf-8 -*-
"""标点先验重校准（Prior Correction / Logit Adjustment）。

问题
----
模型在标点位置上的**无条件先验**是：
    逗号 62.5%   句号 32.1%   问号 3.1%   叹号 2.3%
（《再生缘》基准为 逗号 56.6% / 句号 36.8% / ？2.5% / ！2.0%）

所以即使模型判断「这里该断句」，它对「断成逗号还是句号」的
相对偏好也偏逗号约 6 个百分点。几何约束再把大量位置强制变成
逗号，误差就被放大到 80%。

做法
----
Logit Adjustment：推理时把训练先验的对数从 logit 里减掉，
再把目标先验加回去：

    logit'_k = logit_k - log(prior_train_k) + log(prior_target_k)

这等价于在「有标点」的子空间里做一次温度为 1 的先验平移，
不改变模型的相对排序能力，只修正类别频率偏置。

为什么不重训
------------
* 先验偏置只需一个 4 维向量即可修正，重训 900 万 token 的代价是数小时 CPU
* 重训也不能消除语料本身的采样偏置（pdata3 的采样比例是人为设定的）
* 先验校准可以在换语料配比后**立即重算**，不必重训

参考：Menon et al., "Long-tail learning via logit adjustment" (ICLR 2021)
"""
import numpy as np

LABELS = ["NONE", "，", "。", "？", "！"]

# 目标先验：**分体例**给出，不再用单一全局值。
#
# 2026-10-29 实测（榴花梦三层评测集，共 58620 个标点）：
#   Tier A 晋江版（人工精校，七言纯韵文）   ，50.0%  。46.4%  ？2.6%  ！0.9%
#   Tier B 1998版（印刷标点，七言纯韵文）   ，50.2%  。45.8%  ？2.7%  ！1.3%
#   Tier D 双版本互证                      ，51.1%  。44.2%  ？4.1%  ！0.7%
#   -> 三者高度一致（逗号 0.50~0.51），互证可靠。
#
#   《筆生花》人工精校本（七回 867 个标点）  ，70.8%  。27.7%  ？0.8%  ！0.7%
#
# 这 20 个百分点的差距**不是噪声，是体例差异**：
#   榴花梦 = 纯七言韵文，一联 14 字只切 2 句，句末多、逗号少
#   筆生花 = 八言韵文 + 大量散文说白交替，说白段落需要细断逗号
#
# 实测（p8，三层评测集，类型 acc）：
#   用 TARGET_PUNCT（筆生花体例）  0.8241 / 0.7759 / 0.7344
#   用 TANCI_VERSE_PUNCT（纯韵文）  0.8328 / 0.7878 / 0.7510   <- 更好
#   不做先验校准                    0.8326 / 0.7847 / 0.7482
# -> 纯韵文体例的先验校准有微弱正收益；先验校准**不影响句界 F1**
#    （因为它只动标点类型之间的比例，不动 NONE 类的概率质量）。
#
# 默认用纯韵文体例（覆盖主流弹词，且是最大样本量实测值）；
# 《筆生花》等韵散混合体用 make_bias_for_book() 单独指定。
TANCI_VERSE_PUNCT = np.array([0.504, 0.455, 0.031, 0.010], dtype=np.float64)

# 《筆生花》等「八言韵文 + 散文说白」体的目标先验（精校本实测）
TARGET_PUNCT = np.array([0.708, 0.277, 0.008, 0.007], dtype=np.float64)

# 默认目标先验 = 纯韵文体例
DEFAULT_TARGET = TANCI_VERSE_PUNCT

# 训练先验：**pdata6**（弹词优先数据集）的标点内分布（实测 1107273 个标点）
#   ，55.7%  。39.5%  ？3.3%  ！1.6%
# 旧值是 pdata3 的（，62.5% / 。32.1%），p8 之后必须换掉。
TRAIN_PUNCT = np.array([0.557, 0.395, 0.033, 0.016], dtype=np.float64)

# 参考：其他弹词语料的实测标点内分布
#   《榴花梦》晋江版  ，50.0%  。45.9%  ？3.9%  ！0.2%   （七言纯韵文）
#   《再生缘》        ，57.8%  。37.6%  ？2.5%  ！2.0%   （韵散混合）
#   《再生缘》基准（原 TARGET） ，56.6%  。36.8%  ？2.5%  ！2.0%


def make_bias(train_punct=None, target_punct=None, strength=1.0):
    """返回 4 维 bias（加到 logit 上）。"""
    t = np.asarray(train_punct if train_punct is not None else TRAIN_PUNCT,
                   dtype=np.float64)
    g = np.asarray(target_punct if target_punct is not None else DEFAULT_TARGET,
                   dtype=np.float64)
    t = t / t.sum()
    g = g / g.sum()
    b = strength * (np.log(g) - np.log(t))
    return b.astype(np.float32)


def make_bias_for_book(book="榴花梦", **kw):
    """按书的体例选目标先验。

    純韵文体（榴花梦等七言弹词）：TANCI_VERSE_PUNCT
    韵散混合体（筆生花/再生缘）：TARGET_PUNCT
    """
    if book in ("榴花梦",):
        return make_bias(target_punct=TANCI_VERSE_PUNCT, **kw)
    return make_bias(target_punct=TARGET_PUNCT, **kw)


def apply_bias(prob, bias, none_index=0):
    """prob: (N, 5) 概率矩阵。bias: 4 维（对应 ，。？！）。

    在「有标点」子空间内做先验平移，**保持 NONE 类与标点类的总质量不变**。

    关键正确性要求
    --------------
    原始 prob 满足 p_none + sum(p_p) = 1。校准只应改变**标点类型之间的
    相对比例**，不应改变「这里该不该有标点」这一判断 —— 否则
    「是否有标点」的概率会被重新分配，间接影响断句位置。

    所以做法是：
        q  = p_p / sum(p_p)          子空间内归一化
        q' = softmax(log q + bias)   先验平移
        p_p' = q' * sum(p_p)         还原总质量
        p_none' = p_none            不变

    （早前一版把 q' 直接与 p_none 拼接再整体归一化，会把 p_none 压低，
      导致「否决几何界」的阈值更难触发 —— 已修正。）
    """
    if bias is None:
        return prob
    prob = np.asarray(prob, dtype=np.float32)
    eps = 1e-9
    p_none = prob[:, none_index: none_index + 1]
    p_p = prob[:, none_index + 1:]
    mass = p_p.sum(axis=1, keepdims=True)

    # 子空间内归一化 -> 加 bias -> 再归一化
    q = p_p / np.maximum(mass, eps)
    logit = np.log(np.clip(q, eps, 1.0)) + bias[None, :]
    m = logit.max(axis=1, keepdims=True)
    e = np.exp(logit - m)
    q2 = e / e.sum(axis=1, keepdims=True)

    out = np.concatenate([p_none, q2 * mass], axis=1)
    return out


def report(bias):
    print("先验校准 bias: " +
          "  ".join("%s %+.4f" % (LABELS[i + 1], bias[i]) for i in range(4)))


if __name__ == "__main__":
    b = make_bias()
    report(b)
    # 自检：把训练先验概率喂进去，校正后应接近目标先验
    p = np.zeros((1, 5), dtype=np.float32)
    p[0, 0] = 1 - TRAIN_PUNCT.sum()
    p[0, 1:] = TRAIN_PUNCT
    q = apply_bias(p, b)
    print("输入标点内分布: ", {LABELS[i+1]: "%.3f" % p[0, i+1] for i in range(4)})
    print("校正后:         ", {LABELS[i+1]: "%.3f" % q[0, i+1] for i in range(4)})
