"""长单元的候选切分：用标点模型选择最佳解释。

问题
----
弹词页面里，韵文（七言句）常常连排占满一列，列内**没有留白**，
于是几何断句只能切出一整段（14/21/28 字）。
而散文说白也可能恰好是 7 的倍数，不能只看长度就切。

做法
----
对长度 >= 14 且为 7 的倍数的单元，生成两种候选：
  A) 不切，整段作为一个单元
  B) 按 7 字切成 k 句
用「标点模型对每个 7 字句末字的置信度」在两者间做选择。

标点分配的修正（v2）
--------------------
旧版用硬编码「，。」交替，这是错的：
  * 真实弹词韵文的句读并非严格交替
  * 《再生缘》（弹词标兵）实测标点分布：
        ，56.7%  。36.9%  ？2.5%  ！2.0%  ：1.1%  ；0.7%
    即**句号应占约 37%**，而交替规则只能给出 50% 且位置随机

新做法：把切分后的 7 字句**逐句送入标点模型**，取模型给每个末字的
标点概率，取最大者。若模型不可用，退化为「按统计基线分配」：
    每个 7 字句末字若出现在句末高频字表 -> 「。」
    否则 -> 「，」
这样句号占比自然趋近 37%。
"""
import numpy as np

# 标点候选及先验（来自《再生缘》+ 白话语料的混合分布）
PUNCT_PRIOR = {"，": 0.55, "。": 0.36, "？": 0.03, "！": 0.02, "：": 0.01, "；": 0.01}


def split7(text):
    """按 7 字切，返回列表；不能整除时返回 None。"""
    n = len(text)
    if n < 14 or n % 7 != 0:
        return None
    return [text[i:i + 7] for i in range(0, n, 7)]


def refine_long_units(units, predictor, page_text_len=None):
    """units: [(文本, 标点)]。就地改进长单元，返回新的 units 列表。"""
    if predictor is None or not predictor.ok:
        return units
    stats = predictor.stats
    end_c = stats["end"]
    mid_c = stats["mid"]
    end_tot = max(1, stats["end_tot"])
    mid_tot = max(1, stats["mid_tot"])

    def verse_score(s):
        """该字作为韵脚（句末）的似然比。"""
        fe = end_c.get(s[-1], 0)
        fm = mid_c.get(s[-1], 0)
        p_end = (fe + 1) / (end_tot + 2)
        p_mid = (fm + 1) / (mid_tot + 2)
        return p_end / (p_mid + 1e-9)

    # 句末高频字表：用于无模型时的退化分配
    end_chars = {c for c, n in end_c.items() if n >= max(3, end_tot * 0.002)}

    def fallback_punct(ch):
        return "。" if ch in end_chars else "，"

    # 若模型支持逐字打分，优先用它
    scorer = getattr(predictor, "score_punct", None)

    out = []
    for idx, (t, p) in enumerate(units):
        segs = split7(t)
        if segs is None:
            out.append((t, p))
            continue
        scores = [verse_score(s) for s in segs]
        good = sum(1 for s in scores if s > 1.0)
        if good >= max(1, len(segs) - 1):
            # 韵文句：逐句决定标点
            if scorer is not None:
                for s in segs:
                    out.append((s, scorer(s)))
            else:
                for s in segs:
                    out.append((s, fallback_punct(s[-1])))
        else:
            out.append((t, p))
    return out
