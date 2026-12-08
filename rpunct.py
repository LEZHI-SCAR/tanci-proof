"""标点预测器 v8：段相位 + 末字统计 + 触发字（可留出评估的确定性方法）。

体例认识（读《再生缘》原文 + 统计确认）：
  弹词正文由两类七言构成：
    (a) 押韵韵文：段内句读「。」「，」交替，**以句号起**
    (b) 七言绝句：段内句读「，」「，」「，」「。」**以逗号起**
  因此「段起始相位」必须预测，不能一律假定句号起。

  《再生缘》连续七字段的段内标点模式实测：
    「。」起 7813 段 / 「，」起 4946 段 / 「？」起 545 段
    段内模式以「。」「，」交替为主（占了 90%+）

预测依据：
  1. 段起始相位：用**段首句末字**在语料中的句末倾向判定
     （末字常作句末 -> 该段以句号起，反之以逗号起）
  2. 段内：交替推进（句号起 -> 偶数位句号；逗号起 -> 偶数位逗号）
  3. 非韵文段：纯末字统计 + 触发字规则
"""
import math


class RulePredictor:
    LABELS = ["，", "。", "？", "！"]

    def __init__(self, stats=None):
        self.ok = bool(stats)
        self.stats = stats or {}
        self.end_c = self.stats.get("end", {})
        self.mid_c = self.stats.get("mid", {})
        self.freq_c = self.stats.get("freq", {})
        self.end_tot = max(1, self.stats.get("end_tot", 1))
        self.mid_tot = max(1, self.stats.get("mid_tot", 1))
        self.nostart = self.stats.get("nostart", set())
        self.qtail = set("麼吗么否何豈岂耶")
        self.extail = set("呀啊哉哎唉哼咳哦唷吓唄")

    def _p_end(self, ch):
        fe = self.end_c.get(ch, 0); fm = self.mid_c.get(ch, 0)
        return (fe + 1) / (fe + fm + 2)

    def _is_q(self, text):
        last = text[-1]
        if last in self.qtail:
            return "？"
        if last in self.extail:
            return "！"
        return None

    def _verse_segments(self, units):
        """返回 [(start, end)] 连续七言段的列表。"""
        segs = []
        i = 0; n = len(units)
        while i < n:
            if len(units[i][0]) == 7:
                j = i
                while j < n and len(units[j][0]) == 7:
                    j += 1
                if j - i >= 2:
                    segs.append((i, j))
                i = j
            else:
                i += 1
        return segs

    def _start_phase(self, first_text, prev_text):
        """判断该韵文段的起始相位：'。' 还是 '，'。

        依据：段首句末字在语料中作句末的倾向。
        """
        last = first_text[-1]
        pe = self._p_end(last)
        # 阈值由语料统计标定：末字句末倾向高 -> 句号起
        if pe >= 0.55:
            return "。"
        if pe <= 0.35:
            return "，"
        # 中间地带：看前一单元（若是韵文段的延续则更可能是同相位）
        if prev_text and len(prev_text) == 7:
            return "。"     # 延续同一段则保持句号起
        return "，"

    def predict_all(self, units):
        if not units:
            return []
        n = len(units)
        labels = ["，"] * n

        # ---- 韵文段：先定相位，再交替 ----
        segs = self._verse_segments(units)
        in_seg = {}
        for (a, b) in segs:
            prev_text = units[a - 1][0] if a > 0 else ""
            phase = self._start_phase(units[a][0], prev_text)
            for k in range(a, b):
                pos = k - a
                want = phase if pos % 2 == 0 else ("，" if phase == "。" else "。")
                t = units[k][0]
                q = self._is_q(t)
                labels[k] = q if q else want
                in_seg[k] = True

        # ---- 非韵文段：末字统计 ----
        for i, (text, _) in enumerate(units):
            if i in in_seg:
                continue
            q = self._is_q(text)
            if q:
                labels[i] = q
                continue
            pe = self._p_end(text[-1])
            if pe >= 0.62:
                labels[i] = "。"
            elif pe <= 0.30:
                labels[i] = "，"
            else:
                labels[i] = "。" if pe >= 0.45 else "，"

        # ---- 上下文微调：段首句倾向逗号起 ----
        for i, (text, _) in enumerate(units):
            if i in in_seg or len(text) == 7:
                continue
            prev_lab = labels[i - 1] if i > 0 else ""
            pe = self._p_end(text[-1])
            if prev_lab == "。" and pe < 0.45:
                labels[i] = "，"
            elif prev_lab == "，" and pe > 0.72 and len(text) >= 12:
                labels[i] = "。"

        return [(units[i][0], labels[i]) for i in range(n)]
