"""弹词断句引擎 v4 —— 基于几何留白 + 韵文体例。

核心思想（全部有实证依据）：
  A. 原书靠**字间留白**断句（大空隙），空隙位置 = 句界
  B. 弹词以**七言韵文**为主（再生缘 80.8% 句为 7 字），韵文每两句一韵
  C. 韵文标点严格「，。」交替（再生缘 94%）
  D. 散文段落句末用「。」，句中用「，」

流程：
  1. 对每栏条带做墨迹投影 -> 墨迹段（字簇）
  2. 间隙双峰阈值切分 -> 留白句读单元（几何给出的硬边界）
  3. 把 OCR 文本按几何单元切分（DP 对齐）
  4. 判定每个单元是「韵文七言」还是「散文」
  5. 韵文按「，。」交替加标点；散文用《再生缘》学到的句末字/句首字分布
"""
import os, sys, json, re, math
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


class PunctModel:
    """从《再生缘》学到的标点先验。"""

    def __init__(self):
        d = json.load(open(os.path.join(BASE, "punct_model.json"), encoding="utf-8"))
        self.before_punct = {k: Counter(v) for k, v in d["before_punct"].items()}
        self.end_chars = Counter(d["end_chars"])
        self.q_before = Counter(d["q_before"])
        self.ex_before = Counter(d["ex_before"])
        self.total_end = sum(self.end_chars.values()) or 1
        self.total_p = {k: sum(v.values()) or 1 for k, v in self.before_punct.items()}
        # 「道/曰/說/云」后常用「：」
        self.colon_trig = set("道曰说云聲语謂")

    def stop_p(self, ch):
        """该字作句末的概率（相对基线）。"""
        if not ch:
            return 0.0
        c = self.end_chars.get(ch, 0)
        p = (c + 1.0) / (self.total_end + 1500.0)
        return math.log(p / 0.02)

    def comma_p(self, ch):
        if not ch:
            return 0.0
        c = self.before_punct.get("，", Counter()).get(ch, 0)
        p = (c + 1.0) / (self.total_p.get("，", 1) + 2000.0)
        return math.log(p / 0.02)

    def question(self, ch):
        c = self.q_before.get(ch, 0)
        return (c + 1.0) / (sum(self.q_before.values()) + 800.0)

    def exclaim(self, ch):
        c = self.ex_before.get(ch, 0)
        return (c + 1.0) / (sum(self.ex_before.values()) + 800.0)


class VerseTracker:
    """跟踪韵文状态：七言句交替「，」「。」。

    遇到七言单元：按 verse_turn 交替输出标点。
    遇到非七言单元：视为散文，句末「。」，并重置韵文计数。
    """

    def __init__(self):
        self.turn = 0   # 0 -> 下一句用「，」；1 -> 用「。」

    def reset(self):
        self.turn = 0

    def mark_verse(self):
        p = "，" if self.turn == 0 else "。"
        self.turn ^= 1
        return p


class BreakerV4:
    """几何断句 + 标点生成。"""

    # 不能作句首的字（虚词）
    NO_START = set("的了着過地在與和把被就都很也不之其所而及將却又乃於")
    # 常见句末语气字
    END_MOODS = set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎")

    def __init__(self):
        self.pm = PunctModel()
        self.vt = VerseTracker()

    # ---------- 几何单元 ----------
    @staticmethod
    def ink_runs(prof):
        runs = []
        inrun = False
        for i, v in enumerate(prof):
            if v > 0 and not inrun:
                s = i; inrun = True
            elif v == 0 and inrun:
                runs.append((s, i)); inrun = False
        if inrun:
            runs.append((s, len(prof)))
        return runs

    @staticmethod
    def bimodal_threshold(gaps, min_gap=10):
        g = np.array([x for x in gaps if x > 0], dtype=float)
        if len(g) < 4:
            return max(min_gap, float(np.median(g)) * 2.0 if len(g) else min_gap)
        small = g[g <= np.percentile(g, 60)]
        large = g[g > np.percentile(g, 60)]
        s_med = float(np.median(small)); l_med = float(np.median(large))
        thr = (s_med + l_med) / 2
        if l_med < s_med * 1.6:
            thr = s_med * 2.2
        return max(min_gap, thr)

    def geometric_units(self, prof):
        """返回 [(start_run, end_run)] 几何句读单元。"""
        runs = self.ink_runs(prof)
        if len(runs) < 2:
            return runs, [(0, len(runs))]
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        thr = self.bimodal_threshold(gaps)
        units = []
        st = 0
        for i, g in enumerate(gaps):
            if g >= thr:
                units.append((st, i + 1))
                st = i + 1
        units.append((st, len(runs)))
        return runs, units

    @staticmethod
    def align_text_to_units(text, units, n_runs):
        """把 OCR 文本分配到几何单元。
        策略：字符数按各单元的「墨迹段占比」分配，最后一个单元兜底。
        """
        chars = [c for c in text if not c.isspace()]
        if not units:
            return []
        sizes = [b - a for a, b in units]
        tot = sum(sizes)
        out = []
        pos = 0
        for i, (a, b) in enumerate(units):
            if i == len(units) - 1:
                seg = chars[pos:]
            else:
                cnt = max(1, int(round(len(chars) * sizes[i] / tot)))
                seg = chars[pos:pos + cnt]
                pos += cnt
            out.append("".join(seg))
        return out

    # ---------- 标点生成 ----------
    def punct_for_unit(self, seg, is_verse, prev_last):
        """为一个句读单元决定末尾标点。"""
        if not seg:
            return "。", False
        last = seg[-1]
        # 问句 / 叹句
        if self.pm.question(last) > 0.012 and last in "麼吗么否何豈豈":
            return "？", is_verse
        if self.pm.exclaim(last) > 0.012 and last in "呀啊哉哉哎唉哼咳":
            return "！", is_verse
        if is_verse:
            return self.vt.mark_verse(), True
        # 散文：看末字是否像句末
        if last in self.END_MOODS:
            return "。", False
        sp = self.pm.stop_p(last)
        cp = self.pm.comma_p(last)
        if sp > cp:
            return "。", False
        return "，", False


def demo():
    from breaker import Breaker as OldBreaker
    print("（对比用）旧引擎不可用则忽略")


if __name__ == "__main__":
    demo()
