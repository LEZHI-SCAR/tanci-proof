"""客观评估纠错器：注入噪声 → 测恢复率 / 误改率。

噪声类型（模拟 OCR 真实错误）：
  T1 形近替换（同部首近形字）
  T2 同音替换
  T3 删除一字（漏识）
  T4 相邻字交换
  T5 重复一字
"""
import json, random, sys, os, time
from collections import Counter

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from corrector import CorrectorV2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sent = json.load(open(os.path.join(BASE, "ft_sent.json"), encoding="utf-8"))
random.seed(42)
sample = random.sample(sent, 300)
sample = [s for s in sample if 12 <= len(s) <= 40][:300]

# 噪声字典
pinyin_map = json.load(open(os.path.join(BASE, "pinyin_map.json"), encoding="utf-8"))
shape = json.load(open(os.path.join(BASE, "shape_cands.json"), encoding="utf-8"))


def make_noise(text, rng):
    chars = list(text)
    kind = rng.choice(["T1", "T2", "T3", "T4", "T5"])
    idxs = [i for i, c in enumerate(chars) if c.strip()]
    if not idxs:
        return text, None, kind
    i = rng.choice(idxs)
    ch = chars[i]
    if kind == "T1":
        cands = [c for c in shape.get(ch, []) if c in pinyin_map]
        if not cands:
            return text, None, kind
        chars[i] = rng.choice(cands[:12])
    elif kind == "T2":
        cands = [c for c in pinyin_map.get("".join([]), [])]
        return text, None, kind
    elif kind == "T3":
        del chars[i]
    elif kind == "T4":
        if i + 1 < len(chars):
            chars[i], chars[i+1] = chars[i+1], chars[i]
        else:
            return text, None, kind
    elif kind == "T5":
        chars.insert(i, ch)
    return "".join(chars), (i, ch), kind


def evaluate(corr, trials=1):
    rng = random.Random(11)
    tot = 0
    fixed = 0
    broken = 0
    clean_broken = 0
    clean_tot = 0
    detail = Counter()
    for s in sample:
        noisy, pos, kind = make_noise(s, rng)
        if noisy == s:
            continue
        out, changes = corr.correct_line(noisy)
        tot += 1
        # 判定：噪声点是否被改回
        if pos is not None:
            i, orig = pos
            # 找该位置的改动
            changed_at = [c for c in changes if c[0] == i]
            if changed_at:
                if out[i] == orig:
                    fixed += 1
                    detail[kind + "_fixed"] += 1
                else:
                    broken += 1
                    detail[kind + "_wrong"] += 1
            else:
                detail[kind + "_miss"] += 1
        # 误改：非噪声位置的改动
        if changes:
            extra = len(changes) - (1 if pos is not None and any(c[0] == pos for c in changes) else 0)
            if extra > 0:
                clean_broken += extra
    return tot, fixed, broken, clean_broken, detail


if __name__ == "__main__":
    corr = CorrectorV2()
    t0 = time.time()
    tot, fixed, broken, extra, detail = evaluate(corr)
    print(f"样本 {tot} 句，耗时 {time.time()-t0:.1f}s")
    print(f"成功修复: {fixed} ({fixed/max(1,tot)*100:.1f}%)")
    print(f"改错(改了但更错): {broken} ({broken/max(1,tot)*100:.1f}%)")
    print(f"额外误改字数: {extra}")
    print("明细:", dict(detail))
