"""在真实 OCR 页面上测试纠错效果（简体空间），对比人工真值。"""
import json, os, sys, re
from opencc import OpenCC
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from charlm import CharLM

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
cc = OpenCC("t2s")
lm = CharLM()
cand = json.load(open(os.path.join(BASE, "cand_wide.json"), encoding="utf-8"))

def correct_line(t, thresh=1.5, report=None):
    """对一行做贪心纠错：逐位尝试候选，双向上下文打分，取显著更优者。"""
    t = list(t)
    for i in range(len(t)):
        ch = t[i]
        if ch not in cand:
            continue
        c2 = "".join(t[i-2:i]) if i >= 2 else ""
        c1 = t[i-1] if i >= 1 else ""
        n1 = t[i+1] if i+1 < len(t) else ""
        n2 = t[i+2] if i+2 < len(t) else ""
        base = lm.score_ctx(c2, c1, ch, n1, n2)
        best = None
        for cch, srcs in cand[ch]:
            sc = lm.score_ctx(c2, c1, cch, n1, n2)
            if best is None or sc > best[1]:
                best = (cch, sc, srcs)
        if best and best[1] > base + thresh:
            if report is not None:
                report.append((ch, best[0], round(base, 2), round(best[1], 2), best[2]))
            t[i] = best[0]
    return "".join(t)

if __name__ == "__main__":
    # 真值对照：原图 p0051 清晰可读的句子（简体空间）
    truth = [
        ("这文家其人年少即登瀛连三元点翰林", "这文家其人年少即登瀛连三元点翰林"),
        ("不知他楚家所蓄甚心机", "不知他楚家所蓄甚心机"),
        ("双亲焦躁发威", "双亲焦躁发威"),
        ("步小姐一向传闻美更贤", "步小姐一向传闻美更贤"),
    ]
    for src, gt in truth:
        s = cc.convert(src)
        g = cc.convert(gt)
        rep = []
        out = correct_line(s, report=rep)
        print("OCR :", s)
        print("真值:", g)
        print("纠错:", out)
        print("改动:", rep if rep else "无")
        print("---")
