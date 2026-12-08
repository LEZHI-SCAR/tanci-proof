"""端到端验证：在《再生缘》电子本上模拟「去标点 -> 几何断句 -> 重建标点」，
测量标点还原的准确率（F1），以此评估断句引擎的真实水平。

注意：《再生缘》电子本是横排文本，没有真实留白，因此用「标点位置」模拟留白边界，
这等价于「理想几何输入」下的上限表现。
"""
import os, re, sys, json
from collections import Counter
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from breaker4 import PunctModel, VerseTracker

SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"


def main():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    lines = [l.strip() for l in body.split("\n") if l.strip()]
    body = "\n".join(lines)

    pm = PunctModel()
    vt = VerseTracker()
    END_MOODS = set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎")

    # 真实句子与标点
    gold = re.findall(r"([^。！？，、；：\n]{1,30})([。！？，、；：])", body)
    gold = [(re.sub(r"[^一-鿿]", "", s), p) for s, p in gold]
    gold = [(s, p) for s, p in gold if s]
    print("金标准句数", len(gold))

    # 模拟：去掉所有标点，只保留文字流
    stream = "".join(s for s, p in gold)
    print("文字流长度", len(stream))

    # 重建：按「句」为单位处理。理想情况下每句就是一个单元。
    # 这里用句长 + 韵文交替规则重建
    pred = []
    i = 0
    for s, p in gold:
        c = s
        if len(c) == 7:
            # 韵文：交替
            np_ = vt.mark_verse()
        else:
            last = c[-1]
            if last in END_MOODS:
                np_ = "。"
            else:
                sp = pm.stop_p(last); cp = pm.comma_p(last)
                np_ = "。" if sp > cp else "，"
            vt.reset()
        pred.append((c, np_))

    # 评估（只看句末标点）
    def cls(p):
        if p in "。！？":
            return "END"
        if p in "，、；：":
            return "MID"
        return "NONE"

    tp = fp = fn = 0
    exact = 0
    for (gs, gp), (ps, pp) in zip(gold, pred):
        if gp == pp:
            exact += 1
        if cls(gp) == "END" and cls(pp) == "END":
            tp += 1
        elif cls(gp) == "END" and cls(pp) != "END":
            fn += 1
        elif cls(gp) != "END" and cls(pp) == "END":
            fp += 1
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"\n句末标点判定: P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
    print(f"完全一致（含句中标点）: {exact}/{len(gold)} = {exact/len(gold)*100:.1f}%")

    # 错误样例
    print("\n错误样例:")
    k = 0
    for (gs, gp), (ps, pp) in zip(gold, pred):
        if gp != pp and k < 18:
            print(f"   [{gp}] {gs}   ->  [{pp}]")
            k += 1


if __name__ == "__main__":
    main()
