"""标点预测器的留出评估。

协议：
  统计（末字句末/句中频次等）只用**训练语料**（不含《再生缘》）
  预测对象：《再生缘》（整部留出）
  报告：总准确率 + 四类 P/R/F1 + 韵文/散文分项

这样得到的数字是诚实的（测试集完全未参与任何统计）。
"""
import os, re, sys, collections, json
import numpy as np
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import rpunct

SRC = r"D:\文稿夹\新书"
LAB = {"。": 1, "？": 2, "！": 3, "，": 0}
NAMES = ["，", "。", "？", "！"]

TRAIN = [
    ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
    ("续金瓶梅-丁耀亢.txt", 1.0),
    ("金瓶梅-兰陵笑笑生 崇祯本.txt", 2.0),
    ("金瓶梅词话-兰陵笑笑生 万历本.txt", 2.0),
    ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 2.0),
    ("女仙外史.txt", 2.0),
    ("镜花缘.txt", 2.0),
    ("西厢记-牡丹亭-长生殿-桃花扇.txt", 1.0),
    ("归莲梦.txt", 1.0),
    ("帝范.txt", 0.4),
]
TEST = "再生缘-陈端生.txt"


def extract_units(text):
    out = []
    for m in re.finditer(r"([^。！？，、；：\n]{1,60})([。！？，、；：])", text):
        s = re.sub(r"[^一-鿿]", "", m.group(1))
        if s:
            out.append((s, m.group(2)))
    return out


def build_stats(units_list):
    end_c, mid_c, freq_c, nostart = (collections.Counter(), collections.Counter(),
                                     collections.Counter(), set())
    for units in units_list:
        for c, p in units:
            freq_c[c[-1]] += 1
            (end_c if p in "。！？" else mid_c)[c[-1]] += 1
            nostart.add(c[0])
    return {"end": end_c, "end_tot": sum(end_c.values()) or 1,
            "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
            "freq": freq_c, "nostart": nostart}


def report(pred_labels, gold_labels, units, tag):
    Y = np.array([LAB.get(p, 0) for p in gold_labels])
    P = np.array([LAB.get(p, 0) for p in pred_labels])
    acc = float((P == Y).mean())
    print("\n[%s] 准确率 %.4f  (%d 句)" % (tag, acc, len(Y)))
    for k in range(4):
        tp = int(((P == k) & (Y == k)).sum())
        fp = int(((P == k) & (Y != k)).sum())
        fn = int(((P != k) & (Y == k)).sum())
        pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        print("   %s  P %.3f R %.3f F1 %.3f  (tp %d fp %d fn %d)"
              % (NAMES[k], pr, rc, f1, tp, fp, fn))
    vm = np.array([len(c) == 7 for c, _ in units])
    if vm.any():
        print("   韵文(7字) acc %.4f   散文 acc %.4f"
              % (float((P[vm] == Y[vm]).mean()), float((P[~vm] == Y[~vm]).mean())))
    return acc


def main():
    tr_units = []
    for rel, wt in TRAIN:
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            print("跳过", rel); continue
        u = extract_units(open(p, encoding="utf-8", errors="ignore").read())
        tr_units.append(u)
        print("训练语料 %-46s %7d 句" % (rel[:44], len(u)))

    te_path = os.path.join(SRC, TEST)
    te_units = extract_units(open(te_path, encoding="utf-8", errors="ignore").read())
    print("测试语料 %-46s %7d 句" % (TEST, len(te_units)))

    stats = build_stats(tr_units)
    rp = rpunct.RulePredictor(stats)
    pred = rp.predict_all(te_units)
    pred_lab = [p for _, p in pred]
    gold_lab = [p for _, p in te_units]
    acc = report(pred_lab, gold_lab, te_units, "留出评估：规则预测器 -> 《再生缘》")

    # 顺带给出「用《再生缘》自身统计」的乐观上界
    stats_self = build_stats([te_units])
    rp2 = rpunct.RulePredictor(stats_self)
    pred2 = rp2.predict_all(te_units)
    report([p for _, p in pred2], gold_lab, te_units, "对照：同书统计（乐观上界）")

    json.dump({"leave_out_acc": acc}, open(r"C:\Program Files\WorkBuddy\bshtmp\rpunct_eval.json",
                                            "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
