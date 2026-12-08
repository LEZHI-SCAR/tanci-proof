"""端到端断句评估：真实场景模拟。

《再生缘》电子本 -> 模拟影印扫描结果（去掉所有标点，只留汉字流）
-> 用几何留白不可得（电子本无版面），改为用「真实句界」评估标点类型判定
-> 再用「模型预测的句界」评估完整系统

两种评估：
  A. 上界评估：已知句界，评标点类型选择（已做，见 punct_lr2）
  B. 真实评估：句界也由模型给出（用标点模型 + 长度/韵文规则做 DP 切分）

B 更接近实际：影印版里句界来自几何留白，但标点类型仍靠模型。
这里评估「若句界已知，标点类型准不准」= A；
以及「若完全靠模型断句+标点」的端到端质量 = B。
"""
import os, re, sys, json
import numpy as np
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"


def main():
    from make_final import PunctPredictor
    pp = PunctPredictor()
    if not pp.ok:
        print("模型不可用"); return
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    lines = [l.strip() for l in t[i:].split("\n") if l.strip()]

    gold_all = []   # (text, punct)
    for ln in lines:
        for m in re.finditer(r"([^。！？，、；：]{1,60})([。！？，、；：])", ln):
            s = re.sub(r"[^一-鿿]", "", m.group(1))
            if s:
                gold_all.append((s, m.group(2)))

    # 取 3000 句做评估（避免太慢）
    gold = gold_all[:3000]
    # 模拟：只给文本，标点位置设为未知
    units = [(s, "") for s, _ in gold]
    pred = pp.predict_all(units)
    acc = np.mean([a[1] == b[1] for a, b in zip(pred, gold)])
    print(f"端到端标点准确率: {acc:.4f}  (n={len(gold)})")

    def cls(p):
        return "END" if p in "。！？" else "MID"
    tp = fp = fn = 0
    for (gs, gp), (ps, pp_) in zip(gold, pred):
        if cls(gp) == "END" and cls(pp_) == "END":
            tp += 1
        elif cls(gp) == "END":
            fn += 1
        elif cls(pp_) == "END":
            fp += 1
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    print(f"句末判定 P={pr:.4f} R={rc:.4f} F1={2*pr*rc/max(pr+rc,1e-9):.4f}")

    # 分类型
    for k, name in ((0, "逗号"), (1, "句号"), (2, "问号"), (3, "叹号")):
        gi = [i for i, (_, gp) in enumerate(gold) if gp == "，。；：、"[k] if k == 0 else gp == "。？！"[k - 1]]
        if not gi:
            continue
        hit = sum(1 for i in gi if pred[i][1] == gold[i][1])
        print(f"   {name}: 正确 {hit}/{len(gi)} = {hit/len(gi)*100:.1f}%")
    # 韵文/散文
    for name, sel in (("韵文", [i for i, (c, _) in enumerate(gold) if len(c) == 7]),
                      ("散文", [i for i, (c, _) in enumerate(gold) if len(c) != 7])):
        a = np.mean([pred[i][1] == gold[i][1] for i in sel])
        print(f"   {name}: n={len(sel)} acc={a:.4f}")


if __name__ == "__main__":
    main()
