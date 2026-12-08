# -*- coding: utf-8 -*-
"""对比 BiLSTM 与 RoBERTa 在《筆生花》底稿上的标点表现。

用途
----
底稿 v2 已固定（1316 页 / 140819 单元），换标点模型只重跑阶段 4，
因此可以在**同一底稿**上公平比较两个后端：
  * 标点分布（逗号/句号/问号/叹号占比）
  * 与参照版《再生缘》的分布接近度
  * 单元数变化（none_veto 的合并效果）
"""
import os, sys, json, time, collections, argparse

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

BASE_JSON = os.path.join(BASE, "work", "book_base.json")
PUNCTS = "，。？！、；："


def load_units():
    base = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = []
    for p in base["pages"]:
        units = [(t, "") for t in p["u"]]
        pages.append((p["p"], p["kind"], units))
    return pages


def stats(label, labeled):
    """统计标点分布。"""
    c = collections.Counter()
    n_units = 0
    n_chars = 0
    for text, mark in labeled:
        n_units += 1
        n_chars += len(text)
        c[mark] += 1
    tot = max(1, sum(c[m] for m in PUNCTS))
    return {
        "label": label, "units": n_units, "chars": n_chars,
        "dist": {m: c[m] for m in PUNCTS},
        "pct": {m: round(100.0 * c[m] / tot, 1) for m in PUNCTS},
    }


def show(s):
    print("[%s] 单元 %d  字 %d" % (s["label"], s["units"], s["chars"]))
    print("   " + "  ".join("%s=%.1f%%(%d)" % (m, s["pct"][m], s["dist"][m])
                           for m in PUNCTS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=120, help="只跑前 N 页")
    ap.add_argument("--backend", default="both", choices=["both", "nn", "bert"])
    args = ap.parse_args()

    pages = load_units()
    if args.limit:
        pages = pages[:args.limit]
    flat = [u for _, _, us in pages for u in us]
    print("底稿页数 %d  单元 %d" % (len(pages), len(flat)))

    results = {}

    if args.backend in ("both", "nn"):
        import nn_infer
        t = time.time()
        pred = nn_infer.NNPredictor()
        labeled = pred.predict_units(flat, none_veto=0.55, use_prior=True)
        print("BiLSTM 推理 %.1f min" % ((time.time() - t) / 60))
        results["BiLSTM"] = stats("BiLSTM", labeled)
        json.dump([[t, m] for t, m in labeled],
                  open(os.path.join(BASE, "work", "punct_cmp_nn.json"), "w",
                       encoding="utf-8"), ensure_ascii=False)

    if args.backend in ("both", "bert"):
        import bert_infer
        t = time.time()
        bp = bert_infer.BertPredictor(
            path=os.path.join(BASE, "models", "punct_bert_p3.pt"))
        if not bp.ok:
            print("RoBERTa 模型加载失败")
        else:
            labeled = bp.predict_units(flat, none_veto=0.55, use_prior=True)
            print("RoBERTa 推理 %.1f min" % ((time.time() - t) / 60))
            results["RoBERTa"] = stats("RoBERTa", labeled)
            json.dump([[t, m] for t, m in labeled],
                      open(os.path.join(BASE, "work", "punct_cmp_bert.json"),
                           "w", encoding="utf-8"), ensure_ascii=False)

    print()
    for k, v in results.items():
        show(v)
    print()
    print("参照《再生缘》分布: 逗号 56.6%  句号 36.8%  问号 2.5%  叹号 2.0%")


if __name__ == "__main__":
    main()
