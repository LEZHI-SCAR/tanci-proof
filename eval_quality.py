"""评估成品文本相对语料的字/词错误率（繁简对齐后）。

方法：
  1. 成品与语料统一转简体，消除繁简差异
  2. 字级：成品字在语料中的频次分布 —— 低频字疑似误识
  3. 词级：2-gram / 3-gram 在语料中的频次 —— 低频词疑似误识
输出：eval_report.json
"""
import os, re, json, collections, sys
from opencc import OpenCC

cc = OpenCC("t2s")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
SKIP = ("繡像筆生花-全文整理", "繡像筆生花-校对参照版", "繡像筆生花-機械校對版",
        "_test", "epub_txt")

CJK = re.compile(r"[一-鿿]")


def norm(s):
    return re.sub(r"[^一-鿿]", "", cc.convert(s))


def main(target):
    # ---- 语料 1/2/3-gram ----
    g1 = collections.Counter()
    g2 = collections.Counter()
    g3 = collections.Counter()
    nfiles = 0
    for dp, dn, fn in os.walk(SRC):
        for f in fn:
            if not f.lower().endswith(".txt"):
                continue
            if any(s in f for s in SKIP):
                continue
            p = os.path.join(dp, f)
            try:
                tx = open(p, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            tx = norm(tx)
            nfiles += 1
            g1.update(tx)
            for i in range(len(tx) - 1):
                g2[tx[i:i + 2]] += 1
            for i in range(len(tx) - 2):
                g3[tx[i:i + 3]] += 1
    print("语料文件 %d  字种 %d  2gram %d  3gram %d" % (nfiles, len(g1), len(g2), len(g3)))

    t = norm(open(target, encoding="utf-8").read())
    # 去掉说明头（分隔线之前的都是编者说明，不属于正文）
    if "————————" in t:
        t = t.split("————————", 1)[1]
    print("成品字数", len(t))

    # ---- 字级 ----
    c1 = collections.Counter(t)
    rare1 = [(ch, n, g1.get(ch, 0)) for ch, n in c1.items() if g1.get(ch, 0) < 10]
    rare1.sort(key=lambda x: -x[1])
    print("\n[字级] 频次<10 的字：%d 种 / %d 字 (%.2f%%)" %
          (len(rare1), sum(x[1] for x in rare1), sum(x[1] for x in rare1) / len(t) * 100))

    # ---- 词级 ----
    c2 = [(t[i:i + 2], g2.get(t[i:i + 2], 0)) for i in range(len(t) - 1)]
    rare2 = [x for x in c2 if x[1] < 5]
    c3 = [(t[i:i + 3], g3.get(t[i:i + 3], 0)) for i in range(len(t) - 2)]
    rare3 = [x for x in c3 if x[1] < 5]
    print("[2-gram] 频次<5：%d / %d (%.2f%%)" % (len(rare2), len(c2), len(rare2) / max(1, len(c2)) * 100))
    print("[3-gram] 频次<5：%d / %d (%.2f%%)" % (len(rare3), len(c3), len(rare3) / max(1, len(c3)) * 100))

    # 词级低频样本：按频次升序取（越低越可疑），并去重
    def sample(pairs, n=60):
        seen = {}
        for w, c in pairs:
            if w not in seen or c < seen[w]:
                seen[w] = c
        out = sorted(seen.items(), key=lambda x: x[1])[:n]
        return out

    s2 = sample(rare2)
    s3 = sample(rare3)
    rep = {
        "target": target,
        "chars": len(t),
        "rare1": [(x[0], x[1], x[2]) for x in rare1[:200]],
        "rare2_sample": s2,
        "rare3_sample": s3,
        "rare2_total": len(rare2), "rare2_all": len(c2),
        "rare3_total": len(rare3), "rare3_all": len(c3),
        "stat": {"rare1_kinds": len(rare1), "rare1_chars": sum(x[1] for x in rare1),
                 "rare2": len(rare2), "rare2_total": len(c2),
                 "rare3": len(rare3), "rare3_total": len(c3)},
    }
    json.dump(rep, open(os.path.join(BASE, "eval_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n[字级 疑似误识 前40]")
    print(" ".join("%s(%d→语料%d)" % (x[0], x[1], x[2]) for x in rare1[:40]))
    print("\n[3-gram 最低频 40]")
    print(" ".join("%s(%d)" % (w, c) for w, c in s3[:40]))
    print("\n[2-gram 最低频 40]")
    print(" ".join("%s(%d)" % (w, c) for w, c in s2[:40]))
    print("\n已写出 eval_report.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"D:\文稿夹\新书\_test_v4.txt")
