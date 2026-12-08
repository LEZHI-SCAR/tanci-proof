# -*- coding: utf-8 -*-
"""扫描 D:\\文稿夹\\新书 全部 txt，按「弹词体例特征」排序，找出最适合做标点训练语料的文本。

弹词特征信号：
  - 平均句长短（弹词以 7 字句为主）
  - 7 字句占比高
  - 标点密度高（彈詞原書圈點密集）
"""
import os, re, json, collections

SRC = r"D:\文稿夹\新书"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\corpus_survey.json"

RE_SENT = re.compile(r"([^。！？，、；：\n]{1,80})([。！？，、；：])")
RE_HAN = re.compile(r"[\u3400-\u9fff]")


def survey(path, tag):
    try:
        s = open(path, encoding="utf-8", errors="ignore").read()
    except Exception:
        return None
    han = len(RE_HAN.findall(s))
    if han < 8000:
        return None
    # 去掉元信息头（"创建时间：..." 之类）
    lens = []
    n7 = 0
    npunct = 0
    for m in RE_SENT.finditer(s):
        t = re.sub(r"[^一-鿿]", "", m.group(1))
        if not t:
            continue
        lens.append(len(t))
        if len(t) == 7:
            n7 += 1
        npunct += 1
    if not lens:
        return None
    # 繁简判定
    trad = len(re.findall(r"[繁體國書說話這麼會來時對開後們]", s))
    simp = len(re.findall(r"[繁体国书说话这么会来时对开后们]", s))
    trad_ratio = trad / max(1, trad + simp)
    return {
        "tag": tag,
        "han": han,
        "nsent": npunct,
        "avg_len": round(sum(lens) / len(lens), 2),
        "p7": round(n7 / len(lens), 4),          # 7 字句占比
        "p_le6": round(sum(1 for x in lens if x <= 6) / len(lens), 4),
        "p_ge12": round(sum(1 for x in lens if x >= 12) / len(lens), 4),
        "punct_per_han": round(npunct / han, 4),
        "trad_ratio": round(trad_ratio, 3),
        "len_hist": dict(sorted(collections.Counter(lens).items())[:16]),
    }


def main():
    rows = []
    for root, dirs, files in os.walk(SRC):
        for fn in files:
            if not fn.lower().endswith(".txt"):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, SRC)
            if rel.startswith("_test") or "筆生花" in rel or "笔生花" in rel:
                continue
            r = survey(p, rel)
            if r:
                rows.append(r)
    rows.sort(key=lambda r: -r["p7"])
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%-58s %8s %6s %6s %6s %6s" % ("file", "han", "avg", "p7", "p<=6", "trad"))
    for r in rows[:45]:
        print("%-58s %8d %6.2f %6.3f %6.3f %6.2f"
              % (r["tag"][:56], r["han"], r["avg_len"], r["p7"], r["p_le6"], r["trad_ratio"]))
    print("\n共 %d 个候选语料 -> %s" % (len(rows), OUT))


if __name__ == "__main__":
    main()
