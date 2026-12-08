# -*- coding: utf-8 -*-
"""D-⑨：**歧义字判据**（★ 修正版，取代此前的两套错误判据）

■ 此前两次错误判据（勿重踩）
  ① 「纯简体 vs 歧义字」用 opencc 词典推导（keys∩values）⇒ 只得 21 字，不可靠。
  ② 「判 B ⇒ 该字形是 OCR 误识、应还原」⇒ **推理错误**：
     人工在裁决台的 A/B/U 判的是**字义正误**（D-⑤ 口径），**不是「字形是什么」**；
     且校记的配对统计也无法区分「漏偏旁误识」与「整个字误识」
     ⇒ 人工看图证实：同一个「愿」在三处分别是 **愿 / 願 / 應** 三种不同的字
     ⇒ **按字形全局还原必然出错**。

■ 正确判据（可自动执行，有客观依据）
  取**原生繁体语料**（work/trad_corpus/epub/*（繁體）.txt，共 32 部、1110 万字）
  中该简体形的实际使用占比：
      ratio(x) = count(x) / (count(x) + count(s2t(x)))
  · ratio(x) <  2%  ⇒ 繁体形在繁体书里几乎不出现 ⇒ x **只能是 OCR 误识** ⇒ **确定还原**
  · ratio(x) >= 2%  ⇒ 繁体书里 x 本身就通行 ⇒ x **可能是刻本真形**（或别的字的误识）
                      ⇒ **一律保留原形**，列入待核，交人工看图逐条定
  ★ 唯一例外（决定性、非推断）：该位置在**校记**中是伪异文（s2t(刻字)==整理本字 且不同）
    ⇒ 两侧字形完全对应 ⇒ 刻本原字必为 s2t(刻字) ⇒ 还原为整理本侧字

■ 实测（占比 → 判定）
  0.000%：间 过 萧 审 邮 齿 学 号 头 丽 营 腾 浆 阁   ⇒ 确定还原
  0.001%：个   0.015%：却                                  ⇒ 确定还原
  2.255%：万   3.769%：与   4.108%：离   5.012%：愿        ⇒ 保留+待核
  9.181%：后  10.629%：听  11.674%：几  12.258%：于        ⇒ 保留+待核
  21.112%：云  24.128%：里  32.831%：台  36.145%：划        ⇒ 保留+待核
  42.601%：游  53.945%：准  59.903%：凶  60.830%：岳        ⇒ 保留+待核
  61.963%：采  65.649%：干  68.526%：辟  73.074%：托 73.507%：征 73.707%：占 83.938%：群
"""
import os, re, json, glob, collections, opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
CORPUS = os.path.join(BASE, "work", "trad_corpus", "epub")
CACHE = os.path.join(BASE, "work", "ambig_simplified.json")
HAN = re.compile(r"[\u4e00-\u9fff]")
THRESHOLD = 0.02
cc = opencc.OpenCC("s2t")


def corpus_counts():
    if os.path.exists(CACHE):
        return collections.Counter(json.load(open(CACHE, encoding="utf-8")))
    cnt = collections.Counter()
    for f in glob.glob(os.path.join(CORPUS, "*.txt")):
        if "繁體" not in os.path.basename(f):
            continue
        cnt.update(HAN.findall(open(f, encoding="utf-8", errors="ignore").read()))
    json.dump(dict(cnt), open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return cnt


def build_ambig():
    """返回 (歧义简体字集, 占比表)。歧义 ⇒ 繁体形在原生繁体语料中通行 ≥ 2%。"""
    cnt = corpus_counts()
    ambig = set()
    ratio = {}
    for x, n in cnt.items():
        t = cc.convert(x)
        if t == x:
            continue
        m = cnt.get(t, 0)
        r = n / (n + m) if (n + m) else 0.0
        ratio[x] = r
        if r >= THRESHOLD:
            ambig.add(x)
    return ambig, ratio


if __name__ == "__main__":
    ambig, ratio = build_ambig()
    print("歧义简体字集：%d 字（阈值 %.0f%%）" % (len(ambig), THRESHOLD * 100))
    for x in "愿划辟云与万离个却间过萧审邮齿学号头丽营腾浆阁听于后干里只了回系向面托采台征群准游占几丰凶岳体":
        t = cc.convert(x)
        if t == x:
            continue
        r = ratio.get(x, 0.0)
        print("   %s→%s  %6.2f%%  %s" % (x, t, 100 * r,
              "保留+待核" if x in ambig else "确定还原"))
