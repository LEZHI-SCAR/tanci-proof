# -*- coding: utf-8 -*-
"""识典古籍 OCR txt 解析器 + 与《筆生花》成品的同源判定。

识典古籍导出的 txt 是「标注式」结构：
  [934371_00002 00000A]           页面标记
  <p>正文行</p>                    段落
  <p><figure><url>...</p>          插图
  <table><tr><th><p>...</p>       表格（版心、绣像题词等）
正文为**繁体**，含少量「（…）」括注（原书夹注）与「○」等符号。

本脚本：
1. 解析出纯正文（去标签、去页面标记）
2. 保留段落边界
3. 与成品《機械校對版》做 K-gram 稀疏锚点比对 -> 同源率
4. 判定「同源 / 基本同源 / 不同源」

产出 work/ocr_ro_parse.json
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
K = 6
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)


def clean_line(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = s.strip()
    return s


def parse_file(path):
    """解析识典古籍 txt -> (段落列表, 每段所属卷)"""
    paras = []
    cur_vol = 0
    with io.open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip("\n").rstrip("\r")
            if not raw.strip():
                continue
            if RE_PAGE.match(raw.strip()):
                cur_vol += 1
                continue
            s = clean_line(raw)
            if not s:
                continue
            # 纯插图行
            if "<figure>" in raw and "<p>" not in raw.replace("<p><figure>", ""):
                continue
            paras.append({"vol": cur_vol, "text": s})
    return paras


def kgrams(s, k=K):
    return [s[i:i + k] for i in range(len(s) - k + 1)]


def main():
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    ocr_files = sorted(f for f in os.listdir(d)
                        if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    print("OCR 文件 %d 个:" % len(ocr_files))
    for f in ocr_files:
        print("   %s (%d bytes)" % (f, os.path.getsize(os.path.join(d, f))))

    all_paras = []
    for f in ocr_files:
        ps = parse_file(os.path.join(d, f))
        print("   %s -> 段落 %d, 字数 %d" % (f, len(ps), sum(len(p["text"]) for p in ps)))
        for p in ps:
            p["file"] = f
        all_paras.extend(ps)

    # 去掉纯符号/过短段
    good = [p for p in all_paras if len("".join(HAN.findall(p["text"]))) >= 4]
    print()
    print("有效段落 %d / 共 %d" % (len(good), len(all_paras)))

    # ---------- 与成品比对 ----------
    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    ttext = "".join("".join(HAN.findall(x)) for x in tlines)
    print()
    print("成品字数 %d" % len(ttext))

    # 成品 K-gram 集合（用滚动哈希加速）
    tset = set()
    for i in range(len(ttext) - K + 1):
        tset.add(ttext[i:i + K])
    print("成品 K=%d 片段唯一数 %d" % (K, len(tset)))

    # 逐段统计命中率
    hit_rates = []
    total_grams = 0
    total_hits = 0
    for p in good:
        h = "".join(HAN.findall(p["text"]))
        if len(h) < K:
            continue
        gs = kgrams(h)
        hits = sum(1 for g in gs if g in tset)
        total_grams += len(gs)
        total_hits += hits
        hit_rates.append((hits / float(len(gs)), p["file"], p["text"][:40], len(h)))

    overall = total_hits / float(total_grams) if total_grams else 0
    print()
    print("=== 同源率（K=%d 片段命中率）===" % K)
    print("  总体: %.4f  (%d / %d 片段)" % (overall, total_hits, total_grams))
    hit_rates.sort()
    n = len(hit_rates)
    if n:
        print("  最低 10 段:")
        for r, f, t, L in hit_rates[:10]:
            print("     %.3f  %-14s L=%-4d %s" % (r, f[:12], L, t))
        print("  最高 10 段:")
        for r, f, t, L in hit_rates[-10:]:
            print("     %.3f  %-14s L=%-4d %s" % (r, f[:12], L, t))
        # 直方图
        hist = collections.Counter()
        for r, _, _, _ in hit_rates:
            hist[min(9, int(r * 10))] += 1
        print("  命中率直方图 (0.0-0.1, 0.1-0.2, ...):")
        for b in range(10):
            print("     %.1f-%.1f : %d 段" % (b / 10.0, (b + 1) / 10.0, hist.get(b, 0)))

    verdict = "同源" if overall >= 0.85 else ("基本同源" if overall >= 0.6 else "不同源")
    print()
    print("判定: %s (总体同源率 %.2f%%)" % (verdict, overall * 100))

    # 保存解析结果
    out = os.path.join(BASE, "work", "ocr_ro_parse.json")
    json.dump({"files": ocr_files, "n_paras": len(good),
               "overall": round(overall, 4), "verdict": verdict,
               "paras": good[:2000]},
              open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("已写:", out)


if __name__ == "__main__":
    main()
