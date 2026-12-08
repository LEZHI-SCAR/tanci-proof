# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 -> 机械校对版：全流程生成器。

与《繡像筆生花》成品链路的差异
------------------------------
《筆生花》走的是「OCR JSON -> 几何断句 -> 标点」两段式，需要
读 1319 页 OCR JSON、算墨迹间隙、切栏。
《榴花梦》誊印本**已经有 RapidOCR 出的按行文本**，且：
  * 每行 = 原书一竖列（实测行长高峰 5~7 字，7 字行 23.4 万行）；
  * 7 字行 = **完整的一句七言韵句**（体裁硬约束，已在
    1998 版 / 晋江版两套语料上独立验证：句均 6.99~7.00、
    7 字句占 96%~99.6%）；
  * 非 7 字的行 = 散文残段，或被 OCR 切断的半列。

所以这条链路更短：
  阶段 1「制底」  work/lhm_teng_base.json
      逐文件逐页切行 -> 剔除版心/卷标记/绣像页 -> 得到每页的行序列
  阶段 2「加标点」 输出 txt
      韵文行（7 字）按体裁规则直接配对标点；
      散文行交给标点模型（双头决策）。

用法：
    python build_lhm_teng.py base        # 阶段 1
    python build_lhm_teng.py punct       # 阶段 2
    python build_lhm_teng.py all
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
TENG_DIR = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base.json")
REPORT = os.path.join(BASE, "logs", "build_lhm_teng_report.json")

# 页面标记（注意：文件是 CRLF 行尾，且 re.M 必须开）
PAGE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", re.M)
NL = re.compile(r"\r\n|\r|\n")
HAN = re.compile(r"[一-鿿]")
# 卷标记行：「第X卷」（附册目录 + 正文卷首）
RE_JUAN = re.compile(r"^第[0-9一二三四五六七八九十百零兩两〇]+卷$")
# 版心行：书名 + 回/卷 + 页码，或「榴花夢 NNN」
RE_BANXIN = re.compile(r"榴花[夢梦]")
NO_TEXT = "无识别文字"
# 7 字 = 完整一句七言韵句
VERSE_LEN = 7


def cn2int(s):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9, "兩": 2, "两": 2}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + cn2int(b)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v


def classify_line(s):
    """-> ('text'|'juan'|'banxin'|'skip', 归一化文本)"""
    t = s.strip()
    if not t:
        return "skip", ""
    if NO_TEXT in t:
        return "skip", ""
    # 纯页码/数字行
    if re.fullmatch(r"[0-9〇○O\s]+", t):
        return "skip", ""
    if RE_JUAN.match(t):
        return "juan", t
    # 版心：含书名，或形如「榴花夢第五囘二二」
    if RE_BANXIN.search(t) and len(t) <= 12:
        return "banxin", t
    # 极短行（1-2 字）多半是 OCR 碎片
    n = len(HAN.findall(t))
    if n == 0:
        return "skip", ""
    return "text", t


def stage_base():
    files = sorted(glob_txt(), key=lambda p: (len(os.path.basename(p)),
                                              os.path.basename(p)))
    pages = []
    stat = collections.Counter()
    t0 = time.time()
    for fp in files:
        bn = os.path.basename(fp)
        is_aux = "附册" in bn
        raw = open(fp, encoding="utf-8", errors="replace").read()
        raw = NL.sub("\n", raw)
        parts = PAGE.split(raw)
        # parts[0] 是第一页之前的内容（通常为空）
        pre = parts[0].strip()
        if pre:
            stat["pre"] += 1
        for i in range(1, len(parts), 2):
            pno = int(parts[i])
            body = parts[i + 1]
            units = []
            kinds = []
            for ln in body.split("\n"):
                k, t = classify_line(ln)
                stat[k] += 1
                if k == "text":
                    units.append(t)
                    kinds.append("t")
                elif k == "juan":
                    units.append(t)
                    kinds.append("j")
                elif k == "banxin":
                    units.append(t)
                    kinds.append("b")
            if not units:
                continue
            pages.append({"p": pno, "f": bn, "aux": is_aux,
                          "u": units, "k": kinds})
        if len(pages) % 5000 < 30:
            print("  %s: 累计 %d 页 (%.0fs)" % (bn[:24], len(pages), time.time() - t0),
                  flush=True)
    os.makedirs(os.path.dirname(BASE_JSON), exist_ok=True)
    with open(BASE_JSON, "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f, ensure_ascii=False)
    print("底稿写入 %s" % BASE_JSON)
    print("  页数 %d，行分类统计 %s" % (len(pages), dict(stat)))
    ntext = sum(len(p["u"]) for p in pages)
    print("  单元总数 %d" % ntext)
    return pages


def glob_txt():
    import glob
    return glob.glob(os.path.join(TENG_DIR, "*.txt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["base", "punct", "all"])
    ap.add_argument("--model", default="punct_bert_p10.pt")
    ap.add_argument("--out", default=os.path.join(NEWBOOK, "榴花梦-李桂玉",
                                                  "榴花梦-機械校對版.txt"))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 页（调试）")
    args = ap.parse_args()

    if args.stage in ("base", "all"):
        stage_base()
    if args.stage in ("punct", "all"):
        stage_punct(args.model, args.out, args.limit)


def stage_punct(model_name, out, limit=0):
    import bert_infer
    import verse_layer
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    if limit:
        pages = pages[:limit]
    print("底稿载入: %d 页" % len(pages))

    mdl = model_name
    if not os.path.isabs(mdl):
        mdl = os.path.join(BASE, "models", mdl)
    bnd = float(os.environ.get("BND_THRESH", "0.60"))
    bert = bert_infer.BertPredictor(path=mdl, bnd_thresh=bnd)
    if not bert.ok:
        print("模型加载失败: %s" % mdl)
        return
    print("标点模型: %s  边界阈值 %.2f" % (mdl, bnd))

    vlayer = verse_layer.VerseSegmenter()
    t0 = time.time()
    out_lines = []
    n_punct = 0
    n_verse = 0
    cur_f = None
    for pi, pg in enumerate(pages):
        if pg["f"] != cur_f:
            cur_f = pg["f"]
            out_lines.append("")
            out_lines.append("【%s】" % cur_f.replace("_RapidOCRver_", "")
                             .replace(".txt", ""))
        units = pg["u"]
        kinds = pg["k"]
        # 卷标记行 -> 独立成行，不加标点
        juan_rows = [(t, "") for t, k in zip(units, kinds) if k == "j"]
        # 正文行
        body = [(t, k) for t, k in zip(units, kinds) if k == "t"]
        if body:
            labeled = bert.predict_units([(t, "") for t, _ in body],
                                         use_prior=True, hard=None)
            # 韵文层：7 字行本身已是完整韵句，不需再切；只需给标点
            labeled = assign_verse(labeled, vlayer)
            for (t, _k), (txt, p) in zip(body, labeled):
                out_lines.append(txt + p)
                n_punct += (p != "")
            n_verse += sum(1 for txt, _ in body if len(HAN.findall(txt)) == VERSE_LEN)
        for t, p in juan_rows:
            out_lines.append(t)
        if (pi + 1) % 2000 == 0:
            print("  标点 %d/%d  %.0fs" % (pi + 1, len(pages), time.time() - t0),
                  flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("输出: %s" % out)
    print("  行数 %d，标点 %d，7字韵句 %d" % (len(out_lines), n_punct, n_verse))
    # 质检
    print("\n=== 质检 ===")
    lens = []
    for l in out_lines:
        if not l or l.startswith("【"):
            continue
        body = re.sub(r"[，。？！]", "", l)
        if body:
            lens.append(len(HAN.findall(body)))
    if lens:
        import statistics
        print("  句长: 中位 %d 均值 %.2f 最长 %d"
              % (statistics.median(lens), statistics.mean(lens), max(lens)))
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"pages": len(pages), "lines": len(out_lines),
                   "punct": n_punct, "verse7": n_verse,
                   "model": model_name, "bnd_thresh": bnd},
                  f, ensure_ascii=False, indent=1)


def assign_verse(labeled, vlayer):
    """7 字行 = 完整七言韵句：上联「，」、下联「。」交替配对。

    非 7 字行保留模型给的标点。
    """
    out = []
    # 找出连续 7 字行的段，逐段配对
    i = 0
    n = len(labeled)
    while i < n:
        if len(HAN.findall(labeled[i][0])) == VERSE_LEN:
            j = i
            while j < n and len(HAN.findall(labeled[j][0])) == VERSE_LEN:
                j += 1
            seg = labeled[i:j]
            # 逐句交替：1,3,5.. 用「，」；2,4,6.. 用「。」
            for k, (t, p) in enumerate(seg):
                out.append((t, "，" if k % 2 == 0 else "。"))
            i = j
        else:
            out.append(labeled[i])
            i += 1
    return out


if __name__ == "__main__":
    main()
