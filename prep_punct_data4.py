# -*- coding: utf-8 -*-
"""繁体优先的分层标点训练集构建（pdata4）。

与 pdata3（prep_punct_data2.py）的差异
--------------------------------------
1. **繁体优先的配额重配**
   用户洞察：最终要识别/校对的输入是**繁体**刊印版扫描件，
   繁体训练语料的重要性应高于简体。本脚本把 trad 配额从 15% 提到 40%，
   并把 baihua（简体底本机械转繁）从 32% 压到 15%。

2. **简繁同源去冗余**
   实测 corpus_epub_all 里 69 本有 **18 对简繁同源**（如「施公案」简繁
   两版 token 数仅差 21 字），合计 1480 万字是同一文本的两份字形。
   这些冗余会：
     - 稀释采样配额（同一条标点规律被教两遍，边际收益趋零）
     - 让「简体机械转繁」的用字习惯占优，压过原生繁体
   故对 18 对简繁配对**只保留繁体版**；无繁体版的简体书保留并转繁。

3. **繁体原貌类别扩容**
   trad 容量从 1111 万字提升（去冗余后本就全是繁体原貌）；
   yingshen（影印本 OCR 刻本原貌）提至 10%，这是与目标域最贴近的语料。

4. **epub 语料源目录改为 work/corpus_epub_all**
   prep_punct_data2.py 的默认 --epub-dir 指向 work/epub_txt（提取暂存），
   该目录已随定时巡检任务清理而删除；语料已合并进 corpus_epub_all。

用法：
    python prep_punct_data4.py --out pdata4 --total 6000000
"""
import os, re, sys, json, argparse, glob, collections, random
import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {l: i for i, l in enumerate(LABELS)}

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_SPLIT = re.compile(r"([^。！？，、；：\n]{1,150})([。！？，、；：])")

# ---------------------------------------------------------------- 配额
# 繁体优先：原生繁体 + 刻本原貌 = 50%（用户洞察：最终要校对的是繁体刊印版）
#
# 关键区分不是「字形繁简」—— 简体底本经 s2t 转后字形也是繁体，
# 而是**用字来源**：
#   trad / yingshen —— 原生繁体刊本或刻本 OCR，保留「裡/裏」「髮/发」
#                      等旧刻本特有用字与异体，是目标域的真实分布；
#   baihua/xiqu/...  —— 简体底本机械转换，用字习惯来自现代整理本。
# 配额按**容量可行性**设定（重复采样倍数 <=2.5，避免同一文本被教多遍）：
#   trad     42%  容量 1072 万  倍数 0.24x
#   yingshen  8%  容量   20 万  倍数 2.41x（刻本原貌，最贴近目标域，宁可重复）
#   tanci     6%  容量   14 万  倍数 2.49x（《再生缘》被 holdout，仅剩《归莲梦》等）
#   baihua   16%  容量  728 万  倍数 0.13x
#   xiqu     14%  容量  127 万  倍数 0.66x
#   wenyan   14%  容量  310 万  倍数 0.27x
MIX = {
    "trad": 0.34,       # 原生繁体白话小说（去冗余后仅留繁体原貌）
    "trad_tanci": 0.06, # 原生繁体弹词（《青樓夢》《玉樓春》等）
    "trad_xiqu": 0.08,  # 原生繁体戏曲（《長生殿》《牡丹亭》《桃花扇》等）
    "yingshen": 0.08,   # 影印本 OCR 文本（刻本原貌，最贴近目标域）
    "tanci": 0.06,      # 弹词韵文（简体底本，容量受限）
    "baihua": 0.16,     # 白话小说（简体底本机械转繁）
    "xiqu": 0.14,       # 戏曲（简体底本）
    "wenyan": 0.08,     # 文言语录
}

CLASSIFY = {
    "再生缘-陈端生.txt": "tanci",
    "荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt": "tanci",
    "归莲梦.txt": "tanci",
    "西厢记-牡丹亭-长生殿-桃花扇.txt": "xiqu",
    "女仙外史.txt": "baihua",
    "镜花缘.txt": "baihua",
    "续金瓶梅-丁耀亢.txt": "baihua",
    "金瓶梅-兰陵笑笑生 崇祯本.txt": "baihua",
    "金瓶梅词话-兰陵笑笑生 万历本.txt": "baihua",
    "红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt": "baihua",
    "永乐大典残卷.txt": "wenyan",
    "帝范.txt": "wenyan",
    "帝鉴图说.txt": "wenyan",
    "臣轨.txt": "wenyan",
}
YINGSHEN_DIRS = ["红楼梦影"]
HOLDOUT = {"再生缘-陈端生.txt"}

# 繁体 EPUB 的文件名标记
TRAD_MARK = ("（繁體）", "(繁體)", "（繁体）", "(繁体)")


def strip_trad_mark(bn):
    """去掉文件名里的繁体标记，得到「书名」本体，用于简繁配对判定。"""
    for m in TRAD_MARK:
        bn = bn.replace(m, "")
    return bn


def norm_text(s):
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t　]+", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def encode(s):
    """-> (tokens, labels)；labels 在每个句末标点位置置为对应类别。"""
    toks, labs = [], []
    for m in RE_SPLIT.finditer(s):
        t = m.group(1)
        p = m.group(2)
        if not t:
            continue
        toks.extend(t)
        labs.extend([0] * len(t))
        labs.append(L2I.get(p, 0))
    return toks, labs


def verse_ratio(toks, labs):
    if not labs:
        return 0.0
    lens = []
    cur = 0
    for v in labs:
        if v > 0:
            lens.append(cur)
            cur = 0
        else:
            cur += 1
    if not lens:
        return 0.0
    c = collections.Counter(lens)
    return c.get(7, 0) / len(lens)


def classify_auto(toks, labs):
    r = verse_ratio(toks, labs)
    if r >= 0.25:
        return "tanci"
    if r >= 0.13:
        return "xiqu"
    return "baihua"


def collect(files, cc):
    """files: [(绝对路径, 类别或None)] -> {类别: [(toks, labs)]}"""
    pool = collections.defaultdict(list)
    seen = set()
    for path, cls in files:
        key = os.path.abspath(path)
        if key in seen:
            continue
        seen.add(key)
        bn = os.path.basename(path)
        raw = open(path, encoding="utf-8", errors="ignore").read()
        if cls in ("trad", "yingshen", "trad_tanci", "trad_xiqu"):
            s = norm_text(raw)          # 原生繁体，保持原貌
        else:
            s = cc.convert(norm_text(raw))
        t, l = encode(s)
        if len(t) < 5000:
            continue
        if cls is None:
            cls = CLASSIFY.get(bn)
            if cls is None:
                cls = classify_auto(t, l)
        pool[cls].append((t, l))
        print("   %-46s %7d tok  7字句%5.1f%%  -> %s"
              % (bn[:44], len(t), verse_ratio(t, l) * 100, cls))
    return pool


def sample_to_target(pool, mix, total_chars, rng):
    """按目标占比从各类池采样到总字符数；采样粒度为句子。"""
    out_units = []
    for cls, frac in mix.items():
        items = pool.get(cls, [])
        if not items:
            print("   ! %s 类无语料，跳过" % cls)
            continue
        want = int(total_chars * frac)
        got = 0
        books = []
        for t, l in items:
            ends = [i for i, v in enumerate(l) if v > 0]
            books.append([t, l, ends, 0, 0])
        order = list(range(len(books)))
        rng.shuffle(order)
        while got < want:
            progressed = False
            for i in order:
                if got >= want:
                    break
                t, l, ends, cur, prev = books[i]
                if cur >= len(ends):
                    if prev < len(t):
                        out_units.append((t[prev:], l[prev:]))
                        got += len(t) - prev
                        books[i][4] = len(t)
                    continue
                e = ends[cur] + 1
                s = prev
                books[i][3] = cur + 1
                books[i][4] = e
                out_units.append((t[s:e], l[s:e]))
                got += e - s
                progressed = True
            if not progressed:
                reset = False
                for bk in books:
                    if bk[3] >= len(bk[2]):
                        bk[3] = 0
                        bk[4] = 0
                        reset = True
                if not reset:
                    break
        print("   %-10s 取 %7d 字 (%.1f%%)" % (cls, got, got / max(1, total_chars) * 100))
    rng.shuffle(out_units)
    out_toks, out_labs = [], []
    for ut, ul in out_units:
        out_toks.extend(ut)
        out_labs.extend(ul)
    return out_toks, out_labs


def pick_epub_files(epub_dir):
    """收集 EPUB 语料，并做**简繁同源去冗余**：同名的简繁两版只留繁体版。

    繁体的戏曲/弹词按 7 字句占比从 trad 中细分出来（trad_tanci / trad_xiqu），
    理由：它们同为**原生繁体**（用字可靠），但**文体规律不同**
    （弹词韵文「，。」交替、七言对仗；戏曲骈散文夹韵白）。
    混在 trad 白话里会稀释两边的学习信号，故独立配额。

    返回 (files, stats)
    """
    all_txt = sorted(glob.glob(os.path.join(epub_dir, "*.txt")))
    # 按「书名本体」分组
    groups = collections.defaultdict(dict)
    for p in all_txt:
        bn = os.path.basename(p)
        base = strip_trad_mark(bn)
        is_trad = any(m in bn for m in TRAD_MARK)
        groups[base][("trad" if is_trad else "simp")] = p

    files = []
    n_drop = 0
    for base, g in sorted(groups.items()):
        if "trad" in g and "simp" in g:
            # 简繁同源 -> 只留繁体版（原生繁体用字更贴近目标域）
            p = g["trad"]
            bn = os.path.basename(p)
            if bn in HOLDOUT:
                continue
            files.append((p, "trad"))
            n_drop += 1
        else:
            p = g.get("trad") or g.get("simp")
            bn = os.path.basename(p)
            if bn in HOLDOUT:
                continue
            if os.path.exists(os.path.join(SRC, bn)):
                continue      # 已在 SRC 中直接存在，不重复纳入
            if "trad" in g:
                files.append((p, "trad"))
            else:
                cls = CLASSIFY.get(bn)
                if cls is None:
                    for key, kc in CLASSIFY.items():
                        kb = os.path.basename(key)
                        if bn.replace(" ", "").startswith(kb.replace(" ", "").split(".")[0][:4]):
                            cls = kc
                            break
                files.append((p, cls))
    return files, n_drop


def refine_trad_subclass(files, cc):
    """把 trad 池里的戏曲/弹词细分出来（原生繁体但文体不同）。

    判据用 7 字句占比（弹词体例的量化指标）：
      >= 25% -> trad_tanci（弹词）
      >= 13% -> trad_xiqu （戏曲）
      其余    -> trad     （白话小说）
    """
    out = []
    for path, cls in files:
        if cls != "trad":
            out.append((path, cls))
            continue
        raw = open(path, encoding="utf-8", errors="ignore").read()
        t, l = encode(norm_text(raw))     # 原生繁体，不转换
        vr = verse_ratio(t, l)
        if vr >= 0.25:
            out.append((path, "trad_tanci"))
        elif vr >= 0.13:
            out.append((path, "trad_xiqu"))
        else:
            out.append((path, "trad"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epub-dir", default=os.path.join(BASE, "work", "corpus_epub_all"))
    ap.add_argument("--total", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--out", default=os.path.join(BASE, "pdata4"))
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    cc = opencc.OpenCC("s2t")
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    files = []
    for rel, cls in CLASSIFY.items():
        p = os.path.join(SRC, rel.replace("/", os.sep))
        if os.path.exists(p):
            if rel in HOLDOUT and not args.final:
                continue
            files.append((p, cls))
        else:
            print("   ! 缺失 %s" % rel)

    epub_files, n_drop = pick_epub_files(args.epub_dir)
    files.extend(epub_files)
    print("EPUB 语料：纳入 %d 本，简繁同源去冗余 %d 对（只留繁体版）"
          % (len(epub_files), n_drop))

    # trad 池细分：弹词 / 戏曲从白话小说中分出（原生繁体但文体不同）
    files = refine_trad_subclass(files, cc)
    n_tt = sum(1 for _, c in files if c == "trad_tanci")
    n_tx = sum(1 for _, c in files if c == "trad_xiqu")
    print("繁体池细分：弹词 %d 本，戏曲 %d 本" % (n_tt, n_tx))

    for d in YINGSHEN_DIRS:
        dpath = os.path.join(SRC, d)
        if not os.path.isdir(dpath):
            continue
        for p in sorted(glob.glob(os.path.join(dpath, "**", "*.txt"), recursive=True)):
            files.append((p, "yingshen"))

    print("\n收集语料：")
    pool = collect(files, cc)

    cap = {k: sum(len(t) for t, _ in v) for k, v in pool.items()}
    print("\n各类容量：")
    for k in MIX:
        print("   %-10s %9d 字" % (k, cap.get(k, 0)))

    print("\n分层采样（目标 %d 字）：" % args.total)
    toks, labs = sample_to_target(pool, MIX, args.total, rng)
    print("\n最终 token 数: %d  句界: %d"
          % (len(toks), sum(1 for v in labs if v > 0)))

    # 词表（确定性）
    chars = set(toks) | {"\n"}
    vocab = {"\n": 0}
    for c in sorted(chars):
        if c != "\n":
            vocab[c] = len(vocab)
    json.dump(vocab, open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=True)

    xa = np.array([vocab.get(c, 0) for c in toks], dtype=np.int32)
    ya = np.array(labs, dtype=np.int8)

    # 切分：末尾 8% 作留出集
    n = len(xa)
    cut = int(n * 0.92)
    np.savez_compressed(os.path.join(args.out, "train.npz"),
                        x=xa[:cut], y=ya[:cut])
    np.savez_compressed(os.path.join(args.out, "test.npz"),
                        x=xa[cut:], y=ya[cut:])
    json.dump({"total": n, "train": cut, "test": n - cut, "vocab": len(vocab),
               "mix": MIX, "cap": cap, "drop_pairs": n_drop},
              open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n已写入 %s" % args.out)
    print("  train %d / test %d / vocab %d" % (cut, n - cut, len(vocab)))
    # 标点分布
    cnt = collections.Counter(int(v) for v in labs if v > 0)
    tot = sum(cnt.values())
    print("  标点分布：", "  ".join("%s %.2f%%" % (LABELS[k], cnt[k] * 100.0 / max(1, tot))
                                      for k in range(1, len(LABELS))))


if __name__ == "__main__":
    main()
