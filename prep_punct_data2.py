# -*- coding: utf-8 -*-
"""构建分层采样的标点训练集。

为什么要分层
------------
实测各语料的「7 字句占比」（弹词体例的量化指标）：
    《再生缘·陈端生》   65.3%   ← 弹词韵文（唯一强样本）
    《西厢记》合集      15.1%   ← 戏曲（骈散文夹韵白）
    《永乐大典残卷》    16.0%   ← 文言（句读规则与白话差异大）
    《红楼梦》          11.3%   ← 白话小说
    《女仙外史》        11.5%   ← 白话小说
    《镜花缘》           7.1%
    《归莲梦》          10.0%   ← 也是弹词，但电子版未按句读切分
    《帝范》《臣轨》     7% 左右  ← 语录/政书

结论：白话小说与弹词韵文的标点规律**不可互相替代**。
  * 弹词段内「，。」交替、七言对仗断句 —— 只有弹词语料能教
  * 一般汉语的句读规范、疑问/感叹语气 —— 白话与戏曲语料能教

因此按「文体类别」分层采样，控制各类占比：
    弹词韵文  ~35%   （《再生缘》+《归莲梦》+ 新增弹词 EPUB）
    白话小说  ~40%   （《红楼梦》《女仙外史》《镜花缘》《金瓶梅》…）
    戏曲      ~10%
    文言语录  ~15%   （《永乐大典》《帝范》《臣轨》…）

同时支持 `--epub-dir` 自动纳入新增 EPUB，并按其 7 字句占比
自动判定文体归类（>=25% 视为弹词）。
"""
import os, re, sys, json, argparse, glob, collections, random
import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
DATA = os.path.join(BASE, "pdata")
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {l: i for i, l in enumerate(LABELS)}

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_SPLIT = re.compile(r"([^。！？，、；：\n]{1,150})([。！？，、；：])")
RE_META = re.compile(r"^(创建时间|修改时间|文件名|来源|作者|书名)\s*[:：]")

# 目标占比（各类在训练集中的比例）
#
# 繁体语料为什么必须**独立配额**（用户洞察 + 实测）
# --------------------------------------------------
# 目标成品是「**繁体**刊印版扫描件」的校对。此前训练集虽经 opencc s2t
# 转成了繁体，但那是「简体底本 + 机械转换」得到的：
#   * 转换只改字形，不改**用字习惯**。实测（trad_diff.py）：
#     EPUB 原生繁体与机械转换的一致率 96.5%~99.3%，
#     但「红楼梦影」影印本 OCR 文本只有 **1.1%** 一致 —— 后者才是刻本用字。
#   * 繁体语料若与简体语料混在同一类别里，会被配额稀释：
#     实测繁体 EPUB 有 593 万字，混进 baihua 池后被简体书挤掉，
#     词表里「們」仅出现 224 次，模型对繁体上下文几乎没有专门学习。
# 因此新增两个独立类别：
#   trad    —— 原生繁体 EPUB（13 部，约 593 万字）
#   yingshen—— 影印本 OCR 文本（红楼梦影等），保留刻本原貌用字与 OCR 噪声
MIX = {
    "tanci": 0.28,      # 弹词韵文
    "baihua": 0.32,     # 白话小说（简体底本，机械转繁）
    "xiqu": 0.08,       # 戏曲
    "wenyan": 0.12,     # 文言语录
    "trad": 0.15,       # 原生繁体 EPUB
    "yingshen": 0.05,   # 影印本 OCR 文本（刻本原貌）
}

# 显式归类（相对 SRC 的路径）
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
# 影印本 OCR 文本（刻本原貌）：相对 SRC 的子目录
YINGSHEN_DIRS = ["红楼梦影"]
# 留出测试：《再生缘-陈端生.txt》全族不参与训练（与 0198 版是同一本书）
HOLDOUT = {"再生缘-陈端生.txt"}


def norm_text(s):
    s = s.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for l in (x.rstrip() for x in s.split("\n")):
        if RE_META.match(l.strip()):
            continue
        out.append(l)
    return "\n".join(out)


def encode(s):
    """-> (tokens, labels)。label 挂在句末 token 上。"""
    toks, labs = [], []
    for m in RE_SPLIT.finditer(s):
        body, mark = m.group(1), m.group(2)
        for pi, part in enumerate(body.split("\n")):
            if pi > 0:
                toks.append("\n"); labs.append(0)
            for c in part:
                if RE_HAN.match(c):
                    toks.append(c); labs.append(0)
        if toks and mark in L2I:
            labs[-1] = L2I[mark]
    return toks, labs


def verse_ratio(toks, labs):
    """7 字句占比 —— 弹词体例指标。"""
    lens = []
    cur = 0
    for v in labs:
        if v > 0:
            lens.append(cur); cur = 0
        else:
            cur += 1
    if not lens:
        return 0.0
    c = collections.Counter(lens)
    return c.get(7, 0) / len(lens)


def classify_auto(toks, labs):
    """按 7 字句占比自动判定文体。"""
    r = verse_ratio(toks, labs)
    if r >= 0.25:
        return "tanci"
    if r >= 0.13:
        return "xiqu"
    return "baihua"


def collect(files, cc):
    """files: [(绝对路径, 类别或None)] -> {类别: [(toks, labs)]}

    类别 'trad' / 'yingshen' 的文本**保持原样**（不做简繁转换），
    因为它们本就是繁体；对其余类别统一 s2t 转繁，保证全训练集字形一致。
    """
    pool = collections.defaultdict(list)
    seen = set()
    for path, cls in files:
        # 去重键用绝对路径：不同目录下同名文件（如红楼梦影/01_…txt 与
        # 红楼梦/01_…txt）是不同来源，不能按 basename 去重。
        key = os.path.abspath(path)
        if key in seen:
            continue
        seen.add(key)
        bn = os.path.basename(path)
        raw = open(path, encoding="utf-8", errors="ignore").read()
        if cls in ("trad", "yingshen"):
            s = norm_text(raw)          # 原生繁体，保持原貌
        else:
            s = cc.convert(norm_text(raw))
        t, l = encode(s)
        if len(t) < 5000:
            continue
        if cls is None:
            # EPUB 语料：用同名 txt 的显式分类优先，否则自动判定
            cls = CLASSIFY.get(bn)
            if cls is None:
                cls = classify_auto(t, l)
        pool[cls].append((t, l))
        print("   %-46s %7d tok  7字句%5.1f%%  -> %s"
              % (bn[:44], len(t), verse_ratio(t, l) * 100, cls))
    return pool


def sample_to_target(pool, mix, total_chars, rng):
    """按目标占比，从各类池中采样到总字符数。

    关键：tokens 与 labels 必须成对保留，否则标签全丢。

    采样粒度必须是**句子**，不能是单字。
    句子内部的字序一旦被打散，模型就看不到任何上下文，
    只能学到「无标点」这个先验，标点分布会退化成几乎全是逗号
    （实测：单字打散时句界 F1 仅 0.046，逗号占比 96.3%）。
    """
    out_units = []                 # [(tokens, labels), ...]，每项是一句
    for cls, frac in mix.items():
        items = pool.get(cls, [])
        if not items:
            print("   ! %s 类无语料，跳过" % cls)
            continue
        want = int(total_chars * frac)
        got = 0
        # 每本书切成句子单元：句子 = 上一个句末之后 ~ 本句句末（含）
        books = []
        for t, l in items:
            ends = [i for i, v in enumerate(l) if v > 0]
            books.append([t, l, ends, 0, 0])   # t, l, 句末位置, 游标, 上次结束处
        order = list(range(len(books)))
        rng.shuffle(order)
        while got < want:
            progressed = False
            for i in order:
                if got >= want:
                    break
                t, l, ends, cur, prev = books[i]
                if cur >= len(ends):
                    if prev < len(t):          # 收尾的无标点尾段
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
                # 该类语料已整轮取尽 -> 重新开始（语料量不足配额时必需）
                reset = False
                for bk in books:
                    if bk[3] >= len(bk[2]):
                        bk[3] = 0
                        bk[4] = 0
                        reset = True
                if not reset:
                    break
        print("   %-8s 取 %7d 字 (%.1f%%)" % (cls, got, got / max(1, total_chars) * 100))
    # 打散：按**句子**为单位洗牌 —— 句内字序与 tokens/labels 对应都保持不变
    rng.shuffle(out_units)
    out_toks = []
    out_labs = []
    for ut, ul in out_units:
        out_toks.extend(ut)
        out_labs.extend(ul)
    return out_toks, out_labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epub-dir", default=os.path.join(BASE, "work", "epub_txt"))
    ap.add_argument("--total", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--out", default=DATA)
    ap.add_argument("--final", action="store_true",
                    help="最终模型模式：把留出的《再生缘》也纳入训练（全量语料）")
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

    # EPUB 语料：归类优先采用 epub_inventory 的清单结论（同一口径），
    # 其次按文件名匹配已有分类表，最后才用 7 字句占比自动判定。
    manifest_cls = {}
    mpath = os.path.join(BASE, "work", "epub_manifest.json")
    if os.path.exists(mpath):
        try:
            man = json.load(open(mpath, encoding="utf-8"))
            for ep, info in man.items():
                if info.get("cls"):
                    manifest_cls[os.path.splitext(ep)[0] + ".txt"] = info["cls"]
        except Exception:
            pass
    if os.path.isdir(args.epub_dir):
        for p in sorted(glob.glob(os.path.join(args.epub_dir, "*.txt"))):
            bn = os.path.basename(p)
            if bn in HOLDOUT:
                continue
            # 已在 SRC 中直接存在的 txt 不重复纳入
            if os.path.exists(os.path.join(SRC, bn)):
                continue
            # 繁体 EPUB（文件名带「（繁體）」）-> 独立类别 trad，保持原貌
            if "（繁體）" in bn or "(繁體)" in bn or "（繁体）" in bn:
                files.append((p, "trad"))
                continue
            cls = manifest_cls.get(bn)
            if cls is None:
                for key, kc in CLASSIFY.items():
                    kb = os.path.basename(key)
                    # EPUB 文件名常带空格/书名号差异，用去空格后的前缀匹配
                    if bn.replace(" ", "").startswith(kb.replace(" ", "").split(".")[0][:4]):
                        cls = kc
                        break
            files.append((p, cls))

    # 影印本 OCR 文本（刻本原貌）：单独归入 yingshen，保持原貌不转换
    for d in YINGSHEN_DIRS:
        dpath = os.path.join(SRC, d)
        if not os.path.isdir(dpath):
            continue
        for p in sorted(glob.glob(os.path.join(dpath, "**", "*.txt"), recursive=True)):
            files.append((p, "yingshen"))

    print("\n收集语料：")
    pool = collect(files, cc)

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
    np.savez_compressed(os.path.join(args.out, "train.npz"), x=xa, y=ya)
    print("训练集 -> %s  (%d token, %d 句界, 词表 %d)"
          % (os.path.join(args.out, "train.npz"), len(toks),
             int((ya > 0).sum()), len(vocab)))

    # 测试集不变（留出《再生缘-陈端生》）
    te = os.path.join(SRC, "再生缘-陈端生.txt")
    if os.path.exists(te):
        s = cc.convert(norm_text(open(te, encoding="utf-8", errors="ignore").read()))
        t, l = encode(s)
        xa = np.array([vocab.get(c, 0) for c in t], dtype=np.int32)
        ya = np.array(l, dtype=np.int8)
        np.savez_compressed(os.path.join(args.out, "test.npz"), x=xa, y=ya)
        print("测试集 -> %s (%d token, %d 句界)"
              % (os.path.join(args.out, "test.npz"), len(t), int((ya > 0).sum())))


if __name__ == "__main__":
    main()
