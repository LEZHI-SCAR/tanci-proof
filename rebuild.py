"""成品重建管线：从 raw 栏级 OCR 结果生成《机械校对版》。

阶段：
  A. 栏级重组      —— 按页、上下节、右起顺序还原连续文本流
  B. 噪声清理      —— 删除边框/污渍误识的拉丁字母、符号、版心线
  C. 异体字规范    —— Unihan kSemanticVariant / kZVariant
  D. 繁简统一      —— 全文统一为简体（与 OCR 实际输出形态一致），供 LM/词表匹配
  E. 错字校正      —— 字形判别 + 领域词表 + 自洽投票（保守策略）
  F. 断句与标点    —— 领域语言模型（弹词语料训练）判定句读
  G. 韵散分离与排版 —— 参照《再生缘》体例：韵文独行、散文成段、全角缩进
"""
import os, re, json, sys
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RAW = os.path.join(BASE, "raw")
OUTDIR = r"D:\文稿夹\新书"

HAN_RE = re.compile(r"[\u3400-\u9fff]")


# ============ A. 栏级重组 ============
def load_columns():
    """读取 raw/ 全部页，按页顺序返回 [(page, [栏文本,...]), ...]"""
    pages = []
    for i in range(1, 1320):
        p = os.path.join(RAW, f"p{i:04d}.txt")
        if not os.path.exists(p):
            continue
        lines = [l.rstrip("\n") for l in open(p, encoding="utf-8")]
        cols = [l for l in lines if l.strip()]
        pages.append((i, cols))
    return pages


# ============ B. 噪声清理 ============
NOISE_CHARS = set("_~－-⊥|/\\<>[]{}*#@^`'\"|")
LATIN_NOISE = set("YHRCTpdifgjklmwzqvu")
DROP_MAP = {"·": None, ".": None, "—": None, "．": None, "～": None,
            "…": None, "﹏": None, "＿": None}


def clean_text(s, aggressive=True):
    out = []
    for ch in s:
        if ch in DROP_MAP:
            continue
        if ch in NOISE_CHARS:
            continue
        if aggressive and ch in LATIN_NOISE:
            # 拉丁字母在中文正文里几乎都是误识（边框/污渍）
            continue
        if ch == " ":
            continue
        out.append(ch)
    return "".join(out)


if __name__ == "__main__":
    pages = load_columns()
    print("页数:", len(pages))
    tot = sum(len(c) for _, c in pages)
    print("总栏数:", tot)
    allt = "".join("".join(c) for _, c in pages)
    print("总字符:", len(allt))
    han = "".join(HAN_RE.findall(allt))
    print("总汉字:", len(han))
    # 噪声统计
    c = Counter(ch for ch in allt if not HAN_RE.match(ch) and not ch in "，。、：；？！""''（）《》「」")
    print("噪声/标点字符:", dict(c.most_common(25)))
