"""从《繡像筆生花-全文整理.txt》解析出结构化正文，供校对与排版使用。

输出结构：
  [{type: 'title'|'body'|'toc'|'plate'|'chapter_head', text: str, page: int|None}]
"""
import re, os, json

SRC = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"

RE_CHAP = re.compile(r"^第([一二三四五六七八九十百零两]+)回")
CN = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
      "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        return (CN.get(a, 1) if a else 1) * 10 + (CN.get(b, 0) if b else 0)
    return CN.get(s, -1)


def parse():
    raw = open(SRC, encoding="utf-8").read()
    lines = raw.split("\n")

    items = []
    mode = "head"          # head | plate | toc | body
    i = 0
    while i < len(lines):
        l = lines[i].rstrip()
        s = l.strip()

        if s.startswith("〔图版〕"):
            mode = "plate"; i += 1; continue
        if s.startswith("〔目录〕"):
            mode = "toc"; i += 1; continue

        if mode == "plate":
            if s and not s.startswith("〔") and not s.startswith("【"):
                items.append({"type": "plate", "text": s})
            i += 1; continue

        if mode == "toc":
            if re.match(r"^[—\-─━]{4,}", s):
                mode = "body"      # 分隔线 = 目录区结束
            elif s and not s.startswith("〔"):
                items.append({"type": "toc", "text": s})
            i += 1; continue

        # body
        if not s:
            i += 1; continue

        m = RE_CHAP.match(s)
        if m:
            n = cn2int(m.group(1))
            # 目录里的回目行（第37-95行区间）在 toc 模式已处理；这里的是正文回目
            items.append({"type": "chapter_head", "text": s, "num": n})
            i += 1; continue

        items.append({"type": "body", "text": s})
        i += 1

    return items


if __name__ == "__main__":
    items = parse()
    from collections import Counter
    print(Counter(x["type"] for x in items))
    heads = [x for x in items if x["type"] == "chapter_head"]
    print("回目数:", len(heads))
    for h in heads[:5] + heads[-5:]:
        print("  ", h.get("num"), h["text"][:50])
    print("正文行数:", sum(1 for x in items if x["type"] == "body"))
    json.dump(items, open(r"D:\Program Files\WorkBuddy\bshtmp\parsed.json", "w",
                          encoding="utf-8"), ensure_ascii=False)
    print("saved parsed.json")
