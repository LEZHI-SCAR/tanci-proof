# -*- coding: utf-8 -*-
"""D-⑥：修两处已交付缺陷（可回滚，先备份）。

缺陷①《玉釧緣-機械校對版.txt》正文 19.75% 字形是**简体**——清刻本原刻必然是繁体，
      这是 OCR 把繁体刻字误识成简体。正文应做**繁体化还原**。
      ★ opencc s2t 天然保留刻本俗体（不认「鉄/鐡/処/説」⇒ 原样保留）⇒ 一遍 s2t 即可。

缺陷②《玉钏缘-校記（雙源對校）.txt》166,124 条異文里：
      · 36,612 条（22.04%）是**纯字形差异**＝伪异文（刻本侧字形 vs 整理本规范繁体，s2t(刻)==整理本）⇒ 剔除
      · 32,526 条（19.58%）刻本侧是 **OCR 误识的简体** ⇒ 字形不可信，标 ⚠ 待看图复核
      ·  2,411 条（ 1.45%）刻本侧是**俗体**（opencc 不认）⇒ 标 ◇，非異文
      ⇒ 按 D-⑤ 新口径：異文只判**字義**，刻本侧以扫描件实际字形为准

用法：python fix_delivered_d76.py --apply
      （默认只做 dry-run 统计，不写盘）
"""
import os, re, sys, csv, shutil, argparse, collections, opencc

DELIV = r"D:\文稿夹\新书"
BODY = os.path.join(DELIV, "玉釧緣-機械校對版.txt")
KAOJI = os.path.join(DELIV, "玉钏缘-校記（雙源對校）.txt")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
VAR_PAIRS = os.path.join(BASE, "work", "ycy_variant_pairs.tsv")
BACKUP = os.path.join(BASE, "work", "delivered_backup_20261130_d79b")

cc = opencc.OpenCC("s2t")
_AMBIG = set()
HAN = re.compile(r"[\u4e00-\u9fff]")
RE_ITEM = re.compile(r"^刻第(\d+)字\u3000(.*)$")
RE_YW = re.compile(r"^「(.+?)」↔整理本「(.+?)」")
RE_DUO = re.compile(r"^整理本(缺|多)「(.+?)」")
RE_VOL_HDR = re.compile(r"^【第(\d+)卷】")
RE_VOL_SEC = re.compile(r"^◆◆◆ 第(\d+)卷 ◆◆◆$")


# ────────────────────────────── 缺陷① 正文 ──────────────────────────────
def load_sushi():
    """已知俗体字形集合（59 种，刻本流频≥25、跨≥8 栏、opencc 无繁体对应）。"""
    s = set()
    if os.path.exists(VAR_PAIRS):
        for r in csv.DictReader(open(VAR_PAIRS, encoding="utf-8"), delimiter="\t"):
            if r.get("kind") == "刻本俗体候选" and len(r["jian_ben"]) == 1:
                s.add(r["jian_ben"])
    return s


def fix_body(dry=True):
    sushi = load_sushi()
    src = open(BODY, encoding="utf-8").read()
    han = "".join(HAN.findall(src))
    simp_before = sum(1 for c in han if cc.convert(c) != c)
    lost = sorted(c for c in sushi if c in src and cc.convert(c) != c)
    kept = sorted(c for c in sushi if c in src and cc.convert(c) == c)

    out = cc.convert(src)
    han2 = "".join(HAN.findall(out))
    simp_after = sum(1 for c in han2 if cc.convert(c) != c)
    # 一对多高风险字：s2t 只能取其一，须人工/看图核
    RISK = "裡裏后後发發髮面麵干乾幹只衹隻准準游遊沈瀋摺折群羣"
    risk_hit = {c: han.count(c) for c in RISK if han.count(c)}

    rep = {
        "正文字符数": len(src),
        "汉字数": len(han),
        "还原前简体字形": simp_before,
        "还原后简体字形": simp_after,
        "简体占比(前)": "%.2f%%" % (100 * simp_before / max(1, len(han))),
        "俗体保留": "%d/%d 种" % (len(kept), len(kept) + len(lost)),
        "被改掉的俗体": "".join(lost) or "（无）",
        "长度变化": len(out) - len(src),
        "一对多风险字(刻本原字形→s2t取值)": risk_hit,
    }
    print("── 缺陷① 正文繁体化还原 " + "─" * 46)
    for k, v in rep.items():
        print("   %-30s %s" % (k, v))
    if not dry:
        os.makedirs(BACKUP, exist_ok=True)
        shutil.copy2(BODY, os.path.join(BACKUP, os.path.basename(BODY)))
        tmp = BODY + ".tmp"
        open(tmp, "w", encoding="utf-8", newline="").write(out)
        os.replace(tmp, BODY)
        print("   ✔ 已备份并替换：", BODY)
    return rep


# ────────────────────────────── 缺陷② 校记 ──────────────────────────────
def classify(a, b, sushi):
    """返回 bucket 名。优先级：伪异文 > OCR误识简体 > 俗体 > 真异文候选。"""
    if len(a) == 1 and len(b) == 1:
        if a != b and cc.convert(a) == b:
            return "字形差异"          # 伪异文 → 剔除
    if cc.convert(a) != a:
        return "OCR误识简体"           # 刻本侧字形不可信 → ⚠
    if a in sushi:
        return "俗体"                 # 刻本俗写 → ◇
    return "真异文候选"


TAG = {"OCR误识简体": "\u26a0刻本側為簡體誤識（字形待核）",
       "俗体": "\u25c7刻本俗寫（與整理本可能同字異形，非異文）",
       "真异文候选": ""}

RE_SIDE = re.compile(r"^(\u3000)(刻…)(.*?)(…\s*整…)(.*?)(…)$", re.S)


def _ambig_set():
    """★ D-⑨ 修正版判据：歧义简体字（繁体形在原生繁体语料中通行≥2%）
    ⇒ 简体侧可能是刻本真形 ⇒ **不还原**；其余（占比<2%）⇒ 确定还原。"""
    import sys
    sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
    import ambig_rule
    ambig, _ = ambig_rule.build_ambig()
    return ambig


def _conv_keep_ambig(s):
    amb = _AMBIG
    out = []
    for ch in s:
        t = cc.convert(ch)
        out.append(ch if (t == ch or ch in amb) else t)
    return "".join(out)


def trad_ke_side(rest):
    """把「刻本侧上下文」繁体化（与正文口径一致）；整理本侧不动。"""
    m = RE_SIDE.match(rest)
    if not m:
        return rest
    pre, k1, kctx, mid, zctx, post = m.groups()
    return pre + k1 + _conv_keep_ambig(kctx) + mid + zctx + post


def fix_kaoji(dry=True):
    global _AMBIG
    _AMBIG = _ambig_set()
    sushi = load_sushi()
    lines = open(KAOJI, encoding="utf-8").read().split("\n")
    out = []
    stat = collections.Counter()
    vol_stat = collections.defaultdict(collections.Counter)
    cur = None
    removed = []
    marked = collections.Counter()

    for ln in lines:
        s = ln.strip()
        mv = RE_VOL_HDR.match(s) or RE_VOL_SEC.match(s)
        if mv:
            cur = int(mv.group(1))
            out.append(ln)
            continue
        # 条目
        mi = RE_ITEM.match(s)
        if mi:
            body = mi.group(2)
            my = RE_YW.match(body)
            if my:
                a, b = my.group(1), my.group(2)
                bk = classify(a, b, sushi)
                stat[bk] += 1
                vol_stat[cur][bk] += 1
                if bk == "字形差异":
                    removed.append((cur, a, b))
                    continue
                if bk in TAG and TAG[bk]:
                    marked[bk] += 1
                    rest = trad_ke_side(body[my.end():])
                    ln = "刻第%s字\u3000%s　%s%s" % (mi.group(1), my.group(0), TAG[bk], rest)
                else:
                    rest = trad_ke_side(body[my.end():])
                    ln = "刻第%s字\u3000%s%s" % (mi.group(1), my.group(0), rest)
                out.append(ln)
                continue
            md = RE_DUO.match(body)
            if md:
                vol_stat[cur]["整理本" + md.group(1)] += 1
                if md.group(1) == "缺":
                    rest = trad_ke_side(body[md.end():])
                    ln = "刻第%s字\u3000%s%s" % (mi.group(1), md.group(0), rest)
                    out.append(ln)
                    continue
            out.append(ln)
            continue
        out.append(ln)

    # ── 按卷重算 ──
    per_new = collections.OrderedDict()
    for v in sorted(vol_stat):
        c = vol_stat[v]
        n_yw = c["真异文候选"] + c["OCR误识简体"] + c["俗体"]
        n_lack = c["整理本缺"]
        n_more = c["整理本多"]
        per_new[v] = (n_yw + n_lack + n_more, n_yw, n_lack, n_more,
                      c["OCR误识简体"], c["俗体"])

    all_yw = sum(v[1] for v in per_new.values())
    all_lack = sum(v[2] for v in per_new.values())
    all_more = sum(v[3] for v in per_new.values())
    all_warn = sum(v[4] for v in per_new.values())
    all_sushi = sum(v[5] for v in per_new.values())
    global_line = ("差異合計 **%d 條**（異文 %d〔待核 %d／俗寫 %d〕／整理本缺 %d／整理本多 %d）"
                   % (all_yw + all_lack + all_more, all_yw, all_warn, all_sushi,
                      all_lack, all_more))

    # ── 第二遍：替换卷统计行与全局行，插入新口径说明 ──
    legend_add = [
        "",
        "【D-⑥ 口徑修正（2026-11-23）】",
        "\u3000· **異文只判字義，不判字形**：刻本侧以**扫描件实际字形**为准；",
        "\u3000\u3000整理本仅作**字義參照**，其字形差異**不構成異文**；",
        "\u3000· 已剔除**纯字形差异**（刻本侧字形 ↔ 整理本规范繁体，同一个字）——**伪異文**；",
        "\u3000· 刻本侧标 ⚠ 者：該字為 **OCR 把繁体刻字误识成简体**，字形不可信，須看圖複核；",
        "\u3000· 刻本侧标 ◇ 者：**刻本俗寫／異體**（如 鉄/鐡、説/說、処/處），多為**同字異形，非異文**；",
        "\u3000· 逐书俗字表须按**各刻件自身**建（地区、年代不同则用字不同），不可用通用规范字表替代。",
    ]
    final = []
    cur = None
    ins = False
    for ln in out:
        s = ln.strip()
        if s.startswith("差異合計 "):
            final.append(global_line)
            continue
        mv = RE_VOL_HDR.match(s) or RE_VOL_SEC.match(s)
        if mv:
            cur = int(mv.group(1))
            final.append(ln)
            continue
        ms = re.match(r"^\u3000差異 (\d+) 條（異文 (\d+)／整理本缺 (\d+)／整理本多 (\d+)）$", ln)
        if ms and cur in per_new:
            n_all, n_yw, n_lack, n_more, n_warn, n_sushi = per_new[cur]
            final.append("\u3000差異 %d 條（異文 %d〔待核 %d／俗寫 %d〕／整理本缺 %d／整理本多 %d）"
                         % (n_all, n_yw, n_warn, n_sushi, n_lack, n_more))
            continue
        final.append(ln)
        if not ins and s.startswith("大缺口"):
            final.extend(legend_add)
            ins = True
    text = "\n".join(final)

    print("── 缺陷② 校记重构 " + "─" * 50)
    print("   異文分桶：")
    tot_yw = sum(v for k, v in stat.items()
                 if k not in ("整理本缺", "整理本多"))
    for k, v in stat.most_common():
        print("      %-14s %7d  (%.2f%% of 異文)" % (k, v, 100 * v / max(1, tot_yw)))
    print("   剔除伪異文 %d 条；保留 %d 条（⚠待核 %d、◇俗寫 %d）"
          % (stat["字形差异"], tot_yw - stat["字形差异"],
             stat["OCR误识简体"], stat["俗体"]))
    print("   整理本缺 %d／整理本多 %d（不变）"
          % (sum(v["整理本缺"] for v in vol_stat.values()),
             sum(v["整理本多"] for v in vol_stat.values())))
    print("   新全局行：", global_line)
    # 自检：重解析新文本
    n_yw2 = sum(1 for l in text.split("\n")
                if l.strip().startswith("刻第") and "↔整理本" in l)
    n_rem = sum(1 for l in text.split("\n")
                if l.strip().startswith("刻第") and "整理本缺「" in l)
    n_add = sum(1 for l in text.split("\n")
                if l.strip().startswith("刻第") and "整理本多「" in l)
    ok = (n_yw2 == tot_yw - stat["字形差异"] and n_rem == all_lack and n_add == all_more)
    print("   自检：新文件 異文 %d／缺 %d／多 %d　⇒ %s"
          % (n_yw2, n_rem, n_add, "✔ 一致" if ok else "✗ 不一致"))
    if not dry:
        os.makedirs(BACKUP, exist_ok=True)
        shutil.copy2(KAOJI, os.path.join(BACKUP, os.path.basename(KAOJI)))
        tmp = KAOJI + ".tmp"
        open(tmp, "w", encoding="utf-8", newline="").write(text)
        os.replace(tmp, KAOJI)
        print("   ✔ 已备份并替换：", KAOJI)
    return stat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正写盘（默认 dry-run）")
    a = ap.parse_args()
    print("=" * 78)
    print("D-⑥ 修已交付缺陷  %s" % ("【APPLY】" if a.apply else "【DRY-RUN】"))
    print("=" * 78)
    fix_body(dry=not a.apply)
    print()
    fix_kaoji(dry=not a.apply)
    print()
    if not a.apply:
        print("（dry-run：未改动任何文件。加 --apply 执行）")
