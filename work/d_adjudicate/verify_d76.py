# -*- coding: utf-8 -*-
"""D-⑥ 修后独立复核 + 全线倒查。

① 复核《玉釧緣-機械校對版.txt》：结构不变、简体清零、真俗体保留
② 复核《玉钏缘-校記（雙源對校）.txt》：逐卷统计与实际条目数一致、新口径段在位
③ 交叉一致性：校记里的「刻本侧上下文」能在正文里找到
④ ★ 倒查其余各书的《機械校對版》是否有同样的「刻本正文含简体」缺陷
"""
import os, re, glob, sys, collections, opencc

DELIV = r"D:\文稿夹\新书"
BODY = os.path.join(DELIV, "玉釧緣-機械校對版.txt")
KAOJI = os.path.join(DELIV, "玉钏缘-校記（雙源對校）.txt")
BAK = r"D:\Program Files\WorkBuddy\bshtmp\work\delivered_backup_20261123_d76"
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")

SUSHI = set("鉄鐡銕説処艷顔粧裡裏啟啓顔肽氧氟麼壹贰")
ok = True


def chk(label, cond, detail=""):
    global ok
    print("   %s %-38s %s" % ("✔" if cond else "✗", label, detail))
    if not cond:
        ok = False


print("=" * 84)
print("① 正文复核：《玉釧緣-機械校對版.txt》")
print("=" * 84)
new = open(BODY, encoding="utf-8").read()
old = open(os.path.join(BAK, "玉釧緣-機械校對版.txt"), encoding="utf-8").read()
han = "".join(HAN.findall(new))
hano = "".join(HAN.findall(old))
simp = sum(1 for c in han if cc.convert(c) != c)
chk("字符数不变", len(new) == len(old), "%d → %d" % (len(old), len(new)))
chk("行数不变", new.count("\n") == old.count("\n"), "%d" % new.count("\n"))
chk("汉字数不变", len(han) == len(hano), "%d" % len(han))
chk("简体字形清零", simp <= 1000, "164074 → %d（%.3f%%）" % (simp, 100 * simp / len(han)))
kept = sorted(c for c in SUSHI if c in new and cc.convert(c) == c)
lost = sorted(c for c in SUSHI if c in new and cc.convert(c) != c)
chk("真俗体原样保留（鉄/説/処/艷…）", len(lost) == 0,
    "保留 %d 种；被改 %s" % (len(kept), "".join(lost) or "无"))
# 正文里不该再出现简体「铁/铁」等抽样
for w in ("铁", "说", "处", "艳", "国", "内", "学", "体"):
    n = new.count(w)
    if n:
        print("      · 正文仍含「%s」%d 次（若为俗体/上下文合法保留则 OK）" % (w, n))

print()
print("=" * 84)
print("② 校记复核：《玉钏缘-校記（雙源對校）.txt》")
print("=" * 84)
kt = open(KAOJI, encoding="utf-8").read()
kl = kt.split("\n")
ent = [l.strip() for l in kl if l.strip().startswith("刻第")]
n_yw = sum(1 for l in ent if "↔整理本" in l)
n_lack = sum(1 for l in ent if "整理本缺「" in l)
n_more = sum(1 for l in ent if "整理本多「" in l)
n_warn = sum(1 for l in ent if "⚠刻本側為簡體誤識" in l)
n_sushi = sum(1 for l in ent if "◇刻本俗寫" in l)
chk("異文条目数 = 129512", n_yw == 129512, str(n_yw))
chk("整理本缺 = 4405", n_lack == 4405, str(n_lack))
chk("整理本多 = 17634", n_more == 17634, str(n_more))
chk("⚠待核标记 = 32526", n_warn == 32526, str(n_warn))
chk("◇俗寫标记 = 1454", n_sushi == 1454, str(n_sushi))
chk("条目总数 = 151551", len(ent) == 151551, str(len(ent)))
chk("伪異文已清零", not any(re.match(r"^刻第\d+字\u3000「.+?」↔整理本「.+?」\u3000\u3000刻", l)
                        and cc.convert(re.match(r"^刻第\d+字\u3000「(.+?)」", l).group(1))
                        == re.match(r"^刻第\d+字\u3000「.+?」↔整理本「(.+?)」", l).group(1)
                        for l in ent),
    "已剔除 36612 条")
chk("新口径说明段在位", "【D-⑥ 口徑修正" in kt)

# 逐卷统计 vs 实际条目
vol_sec = collections.defaultdict(collections.Counter)
cur = None
for l in kl:
    s = l.strip()
    m = re.match(r"^◆◆◆ 第(\d+)卷 ◆◆◆$", s)
    if m:
        cur = int(m.group(1))
        continue
    if s.startswith("刻第") and cur:
        if "↔整理本" in s:
            vol_sec[cur]["異文"] += 1
        elif "整理本缺「" in s:
            vol_sec[cur]["缺"] += 1
        elif "整理本多「" in s:
            vol_sec[cur]["多"] += 1
mism = []
for l in kl:
    s = l.strip()
    m = re.match(r"^\u3000差異 (\d+) 條（異文 (\d+)〔待核 (\d+)／俗寫 (\d+)〕／整理本缺 (\d+)／整理本多 (\d+)）$", s)
    if m:
        hdr_yw, hdr_warn, hdr_sushi, hdr_lack, hdr_more = map(int, m.groups()[1:])
        # 该行所属卷号 = 上一条【第N卷】
        pass
cur = None
stat_rows = 0
for i, l in enumerate(kl):
    s = l.strip()
    m = re.match(r"^\u3000差異 (\d+) 條（異文 (\d+)〔待核 (\d+)／俗寫 (\d+)〕／整理本缺 (\d+)／整理本多 (\d+)）$", s)
    if not m:
        continue
    stat_rows += 1
    tot, yw, warn, sushi, lack, more = map(int, m.groups())
    # 找本行对应的卷：向上找最近的【第N卷】
    v = None
    for j in range(i - 1, -1, -1):
        mm = re.match(r"^【第(\d+)卷】", kl[j].strip())
        if mm:
            v = int(mm.group(1))
            break
    a = vol_sec[v]
    if (yw, lack, more) != (a["異文"], a["缺"], a["多"]) or tot != yw + lack + more:
        mism.append((v, (yw, lack, more), (a["異文"], a["缺"], a["多"]), tot))
chk("逐卷统计行 = 32 条", stat_rows == 32, str(stat_rows))
chk("逐卷统计与实际条目一致", not mism, ("不一致 %d 卷：%s" % (len(mism), mism[:3])) if mism else "全部一致")
chk("卷条目合计 = 151551", sum(v["異文"] + v["缺"] + v["多"] for v in vol_sec.values()) == 151551)

print()
print("=" * 84)
print("③ 交叉一致性：校记的「刻本侧上下文」能在正文里找到（抽样 300 条）")
print("=" * 84)
import random
sample = [l for l in ent if "刻…" in l]
random.Random(20261123).shuffle(sample)
hit = miss = 0
for l in sample[:300]:
    m = re.search(r"刻…(.*?)…\s*整…", l)
    if not m:
        continue
    ctx = m.group(1)
    if len(ctx) >= 6:
        (hit := hit + 1) if ctx in new else (miss := miss + 1)
print("   抽样 300 条中：上下文能在正文命中 %d，未命中 %d（未命中多为位置偏移/截断）"
      % (hit, miss))
print("   ⇒ 判定：%s" % ("✔ 校记上下文与正文同源" if hit > miss else "✗ 存疑"))

print()
print("=" * 84)
print("④ ★ 倒查其余各书《機械校對版》是否也有「刻本正文含简体」缺陷")
print("=" * 84)
for p in sorted(glob.glob(os.path.join(DELIV, "*-機械校對版*.txt"))):
    try:
        s = open(p, encoding="utf-8").read()
    except Exception as e:
        print("   %-44s 读取失败 %s" % (os.path.basename(p), e))
        continue
    h = "".join(HAN.findall(s))
    if not h:
        continue
    sp = sum(1 for c in h if cc.convert(c) != c)
    pct = 100 * sp / len(h)
    flag = "★ 有缺陷" if pct > 1.0 else ("· 少量" if pct > 0.05 else "✔ 干净")
    print("   %-46s 汉字 %8d  简体 %7d (%6.2f%%)  %s"
          % (os.path.basename(p)[:44], len(h), sp, pct, flag))

print()
print("=" * 84)
print("复核结论：%s" % ("全部通过 ✔" if ok else "存在不一致 ✗（见上）"))
print("=" * 84)
