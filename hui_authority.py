# -*- coding: utf-8 -*-
"""回目权威化 + 版心噪声剔除（生成阶段用）。

依据 work/hui_final_seq.json（起始页 -> 回号），由三源交叉验证确定：
    正文回目行 + 目录七言联句 + 版心回号观测，24/33 区间票压倒性吻合，
    且无任何区间出现 >=3 票的错误支持。

功能
----
1. `fix_hui_numbers`：把全书所有「第X回」改写为权威回号
   - 回目起始页的标题行 -> 权威回号，且独立成行（不加标点）
   - 版心带（页首/页尾 4 行）-> 规整为该页所属回号
   - 正文中的提及 -> 保留
2. `strip_banxin`：剔除版心行（书名+卷次+回号的三行版心）
   这些是页眉页脚，不属于正文
"""
import os, re, json, collections

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")
# 版心回号常被噪声包裹：「田第二十九回」「然11回」「一百元十1」
RE_HUI_IN = re.compile(r"第[0-9一二三四五六七八九十百零两]{1,4}回")
BANDS = 4

# 版心行的形态：含「生花/筆生花」+「捲/卷」，或纯「XX回」在版心带
RE_SHUMEI_SHU = re.compile(r"(筆生花|生花|繡像|綉像|像筆生花)")
RE_JUAN = re.compile(r"^[捲卷]?([0-9一二三四五六七八九十]+)[捲卷]?$")

# 中文数字 -> 阿拉伯数字（用于把版心里的「第X回」解析成数字）
_CN_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9}


def cn_to_int(s):
    """中文数字 -> int；无法解析返回 -1。"""
    if not s:
        return -1
    if s.isdigit():
        return int(s)
    if "百" in s:
        a, b = s.split("百")
        hi = _CN_DIG.get(a, 1) if a else 1
        return hi * 100 + (cn_to_int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        hi = _CN_DIG.get(a, 1) if a else 1
        lo = _CN_DIG.get(b, 0) if b else 0
        return hi * 10 + lo
    v = 0
    for c in s:
        if c not in _CN_DIG:
            return -1
        v = v * 10 + _CN_DIG[c]
    return v

_hui_cache = None
_hui_starts = None
_hui_vals = None


def load_map(path=None):
    """返回 (起始页列表, 回号列表)，按页二分查找所属回号。

    历史坑：用 dict 展开「起始页 -> 该页所属回号」时，末卷的区间终点
    写成 10**9，range(lo, 10**9) 直接 MemoryError 拖垮整条流水线。
    现改为「有序起点 + bisect」，O(log n) 查找、零额外内存。
    """
    global _hui_cache, _hui_starts, _hui_vals
    if _hui_cache is not None:
        return _hui_cache
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "work", "hui_final_seq.json")
    if not os.path.exists(path):
        _hui_cache = ([], [])
        _hui_starts, _hui_vals = [], []
        return _hui_cache
    seq = json.load(open(path, encoding="utf-8"))
    items = sorted((int(x["page"]), int(x["hui"])) for x in seq)
    _hui_starts = [p for p, _ in items]
    _hui_vals = [h for _, h in items]
    _hui_cache = (_hui_starts, _hui_vals)
    return _hui_cache


def hui_of_page(pno):
    """该页所属的回号；不在任何区间内返回 None。"""
    import bisect
    starts, vals = load_map()
    if not starts:
        return None
    i = bisect.bisect_right(starts, int(pno)) - 1
    if i < 0:
        return None
    return vals[i]


def starts_of(hui):
    """该回号的起始页；找不到返回 None。"""
    starts, vals = load_map()
    for p, h in zip(starts, vals):
        if h == int(hui):
            return p
    return None


_patch_titles_cache = None


def _load_patch_titles():
    """载入**权威回目位置表** work/hui_patch.json -> {页号: {单元下标: 回号}}

    为什么用它而不用别的判据
    ------------------------
    早期有三套并行判据（`_is_title_unit` 常规判据 / `hui_restore.py` 六层恢复
    计划 / 手工补丁 `hui_patch.json`），三者互相打架，产出 32 回里混进 7 个
    重复回目：

      * 回1  p12（真回目） vs p37（**卷首页**的版心回号）——两套判据都认为
        自己是回目行，谁也没赢；
      * 回2  p49（真，patch 改写自 raw '第一回'） vs p51（恢复计划 L4 拿到
        的 '妖11回'，其实是**第二卷卷首**的版心）；
      * 回15/回28  补丁用 insert 补行，而恢复计划判成 L6「无载体」又插了
        一行 -> 同页双写。

    `hui_patch.json` 是**离线人工核对过**的结果：32 回，每回给出确切的
    (页号, 单元下标)，直接覆盖 32/32。它是唯一权威源。

    补丁的 `insert` 下标语义
    ----------------------
    `hui_patch_apply.apply_patch` 先 replace（不改下标）再 insert（按下标从大
    到小）。insert 的下标是**插入后的新行位置**（新行占该下标，原行被顶到
    +1），所以补丁下标在 apply_patch 之后**直接可用**，无需换算。
    实测 32 页中 29 页纯 replace、3 页纯 insert，无混合情形。
    """
    global _patch_titles_cache
    if _patch_titles_cache is not None:
        return _patch_titles_cache
    path = os.path.join(os.path.dirname(__file__), "work", "hui_patch.json")
    out = {}
    if os.path.exists(path):
        try:
            raw = json.load(open(path, encoding="utf-8"))
        except Exception:
            raw = {}
        for pno, ent in raw.items():
            d = {}
            for key in ("replace", "insert"):
                for item in (ent.get(key) or []):
                    try:
                        idx = int(item[0])
                    except Exception:
                        continue
                    m = RE_HUI.match(str(item[1]).strip())
                    if not m:
                        continue          # 联句等非回号行
                    v = cn_to_int(m.group(1))
                    if v > 0:
                        d[idx] = v
            if d:
                out[int(pno)] = d
    _patch_titles_cache = out
    return out


def _patch_hui_set():
    """补丁覆盖的全部回号集合。"""
    s = set()
    for d in _load_patch_titles().values():
        s.update(d.values())
    return s


def patch_title_indices(pno, n=None):
    """该页补丁指定的回目标题行下标（apply_patch 之后的位置）。

    供**标点推理阶段**把这些行设为「硬边界」——
    否则模型会把「第X回」并进前面的散文段，导致单元序列被合并、
    补丁下标整体失效（实测 32 处全部失配，见 diag_patch_shift.py）。
    """
    pmap = _load_patch_titles().get(int(pno)) or {}
    idxs = sorted(pmap.keys())
    if n is not None:
        idxs = [i for i in idxs if 0 <= i < n]
    return idxs


_restore_plan_cache = None


def _load_restore_plan():
    """载入《回目标题行恢复计划》（work/hui_restore_plan.json）。

    该计划由 hui_restore.build_plan() 离线生成，格式：
        {"<回号>": [层级, 页号, 单元下标]}
    层级 L1=纯回号行 L2=版心回号行 L3=误识回号行
          L4=相邻页误识行 L5=缺字残缺行 L6=无载体（首位插入）
    """
    global _restore_plan_cache
    if _restore_plan_cache is not None:
        return _restore_plan_cache
    path = os.path.join(os.path.dirname(__file__), "work",
                        "hui_restore_plan.json")
    if not os.path.exists(path):
        _restore_plan_cache = {}
        return _restore_plan_cache
    try:
        raw = json.load(open(path, encoding="utf-8"))
    except Exception:
        _restore_plan_cache = {}
        return _restore_plan_cache
    plan = {}
    for k, v in raw.items():
        try:
            plan[int(k)] = (v[0], int(v[1]), v[2])
        except Exception:
            continue
    _restore_plan_cache = plan
    return plan


def cn_to_int(d):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total, section, number = 0, 0, 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            unit = U[ch]
            if unit == 10:
                section += (number if number else 1) * 10
                # BUG 修复：「十」分支用掉 number 后必须清零，
                # 否则「二十」= 20(累加) + 2(残留) = 22，回号整体错位。
                number = 0
            else:
                section += number * unit
                number = 0
            total += section
            section = 0
    return total + section + number


def int_to_cn(n):
    D = "零一二三四五六七八九"
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    s = D[n // 100] + "百"
    r = n % 100
    if r == 0:
        return s
    if r < 10:
        return s + "零" + D[r]
    return s + int_to_cn(r)


def is_shumei_unit(text, idx, n):
    """判断该 unit 是否属于版心（页眉页脚）。

    实测（diag_banxin_pos.py）：版心三元组恒定占据**页尾最后 3 个单元**，
    顺序为 [书名款, 卷次, 回号]（OCR 常把三者各自误识成怪字符串，如
    「縮值華生花 / 泰一 / 葉尺回」）。因此**位置是主判据，形态只是辅证**：
    纯形态匹配（要求出现「第X回」）会漏掉绝大多数版心回号
    （实测 139 个回号单元中仅 66 个能被 RE_HUI 匹配上）。
    """
    if idx >= BANDS and idx < n - BANDS:
        return False
    s = text.strip()
    if not s or len(s) > 16:
        return False
    # 书名款 / 卷次行 / 回号行
    if RE_SHUMEI_SHU.search(s):
        return True
    if RE_JUAN.match(s) and len(s) <= 4:
        return True
    if RE_HUI.search(s) and len(s) <= 10:
        return True
    return False


def is_banxin_tail(idx, n, tail=3):
    """页尾版心带判定（位置判据）。

    版心三元组 = [书名款, 卷次, 回号]，恒在页尾最后 3 个单元。
    但要注意：正文末句偶尔也在这个位置（如 p451 页尾是韵文收句），
    故需与形态辅证结合，见 _banxin_tail_decide。
    """
    return idx >= n - tail


def _banxin_tail_decide(units, n):
    """判定本页哪些单元属于版心（书眉页脚）。

    实测版式（diag_shu_left.py / diag_banxin_pos.py）
    --------------------------------------------------
    版心三元组 = [書名款, 卷次, 回号]，但**位置不固定**：
      * 多数页在**页尾**最后 3 个单元（p320: 縮值華生花/泰一/葉尺回）
      * 部分页在**页首**（p12: 竊像筆生花捲；p263: 情榮擊生花捲一第士回 三元组挤一行）
      * 也可能夹在页中（p234: ui=72 「筆生花」）
    因为 OCR 会把版心行误识成怪字符串（「葉尺回」「第子士回」…），
    纯形态匹配必漏，纯位置匹配也漏。

    可靠锚点是**書名款行**（含「生花」「繡像」等），它在任何位置都能认出来。
    因此策略：
      1. 全页扫描，找出所有含书名款的单元 -> 锚点集合 A
      2. 每个锚点连同其前后 1 个单元、以及同一行内已并入的书名/卷次/回号 -> 剔除
      3. 另外把「能匹配第X回且距页尾 <= 4」的单元也剔除（无书名款时的退化路径）
    """
    if n <= 0:
        return set()
    drop = set()
    texts = []
    for i in range(n):
        it = units[i]
        t = it[0] if isinstance(it, (list, tuple)) else it
        texts.append(str(t).strip())

    # 1) 找书名款锚点
    anchors = [i for i, t in enumerate(texts)
               if RE_SHUMEI_SHU.search(t) and len(t) <= 16]

    def _is_title_with_verse(i):
        """i 位置的回号行，其下一行是七言联句 -> 是回目标题行。"""
        if i + 1 >= n:
            return False
        nxt = texts[i + 1].strip()
        if not nxt or len(nxt) != 7:
            return False
        return not RE_HUI.match(nxt)

    for i in anchors:
        drop.add(i)
        # 版心三元组 = [書名款, 卷次, 回号]，锚点后**连续 2 个单元**属版心。
        #   p25:  u0=蜥無斑生花 / u1=捲一   / u2=第一回
        #   p759: u119=鐵懷華生花 / u120=養三 / u121=第三十回
        # 不能要求紧邻单元形态严格（OCR 常把「捲三」误识成「養三」），
        # 否则会漏掉整组三元组。但也不能无脑连删 2 行 —— p12 的真回目在 u9，
        # 距锚点 u0 有 9 个单元，安全；真正的风险是锚点后紧跟真回目。
        # 折中：向后连删 2 行，但要求其中**至少一行形态像版心**
        #       （回号行 或 短行），否则只删 1 行。
        cand = []
        for k in (i + 1, i + 2):
            if k >= n:
                break
            tk = texts[k]
            if not tk or len(tk) > 12:
                break
            cand.append(k)
        strong = [k for k in cand
                  if RE_HUI.match(texts[k]) or len(texts[k]) <= 5]
        for k in (cand if strong else cand[:1]):
            drop.add(k)
        # 锚点前 1 个单元也可能是版心残片
        if i > 0:
            drop.add(i - 1)
        # 同一行内可能已含卷次与回号（「情榮擊生花捲一第士回」），整行剔除
        if RE_HUI.search(texts[i]):
            drop.add(i)
        # 版心回号被噪声包裹的情形：「田第二十九回」（p1126 u107）
        if RE_HUI_IN.search(texts[i]):
            drop.add(i)

    # 2) 退化路径：**只**在锚点附近（±3）才把「第X回」单元剔除，
    #    否则会误删真正的回目标题行（p12 u9 距锚点 u0 有 9 个单元）。
    #
    #    v4 切分后新增：页首/页尾的**版心行**可能被切成长单元
    #    （如 p822 idx0「第一十回上鑑奴在那」= 回号+卷次+书名款 混排），
    #    旧的长度上限 12 会漏掉。这里放宽到 24 字，
    #    但仍要求它位于页首/页尾附近（版心的位置特征）。
    #
    #    **关键**：判定「回目标题行」必须优先于「版心剔除」。
    #    实测（底稿 v2）：
    #      p12  idx8  「第一回」+ 下一行「藏神明瑞宮誦秀」(联句) -> 回目标题
    #      p20  idx100「第一回」+ 下一行无联句 + 前一行含书名款   -> 版心
    #    所以先算「回目标题行集合」，再剔除版心，且不碰该集合。
    title_idx = set()
    for i in range(n):
        t = texts[i]
        if not t or not RE_HUI.match(t):
            continue
        m = RE_HUI.match(t)
        if len(t[m.end():].strip()) >= 3:
            continue                      # 同行有实词 -> 混排，非回目标题
        if _is_title_with_verse(i):
            title_idx.add(i)

    if anchors:
        near = set()
        for a in anchors:
            for k in range(max(0, a - 3), min(n, a + 4)):
                near.add(k)
        for i in near:
            if i in title_idx:
                continue
            if RE_HUI.match(texts[i]) and len(texts[i]) <= 24:
                drop.add(i)
    else:
        # 无书名款锚点：退回「页尾附近」的位置判据
        for i in range(max(0, n - 5), n):
            if i in title_idx:
                continue
            if RE_HUI.match(texts[i]) and len(texts[i]) <= 12:
                drop.add(i)

    # 2b) 页首/页尾的版心行（v4 切分后新增）
    #
    #     实测版式（底稿 v2）：
    #       版心模式 A：  「莊條華生花裴三」  +  下一行「第九回」   <- 页尾
    #       版心模式 B：  「權集年生花捲二一」+  下一行「第十一回」 <- 页首
    #       回目标题行：  「第十一回」+ 下一行是**七言联句**
    #                     「龍心輾轉一沉吟」
    #
    #     区分判据（唯一可靠）：
    #       * 下一行是七言联句（7 字且非回号）-> 回目标题，**保留**
    #       * 下一行是回号/短行/空 -> 版心，**剔除**
    #       * 同行回号后还有实词（tail>=3）-> 版心混排行，**剔除**
    #
    #     另：回号行**前面**紧邻含书名款的行，也是版心（模式 A/B 的锚点）
    for i in list(range(0, min(2, n))) + list(range(max(0, n - 3), n)):
        t = texts[i]
        if i in drop or not t:
            continue
        m = RE_HUI.match(t)
        if not m:
            continue
        tail = t[m.end():].strip()
        if len(tail) >= 3:
            # 同行含实词 -> 版心混排行
            drop.add(i)
        elif not tail:
            if _is_title_with_verse(i):
                continue          # 回目标题行，保留
            # 下一行不是联句 -> 版心回号
            # 但若**本行前面**紧邻含书名款的行，更可能是版心
            prev_has_shu = False
            for j in range(max(0, i - 2), i):
                if RE_SHUMEI_SHU.search(texts[j]) and len(texts[j]) <= 16:
                    prev_has_shu = True
                    break
            if prev_has_shu:
                drop.add(i)

    # 3) 单独的卷次行（形如「捲一」「捲！」）只在紧邻书名款时才剔除
    for i in range(n):
        if i in drop:
            continue
        if RE_JUAN.match(texts[i]) and len(texts[i]) <= 4:
            if any(abs(i - a) <= 2 for a in anchors):
                drop.add(i)
    return drop


def process(pages, drop_shumei=True):
    """pages: [(page_no, [(text, punct), ...]), ...]

    返回同结构：
      * 回目号被改写为权威值
      * 版心行被剔除（可选）

    回目行与版心的区分（实测结论）
    ------------------------------
    - **版心三元组** [書名款, 卷次, 回号] 位置不固定（页尾/页首/页中），
      靠「書名款」锚点定位，整组剔除。这是「重复回目」的主要来源。
    - **回目标题行** 在该回**起始页**的靠前位置（「第X回」+ 七言联句），
      用权威回号改写并独立成行。
    - **目录页**（一页列出多个「第X回」）中的回号是目录条目，整页剔除。
    - 页中出现的「第X回」= 正文中的提及（如「看第三回便知」），保留原样。
    """
    load_map()
    out = []
    n_fixed = 0
    n_drop = 0
    n_title = 0
    n_toc = 0
    n_dup = 0
    n_promote = 0
    n_inserted = 0
    n_suppress = 0
    seen_titles = set()          # 已由常规路径写出的回号
    restored = set()          # 已由恢复计划写好的回号
    restored_rows = set()     # (页号, 单元下标) —— 恢复计划写回的位置
    patch_rows = {}           # (页号, 单元下标) -> 回号  —— 权威补丁写回的位置
    patch_titles = _load_patch_titles()
    patch_hui = _patch_hui_set()
    n_patch = 0
    for pno, units in pages:
        n = len(units)
        target = hui_of_page(int(pno))

        # 1) 版心带要剔除的索引
        drop_idx = _banxin_tail_decide(units, n) if drop_shumei else set()

        # 1a) **权威补丁**指定回目标题行（v7：唯一权威源）
        #
        # work/hui_patch.json 是离线人工核对过的结果：32 回，每回给出确切
        # (页号, 单元下标)，覆盖 32/32。它享有最高优先级：
        #   * 豁免版心剔除（drop_idx）
        #   * 强制独立成行、无标点
        #   * 占用该回号 —— 其它页（尤其**卷首页**的版心回号）再出现
        #     同一回号一律丢弃，从而消除「卷首重出」造成的重复回目。
        #
        # 早期三套并行判据（常规 `_is_title_unit` / 六层恢复计划 / 补丁）
        # 互相打架，实测产出 32 回里混进 7 个重复：
        #   回1 p12(真) vs p37(卷首页版心) / 回2 p49(真) vs p51(卷首版心)
        #   回15/回28 补丁 insert 与恢复计划 L6 各插一行 -> 同页双写。
        pmap = patch_titles.get(int(pno)) or {}
        for idx, hv in sorted(pmap.items()):
            hit = None
            if 0 <= idx < n:
                t = str(units[idx][0] if isinstance(units[idx], (list, tuple))
                        else units[idx]).strip()
                m = RE_HUI.match(t)
                if m and cn_to_int(m.group(1)) == hv:
                    hit = idx
            if hit is None:
                # 兜底：补丁下标失效（标点推理合并了单元，或 verse_layer
                # 切分了韵文）-> 在本页找同号纯行，取**最接近**补丁下标者。
                #
                # v7 修正：旧实现里 `if idx >= n: continue` 会直接跳过，
                # 导致 13/32 处补丁连兜底都没走（实测 build 只写回 18 处）。
                for _k, _it in enumerate(units):
                    _t = str(_it[0] if isinstance(_it, (list, tuple))
                             else _it).strip()
                    _m = RE_HUI.match(_t)
                    if not _m:
                        continue
                    if cn_to_int(_m.group(1)) != hv:
                        continue
                    if hit is None or abs(_k - idx) < abs(hit - idx):
                        hit = _k
                if hit is None:
                    continue
                idx = hit
            units[idx] = ["第%s回" % int_to_cn(hv), ""]
            drop_idx.discard(idx)
            patch_rows[(int(pno), idx)] = hv
            n_patch += 1

        # 1b) **按《回目标题行恢复计划》应用回目行**（补丁未覆盖时的兜底）
        #
        # 背景：回目标题行在底稿里从来不是干净的一行「第X回」，而是各种
        # 被 OCR 弄坏的形态（见 hui_restore.py 的实测清单）：
        #     '第十二'(丢回字) / '葉十川回'(三->川) / '第二吉一回'(十->吉)
        #     '然11回'(二->11) / '第二於四回'(十->於) / '笨三十回'(第->笨)
        #     '第三十二一'(回->一) / (回28 完全无载体)
        # 因此 `_is_title_unit`（要求整行严格是「第X回」）对它们全部失配，
        # 结果成品只有 31 个回目，缺第 13 回。
        #
        # 恢复计划由 hui_restore.build_plan() 依据「权威回号映射」离线算出，
        # 给出每一回该用哪一行（或在起始页首位插入）。
        # **补丁已覆盖的回号一律跳过** —— 否则两套判据会在同一回上各写
        # 一行（实测回2：p49 真回目 + p51 卷首版心 -> 重复）。
        plan = _load_restore_plan()
        if plan:
            for hui, (lvl, hpno, hidx) in plan.items():
                target_h = int(hui)
                if target_h in patch_hui:
                    continue          # 补丁已负责 -> 跳过，避免双写
                if hpno != int(pno):
                    continue          # 载体不在本页
                if target_h in restored:
                    continue          # 已恢复过
                if lvl == "L6":
                    # 无载体：在起始页首位插入回目标题行
                    units.insert(0, ["第%s回" % int_to_cn(target_h), ""])
                    n = len(units)
                    drop_idx = _banxin_tail_decide(units, n) if drop_shumei else set()
                    restored.add(target_h)
                    restored_rows.add((int(pno), 0))
                    n_promote += 1
                    n_inserted += 1
                    continue
                # 按**原文**定位载体行（不能用绝对下标：build_book4 在
                # 调用 process 之前会先跑 hui_patch_apply.apply_patch，
                # 该补丁会 insert 单元，导致下标整体偏移）。
                loc = hidx
                if not isinstance(loc, str):
                    loc = ""
                loc = loc.strip()
                hit = None
                if loc:
                    for _k, _it in enumerate(units):
                        _t = str(_it[0] if isinstance(_it, (list, tuple))
                                 else it).strip()
                        if _t == loc:
                            hit = _k
                            break
                if hit is None:
                    continue          # 载体行已不在（补丁改写了它）
                # 写入回目标题行
                units[hit] = ["第%s回" % int_to_cn(target_h), ""]
                restored.add(target_h)
                restored_rows.add((int(pno), hit))
                n_promote += 1
                n_inserted += 1
                # 同页上可能还有**另一个**「第X回」纯行（实测回5 的 p159
                # 上 ui1 与 ui50 都是「第五回」）。恢复计划已指定唯一一行，
                # 其余同号纯行必须抑制，否则产出重复回目。
                for _k, _it in enumerate(units):
                    if _k == hit:
                        continue
                    _t = str(_it[0] if isinstance(_it, (list, tuple))
                             else _it).strip()
                    _m = RE_HUI.match(_t)
                    if _m and cn_to_int(_m.group(1)) == target_h:
                        units[_k] = ["", ""]     # 空行 -> 后续过滤
                        n_suppress += 1

        # 2) 目录页判定：一页内出现 >= 6 个「第X回」起始单元 -> 目录页
        n_hui_rows = sum(1 for it in units
                         if RE_HUI.match(str(it[0] if isinstance(it, (list, tuple))
                                             else it).strip()))
        is_toc = n_hui_rows >= 6

        new_units = []
        for ui, (text, pu) in enumerate(units):
            s = text.strip()

            # 3) 版心：直接剔除
            if ui in drop_idx:
                n_drop += 1
                continue

            m = RE_HUI.search(text)
            if not m:
                new_units.append((text, pu))
                continue

            # 4) 目录页的回目条目：整页剔除
            if is_toc:
                n_toc += 1
                continue

            # 5) 判定这是不是「回目标题行」
            #
            # 实测教训：回目标题行**不一定**在回起始页的页首。
            #   p598 ui=41 「第十六回」—— 第16回起始页，但标题行落在页中
            #   p759 ui=45 「第二十回」—— 第20回起始页，同理
            #   p444 ui=102「第十一1回」—— 第11回起始页，OCR 把「二」误识为「1」
            # 而页中偶发的「第X回」是正文提及（如「第三回李達先生…」，行内有实词）。
            #
            # 判据：整行以「第X回」开头 + 行内除回号外无实义文字 + 该页有权威回号。
            if (int(pno), ui) in restored_rows:
                # 已由恢复计划写回：原样输出（独立成行、无标点）
                new_units.append((text, ""))
                continue
            if (int(pno), ui) in patch_rows:
                # 已由**权威补丁**写回：原样输出（独立成行、无标点）
                new_units.append((text, ""))
                continue
            is_title = _is_title_unit(text, ui, n, target)
            if target is not None and is_title:
                # 同一回号在全书中只应出现一次（回目标题）。
                # 实测会出现重复：卷首重出（如 p37 又出「第一回」）、
                # 同页两处（如 p159 ui=1 与 ui=55 都是「第五回」）。
                # 规则：**保留第一次出现**（按页序），后续同回号的重复标题丢弃。
                #
                # v7：补丁已占用的回号，常规路径**一律不写**。
                # 否则卷首页的版心回号（如 p37 的「第一回」）会和补丁
                # 指定的真回目行撞车 —— 补丁表是权威源，常规判据只做兜底。
                if target in patch_hui or target in seen_titles:
                    n_dup += 1
                    continue
                seen_titles.add(target)
                nt = text[:m.start()] + ("第%s回" % int_to_cn(target)) + text[m.end():]
                if nt != text:
                    n_fixed += 1
                text = nt
                pu = ""          # 回目标题独立成行，不加标点
                n_title += 1
            if not text.strip():
                continue          # 被抑制的重复回目行
            new_units.append((text, pu))
        out.append((pno, new_units))

    print("  回目权威化: 补丁写回 %d 处, 标题行 %d 处改写, 恢复计划写回 %d 处"
          "(抑制重复 %d), 剔除版心行 %d 行, 目录条目 %d 行, 重复标题 %d 行"
          % (n_patch, n_title, n_promote, n_suppress, n_drop, n_toc, n_dup))
    return out


def _hui_start_set():
    """回目起始页集合（由 hui_final_seq.json 给出）。"""
    starts, _ = load_map()
    return set(starts)


def _is_hui_start_page(pno):
    starts, _ = load_map()
    return int(pno) in starts


def _is_title_unit(text, ui, n, hui_start):
    """是否为回目标题行。

    判据：
      1. 整行以「第X回」开头（RE_HUI.match 锚定行首）；
      2. 行内**除回号外几乎没有实义文字**——回目标题行就是一个孤立的「第X回」，
         而正文提及会带后续叙述（如「第三回李達先生…」，行长且含实词）；
      3. hui_start 非空（该页必须有权威回号）。
    """
    s = text.strip()
    if not s:
        return False
    if hui_start is None:
        return False
    if not RE_HUI.match(s):
        return False
    # 回号之后若还有实义文字，则更像正文提及
    m = RE_HUI.match(s)
    tail = s[m.end():].strip()
    if len(tail) >= 4:
        return False
    return True
