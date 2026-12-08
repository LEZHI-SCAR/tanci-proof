/**
 * D-⑪：以「用户人工判定」为标定集的 LLM 批量判读运行器
 *
 * 背景（D-⑪ 复盘结论）：
 *   ① 旧标定集（calib_items.json，138 条）的 truth 是**模型自己**的判定
 *      ⇒ 而模型与用户的一致率只有 42.1% ⇒ 用它选型等于拿错的尺子量。
 *   ② 旧 run_full.mjs 的 SYSTEM_V3 写成「写它的**本字（现代常用写法）**」，
 *      会把答案系统性推向 A（LLM 答 A 473 条中 327 条用户判反）⇒ 该轮 37.9% 无效。
 *   ③ 看图发现：红框里刻的**既可能是 A，也可能是 B，还可能是第三个字**
 *      （如 A=进 实刻「進」、A=閣 实刻「問」）⇒ prompt 必须允许「第三个字」。
 *
 * 用法：
 *   node run_user_calib.mjs --model glm-5.3-flash --variant zoom --prompt v5 --n 200 --conc 6
 *   node run_user_calib.mjs --model hy4std --variant zoom --prompt v5 --n 60 --conc 3
 *
 * 输出：work/d_adjudicate/llm_runs/USER_<model>_<variant>_<prompt>.tsv
 */
import fs from 'node:fs';
import path from 'node:path';
import { createWorkBuddyCloud } from '@tencent-ai/workbuddy-cloud-sdk';

const BASE = 'D:/Program Files/WorkBuddy/bshtmp';
const CLOUD = {
  endpoint: 'https://ycy-adjudicator.app.workbuddy.host',
  publishableKey: 'wbpk_DboLCdhyWu1NDS46DWxO56_8YNCOFYmupTPbDqf6WnrbKVxE5cEl0ep',
};

const argv = process.argv.slice(2);
const arg = (k, d) => {
  const i = argv.indexOf('--' + k);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : d;
};
const MODEL = arg('model', 'glm-5.3-flash');
const VARIANT = arg('variant', 'zoom');       // zoom | strip | both
const PROMPT_V = arg('prompt', 'v5');        // v5 | v6
const N = parseInt(arg('n', '0'), 10);
const IDS = arg('ids', '');
const CONC = parseInt(arg('conc', '6'), 10);
const OUTDIR = path.join(BASE, 'work', 'd_adjudicate', 'llm_runs');
const USER_TSV = arg('truth', 'C:/Users/27968/Downloads/judgment_batch_2026-11-24.tsv');
const ITEMS_TSV = path.join(BASE, 'work', 'd_adjudicate', 'items_zoom.tsv');
const ZOOMHI_TSV = path.join(BASE, 'work', 'd_adjudicate', 'zoom_hi.tsv');

function loadZoomHi() {
  const m = {};
  if (!fs.existsSync(ZOOMHI_TSV)) return m;
  const lines = fs.readFileSync(ZOOMHI_TSV, 'utf8').split('\n');
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const c = lines[i].split('\t');
    m[c[0]] = c[1];
  }
  return m;
}

/* ---------------- 数据装载 ---------------- */
function loadUserTruth() {
  const raw = fs.readFileSync(USER_TSV, 'utf8').replace(/^\uFEFF/, '');
  const lines = raw.split('\n');
  const head = lines[0].split('\t');
  const iId = head.indexOf('item_id'), iCh = head.indexOf('choice');
  const out = {};
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const c = lines[i].split('\t');
    out[c[iId]] = { truth: c[iCh], note: c[head.indexOf('note')] || '' };
  }
  return out;
}
const ZOOMHI = loadZoomHi();

function loadItems() {
  const lines = fs.readFileSync(ITEMS_TSV, 'utf8').split('\n');
  const head = lines[0].split('\t');
  const I = (n) => head.indexOf(n);
  const out = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const c = lines[i].split('\t');
    out.push({
      id: c[I('id')], tier: c[I('tier')], juan: c[I('juan')],
      dc: c[I('dc')], nc: c[I('nc')],
      ctx_k: c[I('ctx_k')], ctx_z: c[I('ctx_z')],
      zoom: c[I('zoom')] || null,
      strip: c[I('strip')] || null,
      hi: ZOOMHI[c[I('id')]] || null,
    });
  }
  return out;
}

/* ---------------- Prompt ---------------- */
const SYSTEM_V5 = [
  '你是清刻本（雕版/木版）古籍的校勘专家，专长辨认古刻字形，含俗体、异体、旧字形、避讳缺笔。',
  '铁律一：只依据图像中红框圈出的那个刻字本身来读，不依据上下文推测、不依据候选的字形想象。',
  '铁律二：刻本上刻的多是**俗写、异体、旧字形**（如 鉄/鐵、説/說、處/処、艷/豔、裡/裏），',
  '　　　　与现代规范字「长得不一样」是常态。见到与候选 A 长得不像，**不等于**就是 B。',
  '铁律三：红框里刻的可能是第三个字——既不是 A 也不是 B（例：A=进 而刻的是「進」；A=閣 而刻的是「問」）。',
  '　　　　这种情况照实写出你看到的那个字。',
  '铁律四：宁可答 U 也不要猜。字迹漫漶、被裁切、看不清时一律答 U。',
  '铁律五：只按指定格式输出，不解释。',
].join('\n');

const SYSTEM_V9 = [
  '你是清刻本古籍的校勘专家，专长辨认木刻汉字的字形（含俗体、异体、旧字形）。',
  '铁律一：只看图像里红框圈出的那个刻字本身，不靠上下文推测。',
  '铁律二：★**必须照刻本实际写的样子回答，用繁体字形回答。**',
  '　　　　刻本刻的是「粗」就写「粗」，不是「归」；刻的是「問」就写「問」，不是「阁」；',
  '　　　　刻的是「驗」就写「驗」，不是「聪」；刻的是「幹」就写「幹」，不是「乾」。',
  '　　　　**绝对不要把刻本上的繁体字换成简体字。**',
  '铁律三：见到与候选 A 长得不像，不等于就是 B——先写出你看到的那个字，再对照候选。',
  '铁律四：只按指定格式输出，不解释。',
].join('\n');

const SYSTEM_V8 = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻汉字的字形（含俗体、异体、旧字形）。',
  '铁律一：判断必须只看图像里红框圈出的那个刻字本身，不得靠上下文推测、不得靠候选的字形想象。',
  '铁律二：清刻本年代久远，刻的多是**俗写、异体、旧字形**，与现代规范字「长得不一样」是常态',
  '　　　　（如 鉄/鐵、説/說、處/処、艷/豔、裡/裏）。见到与候选 A 长得不像，不等于就是 B。',
  '铁律三：**必须给出 A 或 B，不要答 U。** 你必须尽力辨认红框里的那个字；',
  '　　　　即使只能猜到最接近的一个，也必须给出 A 或 B，并写出你读到的那个字。',
  '铁律四：只按指定格式输出，不解释。',
].join('\n');

const SYSTEM_V3 = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻汉字的字形（含俗体、异体、旧字形）。',
  '铁律一：判断必须只看图像里红框圈出的那个刻字本身，不得靠上下文推测、不得靠候选的字形想象。',
  '铁律二：清刻本年代久远，刻的多是**俗写、异体、旧字形**，与现代规范字「长得不一样」是常态',
  '　　　　（如 鉄/鐵、説/說、處/処、艷/豔、裡/裏）。见到与候选 A 长得不像，不等于就是 B。',
  '铁律三：宁可答 U 也不要猜。字迹漫漶、被裁切、看不清时一律答 U。',
  '铁律四：只按指定格式输出，不解释。',
].join('\n');

const SYSTEM_V7 = [
  '你是清刻本（雕版/木版）古籍的识字专家，专长辨认古刻字形，含俗体、异体、旧字形。',
  '铁律一：只依据图像里那个刻字本身来读，不依据上下文推测、不依据候选的字形想象。',
  '铁律二：刻本上刻的多是俗写、异体（旧字形），与现代规范字长得不一样是常态。',
  '　　　　　见到与候选 A 长得不像，不等于就是 B；照实写你看到的那个字。',
  '铁律三：宁可写 ？也不要猜。残缺、漫漶、看不清时一律写 ？。',
  '铁律四：只输出一个字（或一个问号），不要任何解释、不要标点。',
].join('\n');

const SYSTEM_V6 = [
  '你是清刻本古籍的校勘专家。你要回答一个非常具体的问题：',
  '**红框里刻的那个字，它的「本字」（即它是什么字）是什么？**',
  '',
  '要点：',
  '1. 只看图像里红框圈出的那个刻字，不要靠上下文猜。',
  '2. 刻本多为俗写异体，你只需说出「这是什么字」，不需纠结它用的是哪个规范写法。',
  '　 例：刻的是「鉄」→ 写「鉄」；刻的是「説」→ 写「説」；刻的是「云」（不是「雲」）→ 写「云」。',
  '3. 若刻的是「乾」而非「幹」、刻的是「回」而非「迴」，照实写。',
  '4. 若红框里刻的字与候选 A、B 都毫无关系（第三个字），也照实写出来。',
  '5. 看不清、残缺 → 写 ？。',
  '6. 只输出一个字（或一个问号），不要任何解释、不要标点。',
].join('\n');

function buildPromptV5(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】',
    hl(it.ctx_k),
    '',
    '【整理本上下文（仅供理解词义）】',
    hl(it.ctx_z),
    '',
    '【候选】',
    `　A（刻本 OCR 识别出的字）＝${it.dc}`,
    `　B（现代整理本正字）＝${it.nc}`,
    '',
    '【怎么判】',
    '第一步：把红框里的刻字**读出来**（保留它本来的写法，别换成规范字）。',
    '第二步：对照候选——',
    `· 读出来的字就是「${it.dc}」（哪怕写法是俗体异体）→ 答 A`,
    `· 读出来的字是「${it.nc}」，且与「${it.dc}」**不是同一个字** → 答 B`,
    '· 读出来的字与 A 是**同一个字的异体写法**（形异音同义同）→ 仍答 A',
    '· 读出来的字与 A、B 都不像（是第三个字）→ 答 U',
    '· 看不清、漫漶、被裁切 → 答 U',
    '',
    '【输出格式（严格照抄，只输出一行）】',
    'A <你读到的字>　或　B <你读到的字>　或　U <你读到的字或?>',
    '例：A 鉄　　例：B 鐵　　例：A 云　　例：U 進',
    '只输出一行，不要解释。',
  ].join('\n');
}
function buildPromptV6(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待读的那个字）】',
    hl(it.ctx_k),
    '',
    '【候选（只是参考，不要被它框住）】',
    `　A＝${it.dc}　　B＝${it.nc}`,
    '',
    '【任务】',
    '看图：红框圈出了刻本上的一个字。把它**读出来**（保留原写法）。',
    '只输出一个字，看不清就输出 ？。',
  ].join('\n');
}
function buildPromptV9(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】',
    hl(it.ctx_k),
    '',
    '【整理本上下文】',
    hl(it.ctx_z),
    '',
    '【候选】',
    `　A（刻本 OCR 识别出的字）＝${it.dc}`,
    `　B（现代整理本正字）＝${it.nc}`,
    '',
    '【怎么判】',
    '第一步：把红框里的刻字**用繁体字形读出来**（照它实际写的样子，不要换成简体）。',
    '第二步：对照候选——',
    `· 读出来的字就是「${it.dc}」（哪怕是它的繁体/俗体写法）→ 答 A`,
    `· 读出来的字是「${it.nc}」（哪怕是它的繁体/俗体写法），且与「${it.dc}」**不是同一个字** → 答 B`,
    '· 读出来的字与 A 是**同一个字的异体写法** → 仍答 A',
    '· 读出来的字与 A、B 都不像 → 答 U',
    '',
    '【输出格式（严格照抄，只输出一行）】',
    'A <你读到的字（繁体）>　或　B <你读到的字（繁体）>　或　U ?',
    '只输出一行，不要解释。',
  ].join('\n');
}
function buildPromptV8(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】',
    hl(it.ctx_k),
    '',
    '【整理本上下文】',
    hl(it.ctx_z),
    '',
    '【候选】',
    `　A（刻本 OCR 识别出的字）＝${it.dc}`,
    `　B（现代整理本正字）＝${it.nc}`,
    '',
    '【怎么判】',
    '先把红框里的字**读出来**，再对照候选：',
    `· 读出来的字就是「${it.dc}」（即使写法是俗体、异体）→ 答 A`,
    `· 读出来的字是「${it.nc}」，且与「${it.dc}」**不是同一个字** → 答 B`,
    '· 读出来的字与 A 是**同一个字的异体写法** → 仍答 A',
    '· **无论如何都必须答 A 或 B**。你必须尽力辨认那个字；最接近哪个就答哪个。',
    '',
    '【输出格式（严格照抄，只输出一行）】',
    'A <你读到的字>　或　B <你读到的字>',
    '只输出一行，不要解释。',
  ].join('\n');
}
function buildPromptV3(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】',
    hl(it.ctx_k),
    '',
    '【整理本上下文】',
    hl(it.ctx_z),
    '',
    '【候选】',
    `　A（刻本 OCR 识别出的字）＝${it.dc}`,
    `　B（现代整理本正字）＝${it.nc}`,
    '',
    '【怎么判】',
    '先把红框里的字**读出来**，再对照候选：',
    `· 读出来的字就是「${it.dc}」（即使写法是俗体、异体，如写成「云」样而非规范形）→ 答 A`,
    `· 读出来的字是「${it.nc}」，且它与「${it.dc}」**不是同一个字**（音义都不同，不是异体关系）→ 答 B`,
    '· 读出来的字与 A 是**同一个字的异体写法**（形异音同义同）→ 仍答 A，并在括号里写出你读到的那个写法',
    '· 看不清、字迹残缺、或与 A、B 都不像 → 答 U',
    '',
    '【输出格式（严格照抄，只输出一行）】',
    'A <你读到的字>　　　或　　　B <你读到的字>　　　或　　　U ?',
    '例：A 鉄　　例：B 鐵　　例：A 云（與 A 為異體）',
    '只输出一行，不要解释。',
  ].join('\n');
}
function buildPromptV7(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待读的那个字）】',
    hl(it.ctx_k),
    '',
    '【候选（只是参考，不要被它框住）】',
    `　A＝${it.dc}　　B＝${it.nc}`,
    '',
    '【任务】',
    '图里是刻本上的一个字（高清单字图）。把它**读出来**。',
    '· 保留它本来的写法，别换成规范字：刻的是「鉄」写「鉄」，刻的是「説」写「説」，刻的是「云」写「云」。',
    '· 若它是「乾」而非「幹」、是「回」而非「迴」，照实写。',
    '· 若它与候选 A、B 都毫无关系，照实写你看到的那个字。',
    '· 看不清、残缺 → 写 ？。',
    '',
    '只输出一个字（或一个问号），不要任何解释、不要标点。',
  ].join('\n');
}
function buildPrompt(it) {
  if (PROMPT_V === 'v9') return buildPromptV9(it);
  if (PROMPT_V === 'v8') return buildPromptV8(it);
  if (PROMPT_V === 'v3') return buildPromptV3(it);
  if (PROMPT_V === 'v7') return buildPromptV7(it);
  if (PROMPT_V === 'v6') return buildPromptV6(it);
  return buildPromptV5(it);
}

/* ---------------- 调用 ---------------- */
const b64 = (rel) => {
  if (!rel) return null;
  const p = path.join(BASE, rel);
  if (!fs.existsSync(p)) return null;
  return 'data:image/png;base64,' + fs.readFileSync(p).toString('base64');
};
const parseLetter = (t) => {
  if (!t) return '';
  const s = String(t).trim();
  const m2 = s.match(/^\s*([ABU])\s*([^\s（(]*)/i);
  if (m2) return m2[1].toUpperCase();
  const m = s.match(/[ABU]/i);
  return m ? m[0].toUpperCase() : '';
};
const parseRead = (t) => {
  if (!t) return '';
  const s = String(t).trim();
  // 形式一：A <字> / B <字> / U <字>
  const m = s.match(/^\s*[ABU]\s*([^\s（(]{0,3})/i);
  if (m && m[1]) return m[1];
  // 形式二：纯单字输出（如「鉄」「？」）
  const han = s.match(/[\u4e00-\u9fff]/);
  if (han) return han[0];
  if (s.includes('?')) return '?';
  return '';
};

const userTruth = loadUserTruth();
let items = loadItems().filter((it) => userTruth[it.id]);
if (IDS) {
  const want = new Set(IDS.split(',').map((x) => x.trim()).filter(Boolean));
  items = items.filter((it) => want.has(it.id));
}
if (N > 0) items = items.slice(0, N);

const HEAD = ['id', 'tier', 'juan', 'dc', 'nc', 'truth', 'answer', 'read', 'match',
  'credit', 'prompt_tokens', 'completion_tokens', 'ms', 'err', 'raw'];
// ★ 输出文件名带批次标签：否则同名覆盖会静默丢失上一批数据（已发生）
const BATCH = arg('batch', '');
const OUT = path.join(OUTDIR, `USER_${MODEL}_${VARIANT}_${PROMPT_V}${BATCH ? '_' + BATCH : ''}.tsv`);
fs.writeFileSync(OUT, HEAD.join('\t') + '\n');
const outFd = fs.openSync(OUT, 'a');

const cloud = createWorkBuddyCloud(CLOUD);

async function callOne(it) {
  const imgs = [];
  if (VARIANT === 'hi') { const h = b64(it.hi); if (h) imgs.push(h); }
  if (VARIANT === 'hizoom') { const h = b64(it.hi); if (h) imgs.push(h); const z = b64(it.zoom); if (z) imgs.push(z); }
  if (VARIANT === 'zoom' || VARIANT === 'both') { const z = b64(it.zoom); if (z) imgs.push(z); }
  if (VARIANT === 'strip' || VARIANT === 'both') { const s = b64(it.strip); if (s) imgs.push(s); }
  const content = imgs.length
    ? [{ type: 'text', text: buildPrompt(it) }, ...imgs.map((u) => ({ type: 'image_url', image_url: { url: u } }))]
    : buildPrompt(it);
  const t0 = Date.now();
  let answer = '', credit = null, pt = null, ct = null, err = '';
  try {
    const stream = await cloud.llm.chat.completions.create({
      model: MODEL,
      messages: [{ role: 'system', content: PROMPT_V === 'v9' ? SYSTEM_V9
        : (PROMPT_V === 'v8' ? SYSTEM_V8
        : (PROMPT_V === 'v7' ? SYSTEM_V7
        : (PROMPT_V === 'v6' ? SYSTEM_V6
        : (PROMPT_V === 'v3' ? SYSTEM_V3 : SYSTEM_V5)))) },
                 { role: 'user', content }],
      stream: true,
      stream_options: { include_usage: true },
      temperature: 0.1,
    });
    for await (const chunk of stream) {
      const d = chunk.choices?.[0]?.delta;
      if (d?.content) answer += d.content;
      if (chunk.usage) {
        credit = chunk.usage.credit ?? credit;
        pt = chunk.usage.prompt_tokens ?? pt;
        ct = chunk.usage.completion_tokens ?? ct;
      }
    }
  } catch (e) {
    err = e?.error?.code || e?.message || String(e);
  }
  const L = parseLetter(answer);
  const truth = userTruth[it.id].truth;
  const line = [it.id, it.tier, it.juan, it.dc, it.nc, truth, L, parseRead(answer),
    (truth && L) ? (L === truth ? 1 : 0) : '', credit ?? '', pt ?? '', ct ?? '',
    Date.now() - t0, err, answer.replace(/\s+/g, ' ').slice(0, 60)].join('\t');
  fs.writeSync(outFd, line + '\n');
  return { truth, L };
}

console.log(`模型 ${MODEL}｜证据 ${VARIANT}｜prompt ${PROMPT_V}｜标定集=用户人工判定｜样本 ${items.length}｜并发 ${CONC}`);
let ok = 0, hit = 0, creditSum = 0, ptSum = 0, ctSum = 0, fail = 0;
const dist = {};
let idx = 0;
async function worker() {
  while (idx < items.length) {
    const it = items[idx++];
    try {
      const r = await callOne(it);
      if (r.L) { ok++; if (r.L === r.truth) hit++; dist[r.L] = (dist[r.L] || 0) + 1; }
      else fail++;
    } catch (e) {
      fail++;
    }
  }
}
await Promise.all(Array.from({ length: CONC }, worker));
fs.closeSync(outFd);

const rows = fs.readFileSync(OUT, 'utf8').split('\n').slice(1).filter(Boolean).map((l) => l.split('\t'));
for (const r of rows) { if (r[9]) creditSum += parseFloat(r[9]); if (r[10]) ptSum += +r[10]; if (r[11]) ctSum += +r[11]; }
console.log(`\n成功 ${ok}｜失败 ${fail}`);
console.log(`与**用户人工判定**一致率：${hit}/${ok} = ${ok ? (100 * hit / ok).toFixed(1) : 0}%`);
console.log(`积分合计 ${creditSum.toFixed(3)}｜单次均 ${ok ? (creditSum / ok).toFixed(4) : 0}`);
console.log(`输入 token 合计 ${ptSum}｜输出 ${ctSum}`);
console.log(`答案分布 ${JSON.stringify(dist)}`);
console.log(`写出 ${OUT}`);
