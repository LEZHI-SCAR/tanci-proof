/**
 * D-⑧：LLM 全量初判（22,012 条）——可断点续跑。
 *
 * 目的：
 *  ① 筛：找出「模型与人工判断分歧」的子集，把人力从 22,012 压到约 8,000 条内
 *  ② 读出字：prompt v3 让模型额外输出「它读到的那个字」⇒
 *     · 解决刻本侧「OCR 误识简体」的 32,526 条
 *     · 直接产出**逐书俗字表**原料
 *  ③ 待核：3,399 条歧义字位置，用读出字与校记证据对照
 *
 * 用法：node run_full.mjs --model glm-5.3-flash --variant zoom --prompt v3 --conc 8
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
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 && argv[i + 1] ? argv[i + 1] : d; };
const MODEL = arg('model', 'glm-5.3-flash');
const VARIANT = arg('variant', 'zoom');
const PROMPT_V = arg('prompt', 'v3');
const CONC = parseInt(arg('conc', '8'), 10);
const LIMIT = parseInt(arg('limit', '0'), 10);
const OUTDIR = path.join(BASE, 'work', 'd_adjudicate', 'llm_runs');
const PACK = path.join(BASE, 'work', 'd_adjudicate');
const OUT = path.join(OUTDIR, `FULL_${MODEL}_${VARIANT}_${PROMPT_V}.tsv`);
const OUTD = path.join(OUTDIR, `FULL_${MODEL}_${VARIANT}_${PROMPT_V}.done`);

const SYSTEM_V2 = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻/石刻汉字的字形（含俗体、异体、旧字形）。',
  '你的判断必须严格依据图像中红框圈出的那个刻字本身，不得依据上下文推测、不得依据候选字形想象。',
  '若红框内字迹漫漶、被裁切、或你无法确定是哪个字，必须答 U——不确定时宁可答 U，不要猜。',
].join('\n');
const SYSTEM_V3 = [
  '你是清刻本（雕版/木版）汉字的识字专家，专长辨认古刻字形，含俗体、异体、旧字形。',
  '铁律一：只依据图像中红框圈出的那个刻字本身来读，不依据上下文推测。',
  '铁律二：读出该字时，写它的**本字**（现代常用写法）。',
  '　　　　例如刻的是「鉄」写「鉄」，刻的是「說」的俗写「説」写「説」，',
  '　　　　刻的是「云」（不是「雲」）写「云」。若该字是另一个字（如「乾」不是「幹」）照写不误。',
  '铁律三：看不清、残缺、无法确定时答「？」，不要猜。',
  '铁律四：只输出一个字（或一个问号），不要任何解释、不要标点。',
].join('\n');

function buildPromptV3(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】', hl(it.ctx_k), '',
    '【整理本上下文】', hl(it.ctx_z), '',
    '【候选】', `　A（刻本 OCR 识别出的字）＝${it.dc}`, `　B（现代整理本正字）＝${it.nc}`, '',
    '【怎么判】',
    '先把红框里的字**读出来**，再对照候选：',
    `· 读出来的字就是「${it.dc}」（即使写法是俗体、异体）→ 答 A`,
    `· 读出来的字是「${it.nc}」，且它与「${it.dc}」**不是同一个字** → 答 B`,
    '· 读出来的字与 A 是**同一个字的异体写法**（形异音同义同）→ 仍答 A，并写出你读到的那个写法',
    '· 看不清、字迹残缺、或与 A、B 都不像 → 答 U', '',
    '【输出格式（严格照抄，只输出一行）】',
    'A <你读到的字>　或　B <你读到的字>　或　U ?',
    '只输出一行，不要解释。',
  ].join('\n');
}
function buildPromptV2(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待判的那个字）】', hl(it.ctx_k), '',
    '【整理本上下文】', hl(it.ctx_z), '',
    '【候选】', `　A（刻本 OCR 识别出的字）＝${it.dc}`, `　B（现代整理本正字）＝${it.nc}`, '',
    '【问题】', '红框圈出的那个刻字，实际刻的是哪个字？请只依据字形判断：',
    `　1) 若字形明确是 B → 答 B`,
    `　2) 若字形明确是 A → 答 A`,
    '　3) 若字形模糊、笔画不全、无法判断，或 A、B 都不像 → 答 U', '',
    '严格只输出一个字母：A、B 或 U。不要解释。',
  ].join('\n');
}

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
  const m = s.match(/[ABU]/i); return m ? m[0].toUpperCase() : '';
};
const parseRead = (t) => {
  if (!t) return '';
  const m = String(t).trim().match(/^\s*[ABU]\s*([^\s（(]*)/i);
  if (!m) return '';
  const c = m[1]; return /[\u4e00-\u9fff]/.test(c) ? c : '';
};

const cloud = createWorkBuddyCloud(CLOUD);
fs.mkdirSync(OUTDIR, { recursive: true });

// ★ 只跑**机器池**（读分配表）；人机不重叠
const ASSIGN = {};
{
  const al = fs.readFileSync(path.join(PACK, 'assignment.tsv'), 'utf8').split('\n');
  const ah = al[0].split('\t');
  const iI = ah.indexOf('id'), iL = ah.indexOf('lane'), iS = ah.indexOf('status');
  for (let i = 1; i < al.length; i++) {
    if (!al[i].trim()) continue;
    const c = al[i].split('\t');
    ASSIGN[c[iI]] = { lane: c[iL], status: c[iS] };
  }
}
const POOL = (arg('pool', 'machine'));   // machine | human | all

// 读全量条目（items_zoom.tsv：路径相对 BASE，且含 zoom 证据）
const itemsRaw = fs.readFileSync(path.join(PACK, 'items_zoom.tsv'), 'utf8').split('\n');
const head = itemsRaw[0].split('\t');
const I = (k) => head.indexOf(k);
const items = itemsRaw.slice(1).filter(l => l.trim()).map(l => {
  const c = l.split('\t');
  return {
    id: c[I('id')], tier: c[I('tier')], juan: c[I('juan')], rec_pos: c[I('rec_pos')],
    dc: c[I('dc')], nc: c[I('nc')], ctx_k: c[I('ctx_k')], ctx_z: c[I('ctx_z')],
    zoom: c[I('zoom')] || null,
    strip: null,
    lane: ASSIGN[c[I('id')]] ? ASSIGN[c[I('id')]].lane : '',
    status: ASSIGN[c[I('id')]] ? ASSIGN[c[I('id')]].status : '',
  };
});
// 断点续跑：已完成的 id 跳过
let done = new Set();
if (fs.existsSync(OUT)) {
  const old = fs.readFileSync(OUT, 'utf8').split('\n').slice(1);
  for (const l of old) if (l) done.add(l.split('\t')[0]);
}
let todo = items.filter(it => !done.has(it.id) &&
  (POOL === 'all' ? true :
   (POOL === 'machine' ? it.lane === 'machine' : it.lane === 'human')));
if (LIMIT > 0) todo = todo.slice(0, LIMIT);
console.log(`模型 ${MODEL}｜证据 ${VARIANT}｜prompt ${PROMPT_V}｜池 ${POOL}｜全量 ${items.length}｜已完成 ${done.size}｜本次 ${todo.length}｜并发 ${CONC}`);

const HEAD = ['id', 'tier', 'juan', 'dc', 'nc', 'answer', 'read', 'credit', 'prompt_tokens', 'completion_tokens', 'ms', 'err', 'raw'];
if (!fs.existsSync(OUT)) fs.writeFileSync(OUT, HEAD.join('\t') + '\n');
const outFd = fs.openSync(OUT, 'a');

async function callOne(it) {
  const imgs = [];
  if (VARIANT === 'zoom' || VARIANT === 'both') { const z = b64(it.zoom); if (z) imgs.push(z); }
  if (VARIANT === 'strip' || VARIANT === 'both') { const s = b64(it.strip); if (s) imgs.push(s); }
  const content = [{ type: 'text', text: PROMPT_V === 'v3' ? buildPromptV3(it) : buildPromptV2(it) }];
  for (const u of imgs) content.push({ type: 'image_url', image_url: { url: u } });
  const t0 = Date.now();
  let answer = '', credit = null, pt = null, ct = null, err = '';
  for (let a = 0; a < 3; a++) {
    answer = ''; credit = null; pt = null; ct = null; err = '';
    try {
      const st = await cloud.llm.chat.completions.create({
        model: MODEL,
        messages: [{ role: 'system', content: PROMPT_V === 'v3' ? SYSTEM_V3 : SYSTEM_V2 },
                   { role: 'user', content }],
        stream: true, stream_options: { include_usage: true }, temperature: 0.1,
      });
      for await (const c of st) {
        const d = c.choices?.[0]?.delta;
        if (d?.content) answer += d.content;
        if (c.usage) { credit = c.usage.credit ?? credit; pt = c.usage.prompt_tokens ?? pt; ct = c.usage.completion_tokens ?? ct; }
      }
      if (!answer.trim()) { err = 'empty'; } else break;
    } catch (e) { err = e?.error?.code || e?.message || String(e); }
    if (a < 2) await new Promise(r => setTimeout(r, 1200 * (a + 1)));
  }
  return [it.id, it.tier, it.juan, it.dc, it.nc, parseLetter(answer), parseRead(answer),
          credit ?? '', pt ?? '', ct ?? '', Date.now() - t0, err,
          answer.replace(/\s+/g, ' ').slice(0, 40)].join('\t');
}

let idx = 0, nOk = 0, nErr = 0, creditSum = 0;
const t0 = Date.now();
async function worker() {
  while (true) {
    const i = idx++;
    if (i >= todo.length) return;
    const line = await callOne(todo[i]);
    fs.writeSync(outFd, line + '\n');
    if (line.includes('\t\t\t')) { nErr++; } else { nOk++; }
    const cr = parseFloat(line.split('\t')[7]);
    if (!isNaN(cr)) creditSum += cr;
    if ((i + 1) % 200 === 0) {
      const el = (Date.now() - t0) / 1000;
      const rate = (i + 1) / el;
      console.log(`  ${i + 1}/${todo.length}  ${rate.toFixed(1)} 条/秒  ETA ${fmt((todo.length - i - 1) / rate)}  积分 ${creditSum.toFixed(2)}  失败 ${nErr}`);
    }
  }
}
function fmt(s) { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60); return m + '分' + (s % 60) + '秒'; }
await Promise.all(Array.from({ length: Math.min(CONC, todo.length) }, worker));
fs.closeSync(outFd);
console.log(`\n完成：成功 ${nOk}｜失败 ${nErr}｜积分合计 ${creditSum.toFixed(2)}｜耗时 ${fmt((Date.now() - t0) / 1000)}`);
console.log('写出', OUT);
