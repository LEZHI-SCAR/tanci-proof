/**
 * D-⑥：云服务 LLM 批量判读运行器（标定 / 全量通用）
 *
 * 用法：
 *   node run_calib.mjs --model hy4flash-free --variant zoom --n 40 --conc 6
 *   node run_calib.mjs --model hy4flash --variant both --ids 1,2,3
 *
 * 输出：work/d_adjudicate/llm_runs/<model>_<variant>.tsv
 * 每行含 answer / truth / match / credit / prompt_tokens / completion_tokens / latency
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
const MODEL = arg('model', 'hy4flash-free');
const VARIANT = arg('variant', 'zoom');       // zoom | strip | both
const PROMPT_V = arg('prompt', 'v2');        // v2 | v3 | v4
const N = parseInt(arg('n', '0'), 10);
const IDS = arg('ids', '');
const CONC = parseInt(arg('conc', '6'), 10);
const OUTDIR = path.join(BASE, 'work', 'd_adjudicate', 'llm_runs');
const INFILE = arg('items', path.join(BASE, 'work', 'd_adjudicate', 'calib_items.json'));

const SYSTEM = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻/石刻汉字的字形（含俗体、异体、旧字形）。',
  '你的判断必须严格依据图像中红框圈出的那个刻字本身，不得依据上下文推测、不得依据候选字形想象。',
  '若红框内字迹漫漶、被裁切、或你无法确定是哪个字，必须答 U——不确定时宁可答 U，不要猜。',
].join('\n');

const SYSTEM_V3 = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻汉字的字形（含俗体、异体、旧字形）。',
  '铁律一：判断必须只看图像里红框圈出的那个刻字本身，不得靠上下文推测、不得靠候选的字形想象。',
  '铁律二：清刻本年代久远，刻的多是**俗写、异体、旧字形**，与现代规范字「长得不一样」是常态',
  '　　　　（如 鉄/鐵、説/說、處/処、艷/豔、裡/裏）。见到与候选 A 长得不像，不等于就是 B。',
  '铁律三：宁可答 U 也不要猜。字迹漫漶、被裁切、看不清时一律答 U。',
  '铁律四：只按指定格式输出，不解释。',
].join('\n');

const SYSTEM_V2 = [
  '你是清刻本古籍的校勘专家，专长是辨认木刻/石刻汉字的字形（含俗体、异体、旧字形）。',
  '你的判断必须严格依据图像中红框圈出的那个刻字本身，不得依据上下文推测、不得依据候选字形想象。',
  '若红框内字迹漫漶、被裁切、或你无法确定是哪个字，必须答 U——不确定时宁可答 U，不要猜。',
].join('\n');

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

const SYSTEM_V4 = [
  '你是清刻本（雕版/木版）汉字的识字专家，专长辨认古刻字形，含俗体、异体、旧字形。',
  '铁律一：只依据图像中红框圈出的那个刻字本身来读，不依据上下文推测。',
  '铁律二：读出该字时，写它的**本字**（现代常用写法）。',
  '　　　　例如刻的是「鉄」写「鉄」，刻的是「說」的俗写「説」写「説」，',
  '　　　　刻的是「云」（不是「雲」）写「云」。若该字是另一个字（如「乾」不是「幹」）照写不误。',
  '铁律三：看不清、残缺、无法确定时答「？」，不要猜。',
  '铁律四：只输出一个字（或一个问号），不要任何解释、不要标点。',
].join('\n');

function buildPromptV4(it) {
  const hl = (s) => (s || '').replace(/^(.*?)(.)(.*)$/u, '$1【$2】$3');
  return [
    '【刻本上下文（竖排，自上而下；【】内是待读的那个字）】',
    hl(it.ctx_k),
    '',
    '【整理本上下文（仅供理解词义，不是答案）】',
    hl(it.ctx_z),
    '',
    '【任务】',
    '看图：红框圈出了刻本上的一个字。把红框里那个刻字**读出来**（用现代常用写法）。',
    '只输出一个字，看不清就输出 ？。',
  ].join('\n');
}

function buildPrompt(it) {
  if (PROMPT_V === 'v4') return buildPromptV4(it);
  if (PROMPT_V === 'v3') return buildPromptV3(it);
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
    '【问题】',
    '红框圈出的那个刻字，实际刻的是哪个字？',
    '· 若红框里的字就是 A（＝' + it.dc + '）的写法（**包括俗体、异体、异形写法**）→ 答 A',
    '· 若红框里的字就是 B（＝' + it.nc + '）的写法，且与 A 不是同一个字 → 答 B',
    '· 若红框里的字两者都不像，或字迹不可辨 → 答 U',
    '',
    '严格只输出一个字母：A、B 或 U。不要解释。',
  ].join('\n');
}

function b64(rel) {
  if (!rel) return null;
  const p = path.join(BASE, rel);
  if (!fs.existsSync(p)) return null;
  return 'data:image/png;base64,' + fs.readFileSync(p).toString('base64');
}

function parseLetter(txt) {
  if (!txt) return '';
  const s = String(txt).trim();
  const m2 = s.match(/^\s*([ABU])\s*([^\s（(]*)/i);
  if (m2) return m2[1].toUpperCase();
  const m = s.match(/[ABU]/i);
  return m ? m[0].toUpperCase() : '';
}

function parseRead(txt) {
  if (!txt) return '';
  const m = String(txt).trim().match(/^\s*[ABU]\s*([^\s（(]*)/i);
  if (!m) return '';
  const c = m[1];
  return /[\u4e00-\u9fff]/.test(c) ? c : '';
}

function parseReadOnly(txt) {
  if (!txt) return '';
  const s = String(txt).trim();
  const q = s.indexOf('？') >= 0 || s.indexOf('?') >= 0;
  const m = s.match(/[\u4e00-\u9fff]/);
  if (m) return m[0];
  return q ? '?' : '';
}

async function callOne(cloud, it, variant) {
  const imgs = [];
  if (variant === 'zoom' || variant === 'both') {
    const z = b64(it.zoom); if (z) imgs.push(z);
  }
  if (variant === 'strip' || variant === 'both') {
    const s = b64(it.strip); if (s) imgs.push(s);
  }
  const content = [{ type: 'text', text: buildPrompt(it) }];
  for (const u of imgs) content.push({ type: 'image_url', image_url: { url: u } });

  const t0 = Date.now();
  let answer = '', credit = null, pt = null, ct = null, err = '';
  for (let attempt = 0; attempt < 3; attempt++) {
    answer = ''; credit = null; pt = null; ct = null; err = '';
    try {
      const stream = await cloud.llm.chat.completions.create({
        model: MODEL,
        messages: [
          { role: 'system', content: PROMPT_V === 'v4' ? SYSTEM_V4
              : PROMPT_V === 'v3' ? SYSTEM_V3 : SYSTEM_V2 },
          { role: 'user', content },
        ],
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
      if (!answer.trim()) err = 'empty_response';
      else break;
    } catch (e) {
      err = e?.error?.code || e?.message || String(e);
    }
    if (attempt < 2) await new Promise(r => setTimeout(r, 1200 * (attempt + 1)));
  }
  let L = '', READ = '';
  if (PROMPT_V === 'v4') {
    READ = parseReadOnly(answer);
    if (!READ) { L = 'U'; }
    else if (READ === '?') { L = 'U'; }
    else if (READ === it.dc) { L = 'A'; }
    else if (READ === it.nc) { L = 'B'; }
    else { L = 'X'; }        // 与两个候选都不符
  } else {
    L = parseLetter(answer);
    READ = parseRead(answer);
  }
  return {
    id: it.id, tier: it.tier, juan: it.juan, dc: it.dc, nc: it.nc,
    truth: it.truth ?? '', answer: L, read: READ,
    raw: answer.replace(/\s+/g, ' ').slice(0, 40),
    match: (it.truth && L) ? (L === it.truth ? 1 : 0) : '',
    credit, prompt_tokens: pt, completion_tokens: ct,
    ms: Date.now() - t0, err,
  };
}

async function pool(tasks, conc) {
  const out = [];
  let i = 0;
  const workers = Array.from({ length: Math.min(conc, tasks.length) }, async () => {
    while (i < tasks.length) {
      const k = i++;
      try { out[k] = await tasks[k](); }
      catch (e) { out[k] = { err: String(e) }; }
    }
  });
  await Promise.all(workers);
  return out;
}

const cloud = createWorkBuddyCloud(CLOUD);

let items = JSON.parse(fs.readFileSync(INFILE, 'utf8'));
if (IDS) {
  const want = new Set(IDS.split(',').map(s => parseInt(s, 10)));
  items = items.filter(x => want.has(Number(x.id)));
} else if (N > 0) {
  items = items.slice(0, N);
}
console.log(`模型 ${MODEL}｜证据 ${VARIANT}｜条数 ${items.length}｜并发 ${CONC}`);

const tasks = items.map(it => () => callOne(cloud, it, VARIANT));
const rows = await pool(tasks, CONC);

const ok = rows.filter(r => r && !r.err);
const bad = rows.filter(r => r && r.err);
const scored = ok.filter(r => r.match !== '');
const agree = scored.filter(r => r.match === 1).length;
const creditSum = ok.reduce((s, r) => s + (typeof r.credit === 'number' ? r.credit : 0), 0);
const ptSum = ok.reduce((s, r) => s + (r.prompt_tokens || 0), 0);
const ctSum = ok.reduce((s, r) => s + (r.completion_tokens || 0), 0);
const msSum = ok.reduce((s, r) => s + (r.ms || 0), 0);

console.log('\n===== 结果 =====');
console.log(`成功 ${ok.length}｜失败 ${bad.length}｜可评分 ${scored.length}`);
console.log(`与我的判定一致率：${agree}/${scored.length} = ${(100 * agree / Math.max(1, scored.length)).toFixed(1)}%`);
console.log(`积分合计 ${creditSum.toFixed(4)}｜单次均 ${(creditSum / Math.max(1, ok.length)).toFixed(5)}`);
console.log(`输入 token 合计 ${ptSum}（均 ${(ptSum / Math.max(1, ok.length)).toFixed(0)}）｜输出 ${ctSum}（均 ${(ctSum / Math.max(1, ok.length)).toFixed(0)}）`);
console.log(`平均耗时 ${(msSum / Math.max(1, ok.length)).toFixed(0)} ms`);
const dist = {};
for (const r of ok) dist[r.answer] = (dist[r.answer] || 0) + 1;
console.log('模型答案分布', JSON.stringify(dist));
if (bad.length) console.log('首个错误：', bad[0].err, '|', JSON.stringify(bad[0]).slice(0, 300));

fs.mkdirSync(OUTDIR, { recursive: true });
const tag = `${MODEL}_${VARIANT}${PROMPT_V === 'v3' ? '_v3' : PROMPT_V === 'v4' ? '_v4' : ''}`;
const tsv = path.join(OUTDIR, `${tag}.tsv`);
const head = ['id', 'tier', 'juan', 'dc', 'nc', 'truth', 'answer', 'read', 'match', 'credit', 'prompt_tokens', 'completion_tokens', 'ms', 'err', 'raw'];
const lines = [head.join('\t')].concat(rows.map(r => head.map(k => (r?.[k] ?? '')).join('\t')));
fs.writeFileSync(tsv, lines.join('\n'), 'utf8');
console.log('\n写出', tsv);
