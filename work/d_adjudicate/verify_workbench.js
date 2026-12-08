/**
 * 工作台回归验证（真实 Chrome + CDP）
 *
 * 用法：
 *   1) 启动无头浏览器
 *      "/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu \
 *        --no-sandbox --user-data-dir="<tmp>" --remote-debugging-port=9376 \
 *        --window-size=1600,1050 "file:///.../workbench.html"
 *   2) node verify_workbench.js [port] [截图前缀]
 *
 * ★ 全部断言走 DOM（不依赖闭包内的变量名）⇒ 改内部函数名不会误报。
 * ★ 必须先导航到 about:blank 再导航到目标页：同 URL（含 hash）只会做同文档导航、
 *   页面不会重新加载，会读到上一次的状态。
 * ★ 必须 Network.setCacheDisabled：file:// 下 Chrome 会缓存 HTML，
 *   否则会验到旧版本（曾因此误判「补丁没生效」）。
 */
const http = require('http');
const WebSocket = require('ws');
const fs = require('fs');

const PORT = process.argv[2] || 9376;
const PREFIX = process.argv[3] || 'wbcheck';
const PAGE = 'file:///D:/Program%20Files/WorkBuddy/bshtmp/work/d_adjudicate/workbench.html';

const httpJson = (port, p) => new Promise((res, rej) => {
  http.get({ host: '127.0.0.1', port, path: p }, r => {
    let b = ''; r.on('data', d => b += d); r.on('end', () => { try { res(JSON.parse(b)); } catch (e) { rej(e); } });
  }).on('error', rej);
});

(async () => {
  let tabs = null;
  for (let i = 0; i < 40; i++) {
    try { tabs = await httpJson(PORT, '/json/list'); if (tabs && tabs.length) break; } catch (e) { }
    await new Promise(r => setTimeout(r, 500));
  }
  if (!tabs || !tabs.length) { console.log('FAIL: 无法连接 devtools 端口 ' + PORT); process.exit(2); }
  const target = tabs.find(t => t.type === 'page') || tabs[0];
  const ws = new WebSocket(target.webSocketDebuggerUrl, { perMessageDeflate: false, maxPayload: 256 * 1024 * 1024 });
  let id = 0; const pend = new Map(); const logs = [];
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  ws.on('message', m => {
    const d = JSON.parse(m);
    if (d.id && pend.has(d.id)) { pend.get(d.id)(d.result); pend.delete(d.id); }
    else if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error')
      logs.push('console.error: ' + JSON.stringify((d.params.args || []).map(a => a.value || a.description || '')).slice(0, 300));
    else if (d.method === 'Runtime.exceptionThrown')
      logs.push('exception: ' + ((d.params.exceptionDetails.exception || {}).description || d.params.exceptionDetails.text || '').slice(0, 300));
    else if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error')
      logs.push('log: ' + (d.params.entry.text || '').slice(0, 200));
  });
  await new Promise(r => ws.on('open', r));
  await send('Runtime.enable'); await send('Page.enable'); await send('Log.enable');
  try { await send('Network.enable'); await send('Network.setCacheDisabled', { cacheDisabled: true }); } catch (e) { }

  const ev = async expr => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (r && r.result && 'value' in r.result) return r.result.value;
    if (r && r.exceptionDetails) return 'ERR:' + ((r.exceptionDetails.exception || {}).description || r.exceptionDetails.text || '').slice(0, 140);
    return null;
  };
  const disp = id2 => '(function(){var e=document.getElementById("' + id2 + '");return e?getComputedStyle(e).display:"missing"})()';
  const E = expr => '(()=>{' + expr + '})()';
  const shot = async file => {
    const s = await send('Page.captureScreenshot', { format: 'png' });
    if (s && s.data) { fs.writeFileSync(file, Buffer.from(s.data, 'base64')); return file; }
    return null;
  };
  const results = [];
  const check = (k, v, want) => {
    const ok = (want === undefined) ? (v !== null && v !== undefined && v !== 'ERR:' && v !== '') : (String(v) === String(want));
    results.push({ k, v, ok });
    console.log('  ' + (ok ? '✓' : '✗') + ' ' + k.padEnd(14) + ' = ' + JSON.stringify(v));
  };

  console.log('── A. 打开即见「核心差异」看板 ──');
  await send('Page.navigate', { url: 'about:blank' });
  await new Promise(r => setTimeout(r, 1000));
  await send('Page.navigate', { url: PAGE + '#core' });
  await new Promise(r => setTimeout(r, 8000));
  check('看板可见', await ev(disp('gboard')), 'flex');
  check('主列表隐藏', await ev(disp('list')), 'none');
  check('批次格数', await ev(E('return document.querySelectorAll("#gbBody .gbcell").length')), 122);
  check('抬头', await ev(E('var h=document.getElementById("gbHead");return h?h.textContent:""')));
  await shot(PREFIX + '_board.png');

  console.log('── B. 点开第一批（跨书合并批）──');
  await ev(E('var c=document.querySelector("#gbBody .gbcell");if(c)c.click();return 1'));
  await new Promise(r => setTimeout(r, 2500));
  check('批次面板可见', await ev(disp('gpanel')), 'flex');
  check('看板已隐藏', await ev(disp('gboard')), 'none');
  check('条目行数', await ev(E('return document.querySelectorAll("#grows .row").length')));
  check('批次标题', await ev(E('var h=document.getElementById("gHead");return h?h.textContent:""')));
  check('证据图', await ev(E('var i=document.getElementById("gZoom");return i?(i.getAttribute("src")||""):"none"')));
  check('上下文高亮', await ev(E('var c=document.getElementById("gCtx");return c?c.textContent.slice(0,50):""')));
  check('判定按钮', await ev(E('return document.querySelectorAll("#gpanel .judge button").length')), 3);
  check('批次下拉项', await ev(E('var s=document.getElementById("gPick");return s?s.options.length:0')), 122);
  // ★ 关键布局断言：判定区必须与证据图并排，不能被挤到图下方（否则要点不动）
  const geo = await ev(E('var g=document.querySelector("#gpanel .gal"),p=document.querySelector("#gpanel .gal > .plate:last-child"),i=document.querySelector("#gZoom");'
    + 'if(!g||!p||!i)return null;var b=p.getBoundingClientRect();'
    + 'return {plateX:Math.round(b.x),plateY:Math.round(b.y),imgRight:Math.round(i.getBoundingClientRect().right)}'));
  check('判定区与图并排', geo ? (geo.plateX >= geo.imgRight - 2 && geo.plateY < 400) : false, true);
  await shot(PREFIX + '_batch.png');

  console.log('── C. 判定 + 持久化 ──');
  await ev(E('var b=document.querySelector("#gpanel .judge button");if(b)b.click();return 1'));
  await new Promise(r => setTimeout(r, 1200));
  check('已判标记行', await ev(E('return document.querySelectorAll("#grows .row.a,#grows .row.b,#grows .row.u").length')));
  check('localStorage', await ev('Object.keys(localStorage).join(",")'));
  check('批内进度', await ev(E('var e=document.getElementById("gStats");return e?e.textContent:""')));

  console.log('── D. 回到看板看总进度 ──');
  await ev(E('var b=document.getElementById("gBoard");if(b)b.click();return 1'));
  await new Promise(r => setTimeout(r, 1500));
  check('看板可见', await ev(disp('gboard')), 'flex');
  check('总进度', await ev(E('var h=document.getElementById("gbHead");return h?h.textContent:""')));

  console.log('── E. 主裁决包（第二阶段）──');
  await ev(E('var b=document.getElementById("gbMain");if(b)b.click();return 1'));
  await new Promise(r => setTimeout(r, 2500));
  check('主列表可见', await ev(disp('list')), 'flex');
  check('详情可见', await ev(disp('detail')), 'block');
  await ev(E('var r=document.querySelector("#rows .row");if(r)r.click();return 1'));
  await new Promise(r => setTimeout(r, 2500));
  check('详情图', await ev(E('var i=document.getElementById("stripImg");return i?(i.getAttribute("src")||""):"none"')));
  check('主包判定按钮', await ev(E('return document.querySelectorAll("#detail .judge button").length')), 3);
  await shot(PREFIX + '_main.png');

  const bad = results.filter(r => !r.ok);
  console.log('── 控制台错误 = ' + (logs.length ? logs.length + ' 条' : '0 条 ✓'));
  logs.slice(0, 6).forEach(l => console.log('   - ' + l));
  console.log('── 结果：' + (results.length - bad.length) + '/' + results.length + ' 通过' + (bad.length ? '，失败：' + bad.map(b => b.k).join('、') : ' ✓'));
  ws.close();
  process.exit(bad.length || logs.length ? 1 : 0);
})().catch(e => { console.log('FAIL', e); process.exit(3); });
