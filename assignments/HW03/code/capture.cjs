// Offline screenshots of the saved stdout, using a fresh headless browser.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const esc = value => value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
async function main() {
  const browser = await chromium.launch({channel:'msedge', headless:true});
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1060,height:300},deviceScaleFactor:1.5});
    for (const id of process.argv.slice(2)) {
      if (!/^E(0[1-6]|90-[12])$/.test(id)) throw Error('Unknown experiment');
      const log = fs.readFileSync(path.join(root,'evidence',id+'.txt'),'utf8').trimEnd();
      const rows = log.split(/\r?\n/);
      const compact = process.env.HW03_COMPACT === '1' && ['E01','E05'].includes(id);
      if (compact) {
        const start = rows.findIndex(s => s.trimStart().startsWith('airplane '));
        if (start < 0 || !rows[start+9].trimStart().startsWith('truck ')) throw Error('Unexpected classes');
        const counts = rows.splice(start,10);
        rows.splice(start,0,...counts.slice(0,5).map((s,k) => s.padEnd(35)+counts[k+5]));
      }
      const output = rows.map((s,i) => {
        const kind = i<2?'cmd':s.startsWith('epoch')?'metric':s.startsWith('退出码')?'end':'';
        return '<div class="'+kind+'">'+esc(s)+'</div>';
      }).join('');
      await page.setContent('<!doctype html><meta charset=utf-8><style>'+
        '*{box-sizing:border-box}body{margin:0;background:#fff;color:#132d45}'+
        'article{font:24px/1.36 Consolas,"Microsoft YaHei",monospace;border:2px solid #b9cbd7}'+
        'div{white-space:pre-wrap;overflow-wrap:anywhere;padding:0 23px}'+
        'div:empty{height:6px}div.cmd{background:#15334c;color:#fff}'+
        '.cmd:first-child{padding-top:10px}.cmd:nth-child(2){padding-bottom:10px;margin-bottom:8px}'+
        '.metric{background:#eaf3f8}.end{color:#075847;border-top:1px solid #afc6cd;margin-top:8px;padding:7px 23px}'+
        '</style><article>'+output+'</article>');
      await page.evaluate(()=>document.fonts.ready);
      await page.locator('article').screenshot({path:path.join(root,'evidence',id+(compact?'-columns.png':'.png'))});
      console.log('Captured',id,rows.length,'lines');
    }
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1});
