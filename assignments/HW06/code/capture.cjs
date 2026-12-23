// Screenshot of a local, offline log viewer. Pass tag or tag:1-5,13-20[:name].
const fs = require('node:fs'), path = require('node:path');
const { chromium } = require('playwright');
const hw = path.resolve(__dirname,'..');
const root = path.join(hw,'results',process.env.HW06_SERIES || 'R01');
async function main() {
  const browser = await chromium.launch({channel:'msedge', headless:true,
    args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try {
    const page = await browser.newPage({offline:true,deviceScaleFactor:1.5});
    for(const selector of process.argv.slice(2)){
      const [tag, range, name] = selector.split(':');
      const folder = path.join(root,tag);
      const raw = fs.readFileSync(path.join(folder,'console.txt'),'utf8').trimEnd().split(/\r?\n/);
      const ranges = range?.split(',').map(pair=>pair.split('-').map(Number));
      const lines = raw.map((s,i)=>[i+1,s.trimEnd()]).filter(([i,s])=>
        (!ranges || ranges.some(([a,b])=>i>=a && i<=(b||a))) && s && !/^[=+\-]{12,}$/.test(s));
      const columns = Math.max(78,...lines.map(([i,s])=>s.replace(/[^\x00-\xff]/g,'xx').length));
      const width = Math.min(1680,Math.ceil(columns*12.4+120));
      await page.setViewportSize({width,height:360});
      await page.setContent('<meta charset="utf-8"><style>body{margin:0;background:#102236;color:#f4f6fb;padding:18px 24px;font:23px/1.36 Consolas,"Microsoft YaHei"}header{color:#93d7f6;font:22px "Microsoft YaHei";border-bottom:1px solid #426075;margin-bottom:10px;padding-bottom:10px}div{display:flex}b{font-weight:normal;color:#94aabe;min-width:58px}span{white-space:pre-wrap;overflow-wrap:anywhere}div:nth-child(2),.ok{color:#7fe2be}</style><header></header>');
      await page.evaluate(({lines,tag})=>{
        document.querySelector('header').textContent='HW06    /    '+tag+'    /    console.txt    实测日志摘录';
        for(const [number,s] of lines){
          const row=document.createElement('div');
          const n=document.createElement('b'), content=document.createElement('span');
          n.textContent=number;content.textContent=s;row.append(n,content);
          if(/_OK|退出码|True/.test(s)) row.className='ok';
          document.body.appendChild(row);
        }
      },{lines,tag});
      const dir=path.join(hw,'evidence',path.basename(root));fs.mkdirSync(dir,{recursive:true});
      const target=path.join(dir,(name||tag)+'.png');
      if(fs.existsSync(target))throw Error('Screenshot already exists');
      await page.screenshot({path:target,fullPage:true});
      console.log(path.basename(target),lines.length);
    }
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
