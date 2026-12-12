// Test the offline MRC reader in Chrome. An optional third argument is a
// canonical little-endian float32 MRC with valid mean and RMS statistics.
const {chromium}=require('playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const assert=require('node:assert/strict');

function fixture(mode,endian='LE'){
  const sizes={0:1,1:2,2:4,6:2};
  const size=sizes[mode], extra=256;
  const buf=Buffer.alloc(1024+extra+size*3*5*7);
  const int=(pos,value)=>buf['writeInt32'+endian](value,pos);
  [3,5,7,mode].forEach((v,i)=>int(i*4,v));
  [1,2,3].forEach((v,i)=>int(64+4*i,v));
  int(88,1);int(92,extra);
  buf.write('MAP ',208);buf.writeUInt16BE(endian==='LE'?0x4441:0x1111,212);
  for(let i=0;i<105;i++){
    const pos=1024+extra+i*size;
    if(mode===0)buf.writeInt8(i-80,pos);
    if(mode===1)buf['writeInt16'+endian](i-800,pos);
    if(mode===2)buf['writeFloat'+endian](i+.375,pos);
    if(mode===6)buf['writeUInt16'+endian](i+40000,pos);
  }
  return buf;
}
async function check(){
  const browser=await chromium.launch({channel:'chrome',headless:true});
  const page=await browser.newPage({viewport:{width:1280,height:900}});
  const errors=[],requests=[];
  const url=pathToFileURL(process.argv[2]);
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(r.url()!==url.href)requests.push(r.url())});
  const load=async(buffer,name='input.mrc')=>page.setInputFiles('#file',{buffer,name,mimeType:'application/octet-stream'});
  const wait=async label=>page.waitForFunction(s=>document.getElementById('cursor').textContent===s,label,{timeout:10000});
  try {
    await page.goto(url.href);
    for(const endian of ['LE','BE'])for(const mode of [0,1,2,6]){
      const buffer=fixture(mode,endian);
      await load(buffer);
      await wait('1 · 2 · 3   value '+({0:-28,1:-748,2:52.375,6:40052})[mode]);
      assert.deepEqual(await page.locator('#axes input').evaluateAll(items=>items.map(el=>el.valueAsNumber)),[1,2,3]);
      assert.equal(await page.locator('#contrast').textContent(),'first view range');
      await page.fill('#black','-1');await page.fill('#white','1');await page.click('#apply');
      const center=await page.locator('figure canvas').first().evaluate(c=>c.getContext('2d').getImageData(48,47,1,1).data[0]);
      assert.equal(center,mode<2?0:255);
      await page.click('#defaultRange');
      assert.equal(await page.locator('#white').inputValue(),String(({0:23,1:-697,2:103.375,6:40103})[mode]));
    }
    const nan=fixture(2);nan.writeFloatLE(NaN,1280+52*4);
    await load(nan);await wait('1 · 2 · 3   value NaN');
    assert.deepEqual(await page.locator('figure canvas').first().evaluate(c=>[...c.getContext('2d').getImageData(48,47,1,1).data]),[255,0,255,255]);
    for(const [pos,val] of [[64,2],[88,0],[12,4],[212,0],[208,0],[92,-8],[0,0],[8,9]]){
      const bad=fixture(2);bad.writeInt32LE(val,pos);
      await page.evaluate(()=>document.getElementById('note').textContent='');
      await load(bad);
      await page.waitForFunction(()=>document.getElementById('note').textContent.includes('File not opened'));
      await wait('1 · 2 · 3   value NaN');
    }
    console.log('PASS 8 endian/mode combinations, extended header, nonfinite display, 8 malformed inputs, range controls');
    if(process.argv[3]){
      const path=process.argv[3],fd=fs.openSync(path,'r');
      const h=Buffer.alloc(1024);fs.readSync(fd,h,0,h.length,0);
      const [w,height,d,mode]=[0,4,8,12].map(i=>h.readInt32LE(i));
      assert.equal(mode,2);
      const [x,y,z]=[w,height,d].map(n=>Math.floor(n/2));
      assert(Math.min(x,y,z)>=48);
      const mean=h.readFloatLE(84),s=h.readFloatLE(216);
      const pixel=Buffer.alloc(4);
      function read(a,b,c){
        const offset=1024+h.readInt32LE(92)+4*(a+w*(b+height*c));
        assert.equal(fs.readSync(fd,pixel,0,4,offset),4);
        return pixel.readFloatLE(0);
      }
      await page.evaluate(()=>{
        window.requested=0;
        const original=File.prototype.slice;
        File.prototype.slice=function(start,end,...rest){
          window.requested+=end-start;
          return original.call(this,start,end,...rest);
        };
      });
      await page.setInputFiles('#file',path);
      await wait([x,y,z].join(' · ')+'   value '+read(x,y,z));
      const planes=await page.locator('figure canvas').evaluateAll(cs=>cs.map(c=>[...c.getContext('2d').getImageData(0,0,96,96).data]));
      for(let view=0;view<3;view++)for(let i=0;i<96*96;i++){
        const u=i%96-48,v=47-Math.floor(i/96);
        const pos=[[x+u,y+v,z],[x+u,y,z+v],[x,y+u,z+v]][view];
        const raw=read(...pos);
        const gray=Math.min(255,Math.max(0,Math.round(255*((raw-mean)/(6*s)+.5))));
        const tick=(!u||!v)&&Math.abs(u+v)>=3&&Math.abs(u+v)<=7;
        assert.deepEqual(planes[view].slice(i*4,i*4+4),tick?[255,197,112,255]:[gray,gray,gray,255]);
      }
      fs.closeSync(fd);
      const bytes=await page.evaluate(()=>window.requested);
      assert.equal(bytes,1024+96*96*w*4);
      console.log('PASS 27,648 RGBA pixels, requested bytes',bytes,'of',fs.statSync(path).size);
      if(process.argv[4])await page.screenshot({path:process.argv[4]});
      const plot=page.locator('#plot');
      const frame=()=>plot.evaluate(c=>c.toDataURL());
      const original=await frame();
      await plot.press('ArrowRight');
      assert((await frame())!==original);
      await page.click('#locator');
      assert.equal(await page.locator('#locator').getAttribute('aria-pressed'),'true');
      for(const view of ['XY','XZ','YZ','3D'])await page.click('[data-view="'+view+'"]');
      await page.click('#locator');
      await page.click('#fit');
      assert((await frame())===original);
      assert.equal(await page.evaluate(()=>window.requested),bytes);
      console.log('PASS rotation, locator and fit without new file reads');
    }
    assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
  } finally {await browser.close()}
}
check().catch(error=>{console.error(error);process.exitCode=1});
