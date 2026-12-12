// Pass the current HTML, optionally followed by the previous HTML.
const {chromium}=require('playwright-core');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const assert=require('node:assert/strict');

const dims=[384,128,128];
function fixture(file){
  const [w,h,d]=dims;
  const buf=Buffer.alloc(1024+w*h*d*4);
  [...dims,2].forEach((n,i)=>buf.writeInt32LE(n,i*4));
  [1,2,3].forEach((n,i)=>buf.writeInt32LE(n,64+i*4));
  buf.writeFloatLE(255,80);buf.writeInt32LE(1,88);
  buf.write('MAP ',208);buf.writeUInt16BE(0x4441,212);
  for(let i=0;i<w*h*d;i++){
    const x=i%w,y=Math.floor(i/w)%h,z=Math.floor(i/(w*h));
    buf.writeFloatLE((x*19+y*37+z*83)%256,1024+i*4);
  }
  fs.writeFileSync(file,buf);
}
async function measure(browser,html,file,cached){
  const page=await browser.newPage({viewport:{width:1200,height:800}});
  await page.goto(pathToFileURL(html).href);
  await page.evaluate(()=>{
    const slice=File.prototype.slice;
    window.io={bytes:0,calls:0};
    File.prototype.slice=function(start,end,...rest){
      window.io.bytes+=end-start;window.io.calls++;
      return slice.call(this,start,end,...rest);
    };
  });
  await page.setInputFiles('#file',file);
  await page.waitForFunction(()=>document.getElementById('cursor').textContent.includes('value'));
  const results=await page.evaluate(async ([w,h,d])=>{
    const pos=[w/2,h/2,d/2],inputs=document.querySelectorAll('#axes input');
    const label=document.getElementById('cursor'),groups={};
    const value=(x,y,z)=>(19*x+37*y+83*z)%256;
    async function move(axis,n,group){
      pos[axis]=n;
      const [x,y,z]=pos,box=inputs[axis];
      window.io={bytes:0,calls:0};
      const done=new Promise((resolve,reject)=>{
        const observer=new MutationObserver(()=>{
          if(label.textContent.includes('…'))return;
          observer.disconnect();clearTimeout(timer);resolve();
        });
        const timer=setTimeout(()=>reject(Error('Timeout at '+pos)),10000);
        observer.observe(label,{childList:true});
      });
      const start=performance.now();
      box.value=n;box.dispatchEvent(new Event('input'));
      await done;
      (groups[group]??=[]).push({...window.io,ms:performance.now()-start});
      if(label.textContent!==pos.join(' · ')+'   value '+value(x,y,z))throw Error(label.textContent);
      document.querySelectorAll('figure canvas').forEach((canvas,k)=>{
        const p=canvas.getContext('2d').getImageData(0,0,96,96).data;
        for(let i=0;i<96*96;i++){
          const u=i%96-48,v=47-Math.floor(i/96);
          const [a,b,c]=[[x+u,y+v,z],[x+u,y,z+v],[x,y+u,z+v]][k];
          const gray=value(a,b,c);
          let rgb=a<0||b<0||c<0||a>=w||b>=h||c>=d?[10,30,53]:[gray,gray,gray];
          if((u===0||v===0)&&Math.abs(u+v)>=3&&Math.abs(u+v)<=7)rgb=[255,197,112];
          if([...rgb,255].some((n,j)=>p[4*i+j]!==n))throw Error('Mismatch at '+[x,y,z,k,i]);
        }
      });
    }
    for(let axis=0;axis<3;axis++){
      for(let i=0;i<16;i++)await move(axis,pos[axis]+(i<8?1:-1),'XYZ'[axis]);
    }
    for(const [axis,n] of [[0,224],[0,225],[0,0],[1,0],[2,0],[0,383],[1,127],[2,127],[1,126],[2,126]])
      await move(axis,n,'other');
    return groups;
  },dims);
  const full=96*96*dims[0]*4;
  for(const [axis,rows] of Object.entries(results)){
    if(axis!=='other')for(const {bytes,calls} of rows){
      assert.equal(bytes,cached?(axis==='X'?0:full/96):full);
      assert.equal(calls,cached?{X:0,Y:96,Z:1}[axis]:96);
    }
    const ms=rows.map(r=>r.ms).sort((a,b)=>a-b);
    console.log(cached?'cached':'baseline',axis,rows.length,'moves, bytes',
      rows.reduce((sum,r)=>sum+r.bytes,0),'median ms',((ms[ms.length/2-1]+ms[ms.length/2])/2).toFixed(2));
  }
  await page.close();
}
(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true});
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'navigation-'));
  try{
    const file=path.join(dir,'synthetic.mrc');
    fixture(file);
    if(process.argv[3])await measure(browser,process.argv[3],file,false);
    await measure(browser,process.argv[2],file,true);
  }finally{
    await browser.close();fs.rmSync(dir,{recursive:true});
  }
})().catch(err=>{console.error(err);process.exitCode=1});
