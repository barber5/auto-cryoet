// Run with Node, playwright-core and an installed Chrome, passing built HTML.
const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const url=pathToFileURL(process.argv[2]);
const [w,h,d]=[119,109,101], value=(x,y,z)=>(x+11*y+53*z)%256;
const raw=Buffer.alloc(w*h*d);
for(let z=0;z<d;z++)for(let y=0;y<h;y++)for(let x=0;x<w;x++)raw[(z*h+y)*w+x]=value(x,y,z);
function files(data=raw,name='sample.raw',picks=true){
  const m={schema:'cryosplat-v0.7',files:{volume_raw_u8:'sample.raw'},subvol_shape_zyx:[d,h,w],
           ground_truth_picks:picks?[{class_name:'<test>',subvol_vox:[0,0,0]},{class_name:'B',subvol_vox:[118,108,100]}]:[]};
  return [{name:'sample_manifest.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(m))},
          {name,mimeType:'application/octet-stream',buffer:data}];
}
async function run(){
  const browser=await chromium.launch({channel:'chrome',headless:true});
  const p=await browser.newPage({viewport:{width:1200,height:800},locale:'en-US'});
  const errors=[],requests=[];
  p.on('pageerror',e=>errors.push(e.message));
  p.on('request',r=>{if(r.url()!==url.href)requests.push(r.url())});
  const text=id=>p.locator('#'+id).textContent();
  let checked=0;
  async function verify(x,y,z){
    const label=[x,y,z].join(' · ')+'   value '+value(x,y,z);
    await p.waitForFunction(s=>document.getElementById('cursor').textContent===s,label,{timeout:5000});
    assert.deepEqual(await p.locator('#axes input').evaluateAll(items=>items.map(el=>el.valueAsNumber)),[x,y,z]);
    const views=await p.locator('figure canvas').evaluateAll(cs=>cs.map(c=>Array.from(c.getContext('2d').getImageData(0,0,96,96).data)));
    for(let j=0;j<3;j++)for(let v=0;v<96;v++)for(let u=0;u<96;u++){
      const a=u-48,b=47-v;
      const [i,k,l]=[[x+a,y+b,z],[x+a,y,z+b],[x,y+a,z+b]][j];
      const n=value(i,k,l);
      let rgb=i<0||k<0||l<0||i>=w||k>=h||l>=d?[10,30,53]:[n,n,n];
      if((a===0&&Math.abs(b)>=3&&Math.abs(b)<=7)||(b===0&&Math.abs(a)>=3&&Math.abs(a)<=7))rgb=[255,197,112];
      const q=(v*96+u)*4;
      assert.deepEqual(views[j].slice(q,q+4),[...rgb,255]);checked++;
    }
  }
  try{
    await p.goto(url.href);
    assert.equal(await text('count'),'1,256 / 1,256');
    await p.click('#next');
    assert.equal(await text('coords'),'XYZ  252.25   554.25   240.25');
    await p.locator('#layers input').first().uncheck();
    assert.equal(await text('count'),'804 / 1,256');
    assert.equal(await text('selected'),'No point selected');
    await p.click('[data-view=XY]');
    await p.locator('#plot').press('ArrowLeft');
    assert.equal(await p.locator('[data-view="3D"]').getAttribute('aria-pressed'),'true');
    await p.locator('#z').press('ArrowLeft');
    assert.equal(await p.locator('#width').inputValue(),'200');
    await p.setInputFiles('#file',files());
    await verify(59,54,50);
    await p.click('#next');await verify(0,0,0);
    assert.equal(await text('selected'),'<test>');
    await p.click('#next');await verify(118,108,100);
    await p.evaluate(()=>{for(let i=0;i<21;i++)document.getElementById('next').click()});
    await verify(0,0,0);
    await p.setInputFiles('#file',files(raw.subarray(1)));
    await p.waitForFunction(()=>document.getElementById('note').textContent.includes('byte count'));
    await verify(0,0,0);
    await p.setInputFiles('#file',files(raw,'unrelated.raw'));
    await p.waitForFunction(()=>document.getElementById('note').textContent.includes('filename'));
    await p.setInputFiles('#file',files(raw,'sample.raw',false));
    await verify(59,54,50);
    assert.equal(await text('count'),'0 / 0');
    await p.locator('figure canvas').first().scrollIntoViewIfNeeded();
    const box=await p.locator('figure canvas').first().boundingBox();
    await p.mouse.click(box.x+box.width*51.5/96,box.y+box.height*45.5/96);
    await verify(62,56,50);
    await p.locator('#axes input').last().press('ArrowRight');
    await verify(62,56,51);
    await p.click('#reset');
    assert.equal(await text('count'),'1,256 / 1,256');
    assert.equal(await p.locator('#slices').isVisible(),false);
    await p.setViewportSize({width:390,height:844});
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
    console.log('PASS',checked,'RGBA pixels, annotation filters, stale reads, file mismatch, mobile width and no external requests');
  }finally{await browser.close()}
}
run().catch(err=>{console.error(err);process.exitCode=1});
