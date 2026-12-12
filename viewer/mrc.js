// MRC2014 local display only. Never guess axis order, sign or byte order.
async function openMRC(file){
  const h=new DataView(await file.slice(0,1024).arrayBuffer());
  if(h.byteLength!==1024||h.getUint32(208)!==0x4d415020)throw Error('Missing MRC header or MAP signature.');
  const stamp=h.getUint16(212),little=stamp===0x4444||stamp===0x4441;
  if(!little&&stamp!==0x1111)throw Error('Unknown MRC machine stamp.');
  const int=offset=>h.getInt32(offset,little),real=offset=>h.getFloat32(offset,little);
  const dims=[int(0),int(4),int(8)],mode=int(12),extra=int(92);
  if(!dims.every(x=>x>0&&x<=65536)||extra<0)throw Error('Invalid MRC dimensions or header length.');
  if(int(64)!==1||int(68)!==2||int(72)!==3)throw Error('This viewer requires XYZ column, row and section order.');
  if(int(88)!==1)throw Error('Expected a single EM volume (ISPG 1).');
  const type=new Map([[0,[1,'getInt8']],[1,[2,'getInt16']],[2,[4,'getFloat32']],[6,[2,'getUint16']]]).get(mode);
  if(!type)throw Error('Unsupported MRC mode. Use 0, 1, 2 or 6.');
  const [size,method]=type,offset=1024+extra;
  if(offset+dims[0]*dims[1]*dims[2]*size!==file.size)throw Error('MRC byte count disagrees with header.');
  const mean=real(84),rms=real(216),min=real(76),max=real(80);
  let low=min,high=max,description='header range';
  if(Number.isFinite(mean)&&Number.isFinite(rms)&&rms>0&&mean>=min&&mean<=max&&max>min){
    low=mean-3*rms;high=mean+3*rms;description='mean ± 3 RMS';
  }
  if(!Number.isFinite(low)||!Number.isFinite(high)||high<=low){
    // Files with unknown statistics use the first three visible planes.
    low=high=null;description='first view range';
  }
  return {dims,file,name:file.name,size,offset,method,little,mode,low,high,description};
}
