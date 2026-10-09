/** Add/replace PNG physical resolution without decoding or recompressing pixels. */
import {crc32} from 'node:zlib';

const SIGNATURE=Buffer.from([137,80,78,71,13,10,26,10]);

export function withPngResolution(png,dpi){
  if(!Buffer.isBuffer(png) || !png.subarray(0,8).equals(SIGNATURE)) throw new Error('Invalid PNG signature');
  const pixelsPerMetre=Math.round(dpi/.0254);
  if(!Number.isFinite(dpi) || dpi<=0 || pixelsPerMetre<1 || pixelsPerMetre>0xffffffff) throw new Error('PNG resolution cannot be represented');
  const payload=Buffer.alloc(9);
  payload.writeUInt32BE(pixelsPerMetre,0);payload.writeUInt32BE(pixelsPerMetre,4);payload[8]=1;
  const physical=Buffer.alloc(21);
  physical.writeUInt32BE(9,0);physical.write('pHYs',4,'ascii');payload.copy(physical,8);
  physical.writeUInt32BE(crc32(physical.subarray(4,17)),17);
  const parts=[SIGNATURE];let offset=8,index=0,ended=false;
  while(offset<png.length){
    if(offset+12>png.length) throw new Error('Truncated PNG chunk');
    const length=png.readUInt32BE(offset),end=offset+length+12;
    if(end>png.length) throw new Error('Truncated PNG payload');
    const type=png.toString('ascii',offset+4,offset+8);
    if(crc32(png.subarray(offset+4,end-4))!==png.readUInt32BE(end-4)) throw new Error('PNG chunk CRC mismatch: '+type);
    if(index===0 && (type!=='IHDR' || length!==13)) throw new Error('PNG must start with IHDR');
    if(type!=='pHYs') parts.push(png.subarray(offset,end));
    if(index===0) parts.push(physical);
    if(type==='IEND'){
      if(length!==0 || end!==png.length) throw new Error('Invalid PNG IEND/trailing bytes');
      ended=true;
    }
    offset=end;index++;
  }
  if(!ended) throw new Error('PNG lacks IEND');
  return Buffer.concat(parts);
}
