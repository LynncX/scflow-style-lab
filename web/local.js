"use strict";
// Dynamic scripts keep the standalone file:// edition usable without a local web server.
const mediaCache = new Map();
const pendingMedia = new Map();
function loadAsset(key, url) {
  pendingMedia.get(key)?.(url);
}
function media(key) {
  if (mediaCache.has(key)) return mediaCache.get(key);
  const script = document.createElement("script");
  const item = new Promise((resolve, reject) => {
    pendingMedia.set(key, url => {
      pendingMedia.delete(key);
      resolve(url);
    });
    script.src = `media/${key}.js`;
    script.onerror = script.onload = () => {
      script.remove();
      if (pendingMedia.delete(key)) reject(new Error("无法加载样片，请保持工作台文件夹完整"));
    };
    document.head.append(script);
  }).catch(error => { mediaCache.delete(key); throw error; });
  mediaCache.set(key, item);
  if (mediaCache.size > 55) mediaCache.delete(mediaCache.keys().next().value);
  return item;
}

async function imageOf(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}
function canvas(size, width = size) {
  const element = document.createElement("canvas");
  element.width = width;
  element.height = size;
  return element.getContext("2d", {willReadFrequently:true});
}
function centerCrop(ctx, img, size, x = 0) {
  const w = img.naturalWidth, h = img.naturalHeight, s = Math.min(w, h);
  ctx.drawImage(img, (w-s)/2, (h-s)/2, s, s, x, 0, size, size);
}
function squarePNG(image){
  const size=Math.min(1024,image.naturalWidth,image.naturalHeight);
  const ctx=canvas(size);
  ctx.fillStyle="#fff";
  ctx.fillRect(0,0,size,size);
  centerCrop(ctx,image,size);
  return ctx.canvas.toDataURL("image/png");
}
async function readPhoto(file) {
  if (!["image/jpeg","image/png","image/webp"].includes(file.type) || file.size > 20*1024*1024)
    throw new Error("请选择小于 20 MB 的 JPG、PNG 或 WebP 图片");
  const url = URL.createObjectURL(file);
  try {
    const image = await imageOf(url);
    return {src:squarePNG(image), name:file.name};
  } catch {throw new Error("无法读取图片，请检查文件是否完整");}
  finally { URL.revokeObjectURL(url); }
}

async function sideBySide(before, after) {
  const ctx = canvas(512, 1024);
  const [left, right] = await Promise.all([before, after].map(imageOf));
  centerCrop(ctx, left, 512);
  centerCrop(ctx, right, 512, 512);
  return ctx.canvas.toDataURL();
}

// Browser-only preview for unmeasured combinations. Match luminance quantiles
// to a reference palette, then smooth low-variance neighborhoods (Kuwahara).
async function palettePreview(src, refs, redraw, amount) {
  const n = 512, count = n*n;
  const ctx = canvas(n);
  const images = await Promise.all([src,...refs].map(imageOf));
  const pixels = images.map(img => {
    centerCrop(ctx, img, n);
    return ctx.getImageData(0,0,n,n).data;
  });
  const source = pixels.shift();
  const luminance = (a,i) => (54*a[i]+183*a[i+1]+19*a[i+2]) >> 8;
  const histogram = new Uint32Array(256);
  const bins = Array.from({length:256}, () => [0,0,0,0]);
  for (let i=0; i<source.length; i+=4) {
    histogram[luminance(source,i)]++;
    for (const ref of pixels) {
      const bin = bins[luminance(ref,i)];
      for (let c=0; c<3; c++) bin[c] += ref[i+c];
      bin[3]++;
    }
  }
  const colors = [];
  let refIndex=0, cumulative=bins[0][3], previous=0;
  for (let y=0; y<256; y++) {
    const rank = (previous+histogram[y]/2)*pixels.length;
    while (refIndex<255 && (cumulative<rank || !bins[refIndex][3])) cumulative+=bins[++refIndex][3];
    const b=bins[refIndex];
    colors.push(b.slice(0,3).map(v => v/(b[3] || 1)));
    previous+=histogram[y];
  }

  const stride=n+1, area=stride*stride;
  const sums=Array.from({length:5},()=>new Float64Array(area));
  for (let y=1; y<=n; y++) {
    const row=[0,0,0,0,0];
    for (let x=1; x<=n; x++) {
      const p=(y-1)*n+x-1, i=4*p, k=y*stride+x, l=luminance(source,i);
      for (let c=0; c<5; c++) {
        row[c]+= c<3 ? source[i+c] : c===3 ? l : l*l;
        sums[c][k]=row[c]+sums[c][k-stride];
      }
    }
  }
  const output=ctx.createImageData(n,n);
  const strength=.3+amount*.075, radius=redraw-1;
  const offsets=[-radius,0];
  const rect=(a,start,end,top,bottom)=>a[bottom+end]-a[bottom+start]-a[top+end]+a[top+start];
  for (let y=0; y<n; y++) for (let x=0; x<n; x++) {
    const i=(y*n+x)*4;
    let min=Infinity, left, right, top, bottom, area, tone;
    for (const dy of offsets) for (const dx of offsets) {
      const l=Math.max(0,x+dx), r=Math.min(n,x+dx+radius+1);
      const t=Math.max(0,y+dy)*stride, b=Math.min(n,y+dy+radius+1)*stride;
      const size=(b-t)/stride*(r-l), mean=rect(sums[3],l,r,t,b)/size;
      const variance=rect(sums[4],l,r,t,b)/size-mean*mean;
      if (variance<min) {
        min=variance; left=l; right=r; top=t; bottom=b; area=size; tone=mean;
      }
    }
    const color=colors[Math.round(tone)];
    const ref=pixels[(x+y)%pixels.length];
    const grain=(luminance(ref,i)-luminance(ref,(i+4*5)%(count*4)))*.13;
    for (let c=0;c<3;c++) {
      const base=rect(sums[c],left,right,top,bottom)/area;
      const paint=base*(1-strength) + color[c]*strength + grain;
      output.data[i+c]=paint*(.58+redraw*.056)+source[i+c]*(.42-redraw*.056);
    }
    output.data[i+3]=255;
  }
  ctx.putImageData(output,0,0);
  return ctx.canvas.toDataURL();
}

function saveFile(name, data) {
  const link=document.createElement("a");
  const object=data instanceof Blob;
  link.href=object ? URL.createObjectURL(data) : data;
  link.download=name.replace(/[\\/:*?"<>|]/g,"_");
  document.body.append(link);
  link.click();
  link.remove();
  if (object) setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
function jsonFile(value) {
  return new Blob([JSON.stringify(value,null,2)], {type:"application/json;charset=utf-8"});
}
function pngBytes(src) {
  return Uint8Array.from(atob(src.split(",")[1]), ch=>ch.charCodeAt(0));
}

// ZIP with UTF-8 names and stored PNGs. Avoid recompressing images.
function zipFiles(entries) {
  const u16 = value=>new Uint8Array([value, value>>>8]);
  const u32 = value=>new Uint8Array([value,value>>>8,value>>>16,value>>>24]);
  const crcTable = Uint32Array.from({length:256},(_,v)=>{
    for (let i=0;i<8;i++) v=(v>>>1) ^ (v&1 ? 0xedb88320 : 0);
    return v;
  });
  const encoder = new TextEncoder(), blocks=[], index=[];
  let offset=0;
  const now=new Date(), time=now.getHours()<<11 | now.getMinutes()<<5 | now.getSeconds()>>1;
  const day=(now.getFullYear()-1980)<<9 | (now.getMonth()+1)<<5 | now.getDate();
  for (const [path,data] of entries) {
    const name=encoder.encode(path.replace(/[\\/:*?"<>|]/g,"_"));
    let crc=-1;
    for (const byte of data) crc=(crc>>>8) ^ crcTable[(crc^byte)&255];
    const fields=[u16(20),u16(0x800),u16(0),u16(time),u16(day),u32(~crc),
      u32(data.length),u32(data.length),u16(name.length),u16(0)];
    const header=new Blob([u32(0x04034b50),...fields,name]);
    blocks.push(header,data);
    index.push(u32(0x02014b50),u16(20),...fields,u16(0),u16(0),u16(0),u32(0),u32(offset),name);
    offset+=header.size+data.length;
  }
  const directory=new Blob(index), size=u16(entries.length);
  return new Blob([...blocks,directory,u32(0x06054b50),u32(0),size,size,u32(directory.size),u32(offset),u16(0)],
    {type:"application/zip"});
}
