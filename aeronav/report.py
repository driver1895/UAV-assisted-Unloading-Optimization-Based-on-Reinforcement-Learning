"""Offline, dependency-free replay of recorded B0 runs."""

import json
from pathlib import Path


def report(folder):
    root = Path(folder)

    def read(path):
        return json.loads((root / path).read_text(encoding="utf8"))

    config = read("manifest.json")["config"]
    runs = []
    for row in read("summary.json")["episodes"]:
        name = row["name"]
        if not name.isascii() or not name.replace("-", "").isalnum():
            raise ValueError("Invalid episode key")
        episode = read(name + ".json")
        runs.append(episode)
    data = json.dumps([config, runs], separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    path = root / "replay.html"
    path.write_text(HTML.replace("PAYLOAD", data), encoding="utf8")
    print(path.resolve())
    return path


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AeroNav · 闭环轨迹回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1821;color:#e3edf3;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1200px,94%);margin:4vh auto}header,.bar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
small,label,p{color:#9eb3c4}small{letter-spacing:2px;font:600 12px monospace;color:#64dfc3}
h1{margin:6px 0;font-size:clamp(24px,3vw,35px)}h2{margin:0 0 14px;font-size:16px}strong{color:#70e3c9}
button,select{padding:10px 16px;background:#193244;border:1px solid #385364;border-radius:8px;color:inherit;font:inherit;cursor:pointer}
button{background:#77efd0;color:#112f35;font-weight:bold;min-width:85px}
section,aside{padding:20px;border-radius:16px;border:1px solid #263e4c;background:#122430}
.grid{display:grid;grid-template-columns:2.25fr 1fr;gap:16px;margin:22px 0 16px}
canvas{width:100%;display:block;border-radius:6px}#depth{image-rendering:pixelated}
.row{display:flex;justify-content:space-between;margin-top:10px;font-variant-numeric:tabular-nums}
#track{height:34px;margin-top:15px}input{width:100%;accent-color:#70e3c9;cursor:pointer}#status{color:#ffbc75}
p{font-size:14px}#time{font:16px monospace} @media(max-width:760px){.grid{grid-template-columns:1fr}aside canvas{max-width:340px}}
</style>
<main><header><div><small>AERONAV &nbsp; / &nbsp; PHASE 01 &nbsp; · &nbsp; CPU</small><h1>视觉中断下的仓库导航</h1>
<label id="total"></label></div><select id="pick" aria-label="选择回合"></select></header>
<div class="grid"><section><h2>俯视轨迹　<label>起点 ○　目标 ◎　已飞轨迹 <strong>━</strong></label></h2>
<canvas id="map" width="1152" height="480"></canvas>
<div class="row"><span id="speed"></span><span id="length"></span></div>
<p id="summary"></p></section>
<aside><h2>策略可见的最近一帧</h2><canvas id="depth"></canvas>
<div class="row"><span id="frame"></span><b id="status"></b></div>
<div class="row"><label>图像年龄</label><strong id="age"></strong></div>
<p>按采集位姿重算深度。亮色近，暗色远，灰蓝色表示无效像素。中断期间沿用旧图像。</p></aside></div>
<section><div class="bar"><button id="play">播放</button><span id="time"></span>
<label>图像年龄　<span style="color:#ffb16a">橙色表示阻断交付</span></label>
<select id="rate" aria-label="回放速度"><option value=".25">0.25×</option><option selected value="1">1×</option><option value="2">2×</option></select></div>
<canvas id="track" width="1200" height="60"></canvas><input id="seek" aria-label="仿真时间" type="range" min="0" step="1" value="0"></section>
<p>开发集 · B0 几何规划器 · 静态障碍 · 质点动力学。地图与完整轨迹仅用于离线检查。末点沿用最后一次决策的画面。</p></main>
<script>
const [cfg,runs]=PAYLOAD;
const el=id=>document.getElementById(id), put=(id,s)=>el(id).textContent=s;
const scene={aisle:'直道',pillars:'立柱',shelves:'货架'},mode={normal:'正常',burst:'连续中断',shuffle:'分散丢帧'};
const outcome={success:'到达',boundary:'越界',collision:'碰撞',timeout:'超时'};
let run, idx=0, playing=false, clock, animation;
const hz=cfg.physics_hz, pick=el('pick'),seek=el('seek'),cam=el('depth'), W=cam.width=cfg.width,H=cam.height=cfg.height;
runs.forEach(({result:r},i)=>pick.add(new Option(scene[r.scene]+'  /  '+mode[r.mode]+'  /  种子 '+r.seed,i)));
put('total','B0 几何规划器　·　'+runs.filter(r=>r.result.outcome==='success').length+' / '+runs.length+' 回合到达');
// Ray-box intersection in the capture frame, using axial depth.
function render(t){
 const c=cam.getContext('2d'), img=c.createImageData(W,H), L=run.layout;
 const f=t.frame==null?null:run.trace[t.frame], F=W/(2*Math.tan(cfg.fov_deg*Math.PI/360));
 if(f){
  const a=Math.cos(f.yaw||0), b=Math.sin(f.yaw||0), p=f.pos;
  for(let j=0;j<H;j++)for(let i=0;i<W;i++){
   const u=(W/2-i-.5)/F, d=[a-b*u,b+a*u,(H/2-j-.5)/F];
   let z=Math.min(...d.map((v,k)=>Math.abs(v)<1e-12?Infinity:((v>0?L.size[k]:0)-p[k])/v));
   for(const [lo,hi] of L.boxes){
    let near=-Infinity,far=Infinity;
    for(let k=0;k<3;k++){
     if(Math.abs(d[k])<1e-12){if(p[k]<lo[k]||p[k]>hi[k])far=-Infinity;continue}
     let m=(lo[k]-p[k])/d[k],n=(hi[k]-p[k])/d[k];
     near=Math.max(near,Math.min(m,n));far=Math.min(far,Math.max(m,n));
    }
    if(near>0&&near<=far)z=Math.min(z,near);
   }
   const v=255-220*(z-cfg.near)/(cfg.far-cfg.near);
   img.data.set(z>=cfg.near&&z<=cfg.far?[v,v,v,255]:[34,57,76,255],4*(j*W+i));
  }
 }
 c.putImageData(img,0,0);
}
function draw(){
 const {layout:L,trace:T,end}=run,t=T[idx]||end,f=T[idx]||T[T.length-1], c=el('map').getContext('2d');
 const x=p=>1152*p[0]/L.size[0], y=p=>480*(1-p[1]/L.size[1]);
 c.fillStyle='#09171f';c.fillRect(0,0,1152,480);c.fillStyle='#193440';
 for(let i=0;i<1152;i+=48)c.fillRect(i,0,1,480);
 for(let j=0;j<480;j+=48)c.fillRect(0,j,1152,1);
 for(const [a,b] of L.boxes){c.fillStyle='#526d81';c.fillRect(x(a),y(b),x(b)-x(a),y(a)-y(b))}
 function circle(p,r,color,fill=false){c.beginPath();c.arc(x(p),y(p),r,0,Math.PI*2);c.strokeStyle=c.fillStyle=color;c.lineWidth=3;fill?c.fill():c.stroke()}
 function path(n,color){c.beginPath();c.moveTo(x(L.start),y(L.start));for(let i=0;i<=n;i++){const p=(T[i]||end).pos;c.lineTo(x(p),y(p))}c.strokeStyle=color;c.lineWidth=4;c.stroke()}
 path(T.length,'#305766');path(idx,'#77efd0');circle(L.start,10,'#fff');circle(L.goal,48*cfg.goal_radius,'#ffe3a0');circle(L.goal,5,'#ffe3a0',true);
 circle(t.pos,11,f.suppressed?'#ffb16a':'#77efd0',true);circle(t.pos,16,'#fff');
 render(f);seek.value=idx;
 put('frame',f.frame==null?'无图像':'帧 #'+f.frame);
 put('status',f.suppressed?'交付中断':f.fresh?'新帧':f.frame==null?'等待首帧':'沿用旧帧');
 put('age',f.age<0?'—':Math.round(f.age*1000)+' ms');
 put('speed','合速度　'+Math.hypot(...t.vel).toFixed(2)+' m/s');
 put('time',(t.tick/hz).toFixed(2)+' / '+(end.tick/hz).toFixed(2)+' s');
}
function stop(){playing=false;cancelAnimationFrame(animation);put('play','播放')}
function loadRun(){
 stop();run=runs[+pick.value];const r=run.result,T=run.trace;
 seek.max=T.length;
 idx=T.reduce((best,t,i)=>t.age>T[best].age?i:best,0);
 if(!r.suppressed)idx=Math.floor(T.length/2);
 put('length','全程　'+r.distance_m.toFixed(2)+' m');
 put('summary',outcome[r.outcome]+'　·　用时 '+r.seconds.toFixed(2)+' s　·　阻断 '+r.suppressed+' 个交付时隙　·　最大图像年龄 '+Math.round(r.max_age_ms)+' ms');
 const c=el('track').getContext('2d'), w=1200/T.length;c.clearRect(0,0,1200,60);
 T.forEach((t,i)=>{c.fillStyle=t.suppressed?'#ffb16a':'#50bcae';c.fillRect(i*w,60,w,-Math.max(1,t.age*60000/Math.max(1,r.max_age_ms)))});
 draw()
}
function advance(now){
 const time=(now-clock)/1000*hz*(+el('rate').value);
 while(idx<run.trace.length&&(run.trace[idx+1]||run.end).tick<=time)idx++;
 draw();if(idx===run.trace.length)stop();else animation=requestAnimationFrame(advance)
}
el('play').onclick=()=>{if(playing)return stop();if(idx===run.trace.length)idx=0;playing=true;put('play','暂停');
 clock=performance.now()-1000*run.trace[idx].tick/hz/(+el('rate').value);animation=requestAnimationFrame(advance)};
seek.oninput=()=>{stop();idx=+seek.value;draw()};
el('rate').onchange=()=>{if(playing){stop();el('play').onclick()}};
pick.onchange=loadRun;pick.value=Math.max(0,runs.findIndex(r=>r.result.name==='shelves-0-burst'));loadRun();
</script></html>"""
