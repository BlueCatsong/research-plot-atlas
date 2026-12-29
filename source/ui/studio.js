// Interactive annotation and style editor. Numeric data stays inside the tab.
const labKeys=['zoom_dual','multi_style','zoom_stack','multipeak','multiline','end_label','marker_line','line_gaps','align_peak','phase_lines','threshold_window','inset_zoom','dropout_zoom','cross_lines','difference_fill','line_facet','stacked_timeseries','focus_context','index_lines','envelope_bundle','tracking_board','impact_board','stagger_step','relative_base','slope_track','cumsum_lines','rolling_rms','drift_board','rolling_trend','time_dist','function_curve','gradient_profiles','frequency_fan','event_cycle'];
function isLabReady(c){return !!c&&labKeys.includes(c.key)}
const markNames={o:'圆形',s:'方形','^':'上三角',D:'菱形',v:'下三角','<':'左三角','>':'右三角',p:'五角星',h:'六边形',X:'交叉','*':'星号','+':'加号',none:'无标记'};
const markCodes=Object.keys(markNames).slice(0,12),styleNames={'-':'实线','--':'虚线','-.':'点划线',':':'点线'},dash={'-':'','--':'10 5','-.':'10 4 2 4',':':'2 4'};
const seriesStyle=['-','--','-.',':','-','--',':','-.','-','--','-.',':'];
let lab=null,lmode='note',studioSerial=0,windowDrag=null,editingNote=-1,customData=null;
const NS="http://www.w3.org/2000/svg";
function sv(parent,tag,attrs={},text){
 const elem=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))if(v!==''&&v!=null)elem.setAttribute(k,String(v));if(text!==undefined)elem.textContent=text;
 parent.append(elem);return elem
}
function num(x){if(!Number.isFinite(x))return '';if(!x)return '0';const u=Math.abs(x);if(u<.0001||u>99999)return x.toExponential(2);return Number(x.toPrecision(5)).toString()}
function ticks(a,b,count){
 const d=(b-a)/count;if(!(d>0)||!isFinite(d))return [a,b];
 const size=10**Math.floor(Math.log10(d)),f=d/size;
 const step=(f>=7.5?10:f>=3.5?5:f>=2.3?2.5:f>=1.45?2:1)*size;
 const start=Math.ceil(a/step-1e-8);const stop=Math.floor(b/step+1e-8);let v=[];
 for(let k=0;k<Math.min(stop-start+1,40);k++)v.push(Number(((start+k)*step).toPrecision(12)));
 return v;
}
function quoteCSV(x){const t=String(x);return /[",\r\n]/.test(t)?'"'+t.replaceAll('"','""')+'"':t}
function parseNumeric(raw){
 const input=raw.replace(/^\uFEFF/,'').trim().split(/\r\n|\n|\r/).filter(x=>x.trim().length);
 if(input.length<2)throw Error('至少需要两行数值。');
 const headerText=input[0].replace(/"(?:[^"]|"")*"/g,'');const delim=headerText.includes('\t')?'\t':headerText.includes(';')?';':',';
 function fields(line){
    let out=[],t='',quoted=false;
    for(let i=0;i<line.length;i++){
      const c=line[i];
      if(c==='"'){if(quoted&&line[i+1]==='"'){t+='"';i++}else quoted=!quoted}
      else if(!quoted&&c===delim){out.push(t.trim());t=''}else t+=c;
    }
    if(quoted)throw Error('CSV 引号不配对。');out.push(t.trim());return out
 }
 const first=fields(input[0]),hasHead=first[0]===''||!Number.isFinite(Number(first[0]));
 const header=hasHead?first:first.map((_,i)=>i?'S'+String(i).padStart(2,'0'):'X');
 if(header.length<2||header.length>13)throw Error('工作台支持一列横坐标和 1 至 12 路数值信号。');
 if(input.length-(hasHead?1:0)>50000)throw Error('当前离线编辑器一次最多显示 50,000 个采样点，请先在脚本中分段。');
 const data=[];
 for(let i=+hasHead;i<input.length;i++){
   const row=fields(input[i]);if(row.length!==header.length)throw Error('第 '+(i+1)+' 行的列数与首行不一致。');
   const v=row.map((z,j)=>{if(j&&(!z||/^(nan|na|null)$/i.test(z)))return NaN;const x=Number(z);if(!z||!Number.isFinite(x))throw Error('第 '+(i+1)+' 行第 '+(j+1)+' 列需要数值。');return x});
   if(data.length&&v[0]<=data.at(-1)[0])throw Error('首列必须按严格递增顺序排列，第 '+(i+1)+' 行有重复或倒序。');
   data.push(v)
 }
 if(data.length<2)throw Error('至少需要两个横坐标。');
 for(let j=1;j<header.length;j++)if(!data.some(row=>isFinite(row[j])))throw Error('第 '+(j+1)+' 列没有有效数值。');
 return {h:header.map((v,i)=>(v||('S'+i)).slice(0,60)),data}
}
function newLab(source,key,n,filename=''){
 const {data,h}=source;const c=byKey.get(key),m=c?.cases[n-1];
 const pal=m?.palette||(h.length>9?'duo':'balance'),P=palettes[pal].colors;
 const cfg={xlabel:m?.x||h[0],ylabel:m?.y||'Response',title:'',width:2.05,size:6,marks:11,grid:false,font:'Times New Roman',ordered:false,zones:[],notes:[],series:h.slice(1).map((name,j)=>({name,color:P[j%P.length],ls:seriesStyle[j],marker:markCodes[j],show:true,fill:false}))};
 lab={...source,key,n,filename,pal,cfg,hover:null};
 const x0=data[0][0],span=data.at(-1)[0]-x0;
 const z=[['zoom_dual','zoom_stack'],['dropout_zoom'],['tracking_board','inset_zoom']];
 if(z[0].includes(key))cfg.zones=[[.245,.395],[.66,.801]];
 if(z[1].includes(key))cfg.zones=[[.691,.765]];
 if(z[2].includes(key))cfg.zones=[[.249,.363]];
 cfg.zones=cfg.zones.map(reg=>reg.map(v=>+(x0+span*v).toPrecision(10)));
 if(key==='event_cycle'){
    const maxVals=data.map(row=>Math.max(...row.slice(1)));const time=data[maxVals.indexOf(Math.max(...maxVals))][0];
    cfg.zones=[[Math.max(x0,time-.1*span),Math.min(x0+span,time+.1*span)]]
 }
 if(key==='multipeak')peakNotes();
 lmode='note';editingNote=-1
}
function usePalette(key,ordered=lab.cfg.ordered){
 const {cfg}=lab,colors=ordered?palettes[key].raw:palettes[key].colors;
 lab.pal=key;cfg.ordered=ordered;
 cfg.series.forEach((st,j)=>st.color=colors[j%colors.length]);renderLab()
}
function peakNotes(){
 const {data,cfg}=lab;let list=[];
 cfg.series.forEach((v,j)=>{if(!v.show)return;let i=-1;for(let z=0;z<data.length;z++)if(isFinite(data[z][j+1])&&(i<0||data[z][j+1]>data[i][j+1]))i=z;if(i>=0)list.push({j,i,text:v.name+'  '+num(data[i][j+1]),dx:0,dy:45})});
 list.sort((u,v)=>u.i-v.i);
 cfg.notes=list;
 const {x0,x1,y0,y1,base}=labBounds(),rowCount=Math.ceil(list.length/6),cols=Math.ceil(list.length/rowCount);
 const slot=Math.min(845/cols,Math.max(115,...list.map(q=>[...q.text].reduce((v,l)=>v+(l.charCodeAt(0)>255?14.2:7.5),22))));
 const peakX=q=>845*(data[q.i][0]-x0)/(x1-x0);
 // Neighbouring time points stay in neighbouring slots, even with two rows of labels.
 const groups=Array.from({length:cols},(_,j)=>list.slice(j*rowCount,(j+1)*rowCount));
 const first=slot/2,last=845-first;
 const px=groups.map(g=>g.reduce((a,b)=>a+peakX(b),0)/g.length);
 // Project target positions onto a line of non-overlapping slots.
 const pools=[];
 px.forEach((v,j)=>{
    pools.push({sum:v-j*slot,n:1});
    while(pools.length>1){
      const b=pools.at(-1),a=pools.at(-2);if(a.sum/a.n<=b.sum/b.n)break;
      a.sum+=b.sum;a.n+=b.n;pools.pop()
    }
 });
 let u=0;
 for(const group of pools){
    for(let j=0;j<group.n;j++){
       px[u]=Math.max(first,Math.min(last-(cols-1)*slot,group.sum/group.n))+u*slot;u++
    }
 }
 groups.forEach((group,col)=>{
    group.forEach((q,row)=>{
       const shift=group.length>1?(row?1:-1)*Math.min(23,.15*slot):0;
       q.dx=Math.round(Math.max(42,Math.min(803,px[col]+shift))-peakX(q));
       q.dy=Math.round((base-data[q.i][q.j+1])/(y1-y0)*468+27+row*23)
    })
 })

}
async function loadSample(key,n){
 const id=++studioSerial;if(key==='local'&&customData){newLab(customData,'local',1,customData.filename);renderLab();return}
 const c=byKey.get(key);
 try{const bundle=await bundleFor(c);if(id!==studioSerial)return;const src=parseNumeric(bundle.csv[n-1]);newLab(src,key,n);renderLab()}
 catch(e){toast(e.message)}
}
async function openStudio(key,n=1){
 if($('detail').open)closeDetail();
 state.pane='lab';$('lab').hidden=false;$('gallery').hidden=true;setOn($('home'),false);setOn($('starred'),false);setOn($('studioBtn'),true);
 if(!lab||key){$('lab').replaceChildren(el('p','caption','正在读取本地数据…'));await loadSample(key||'zoom_dual',n)}
 window.scrollTo(0,0)
}
function makeSelect(items,value,fn,title=''){
 const sel=el('select');
 for(const [k,v] of Object.entries(items))sel.append(option(k,v));
 sel.value=String(value);sel.onchange=()=>fn(sel.value);if(title)sel.setAttribute('aria-label',title);return sel
}
function makeInput(type,v,fn,attrs={}){
 const node=el('input');node.type=type;if(type==='checkbox')node.checked=!!v;else node.value=v;
 for(const [k,u] of Object.entries(attrs))node.setAttribute(k,u);
 node.oninput=()=>fn(type==='checkbox'?node.checked:type==='range'?Number(node.value):node.value);
 return node
}
function labBounds(z=null){
 const {data,cfg}=lab;
 const x0=z?z[0]:data[0][0],x1=z?z[1]:data.at(-1)[0];let lo=Infinity,hi=-Infinity;
 data.forEach(row=>{if(row[0]<x0||row[0]>x1)return;cfg.series.forEach((st,j)=>{let v=row[j+1];if(st.show&&Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v)}})});
 if(!isFinite(lo))return null;
 const dy=Math.max(hi-lo,Math.abs(hi)*.001,1e-8);
 const pad=z?Math.max((hi-lo)*.14,labBounds().dy*.012):0;
 const padding=cfg.zones.length?(cfg.notes.length>6?1.55:1.2):.25;
 return {x0,x1,y0:z?lo-pad:lo-.10*dy,y1:z?hi+pad:hi+dy*padding,base:hi,dy};
}
function mark(parent,x,y,st,size){
 const c=st.color,r=size*.56,fill=st.fill?c:'white',k=st.marker;
 if(k==='none'||!Number.isFinite(x+y))return;
 const pen={stroke:c,'stroke-width':1.65,'stroke-linecap':'round','stroke-linejoin':'round',fill};
 if(k==='o')sv(parent,'circle',{cx:x,cy:y,r,...pen});
 else if(k==='s')sv(parent,'rect',{x:x-r,y:y-r,width:r*2,height:r*2,...pen});
 else if(['X','*','+'].includes(k)){
    let d='';
    if(k==='X'||k==='*')d+='M'+(x-r)+' '+(y-r)+'l'+(2*r)+' '+(2*r)+'M'+(x-r)+' '+(y+r)+'l'+(2*r)+' '+(-2*r);
    if(k==='+'||k==='*')d+='M'+(x-r*1.2)+' '+y+'h'+(r*2.4)+'M'+x+' '+(y-r*1.2)+'v'+(r*2.4);
    sv(parent,'path',{d,...pen,fill:'none'})
 }else{
    const start={D:-90,'^':-90,v:90,'<':180,'>':0,p:-90,h:0}[k]??-90;
    const n=k==='p'?10:k==='h'?6:k==='D'?4:3;
    const a=Array.from({length:n},(_,i)=>{const rad=(start+i*360/n)*Math.PI/180,w=r*(k==='p'&&i%2?.58:1.29);return [x+Math.cos(rad)*w,y+Math.sin(rad)*w].join(',')}).join(' ');
    sv(parent,'polygon',{points:a,...pen})
 }
}
function lineSample(host,st,cfg){
 host.replaceChildren();const g=sv(host,'svg',{class:'sample',viewBox:'0 0 64 24'});
 sv(g,'line',{x1:2,x2:62,y1:12,y2:12,stroke:st.color,'stroke-width':cfg.width,'stroke-dasharray':dash[st.ls]});
 if(cfg.marks)mark(g,32,12,st,cfg.size+1)
}
function rangeUsable(z){
 if(!z||!lab)return false;
 const d=lab.data;return z[0]>=d[0][0]&&z[1]<=d.at(-1)[0]&&z[1]>z[0]&&d.filter(row=>row[0]>=z[0]&&row[0]<=z[1]).length>=2&&!!labBounds(z)
}
function setZone(ix,lo,hi){
 const z=[Number(lo),Number(hi)];
 if(!rangeUsable(z)){toast('请选择范围内至少两个采样时刻，并保留有效信号。');return false}
 lab.cfg.zones[ix]=z;lab.cfg.zones=lab.cfg.zones.filter(Boolean);drawLab();refreshNotes();return true
}
function switchMode(mode){
 lmode=mode;$$('[data-mode]',$('lab')).forEach(b=>setOn(b,b.dataset.mode===mode));
 $('modeHelp').textContent=mode==='note'?'在曲线上单击添加标注，拖动标签可调整位置。':'在主图上横向拖选一个时间段，将调整放大窗 '+(mode==='a'?'A':'B')+'。';
 drawLab()
}
function refreshNotes(){
 const {cfg}=lab;$('zList').replaceChildren();$('noteList').replaceChildren();
 for(let k=0;k<2;k++){
   const z=cfg.zones[k];
   if(!z)continue;
   const line=el('div','mini-row');const letter='AB'[k];line.append(el('b','',letter));
   const boxes=z.map((q,i)=>makeInput('number',num(q),()=>{},{step:'any','aria-label':letter+(i===0?' 起始值':' 结束值')}));
   boxes.forEach(v=>v.onchange=()=>{if(!setZone(k,boxes[0].value,boxes[1].value))refreshNotes()});
   line.append(...boxes,btn('','icon',()=>{cfg.zones.splice(k,1);refreshNotes();drawLab()},'x','移除窗口 '+letter));$('zList').append(line)
 }
 if(cfg.zones.length===0)$('zList').append(el('p','labHint','可拖选两个区间，也可用下方按钮自动设置。'));
 cfg.notes.forEach((q,k)=>{
   const row=el('div','mini-row');const input=makeInput('text',q.text,text=>{q.text=text;drawLab()},{maxlength:44,'aria-label':'标注 '+(k+1)});
   const si=el('span','tinyXY',num(lab.data[q.i][0]));si.title=cfg.series[q.j].name+'  ·  X = '+si.textContent;
   si.style.color=cfg.series[q.j].color;
   row.append(si,input,btn('','icon',()=>{cfg.notes.splice(k,1);refreshNotes();drawLab()},'x','删除标注 '+(k+1)));$('noteList').append(row)
 });
 if(!cfg.notes.length)$('noteList').append(el('p','labHint','添加后可在这里编辑文字。'))
}
function drawLab(){
 if(!lab||!$('canvasView'))return;
 const {cfg,data}=lab,host=$('canvasView');host.replaceChildren();
 const svg=sv(host,'svg',{xmlns:NS,class:'canvasSVG pick',viewBox:'0 0 1000 650',width:'1000',height:'650',style:'font-family:'+cfg.font+', Microsoft YaHei, sans-serif','aria-label':'可编辑的多源折线图',role:'img'});
 const ink='#000000',axis='#000000',grid='#dcdcdc';sv(svg,'rect',{width:1000,height:650,fill:'#fff'});
 const txt=(root,x,y,t,at={})=>sv(root,'text',{x,y,'text-anchor':'middle','dominant-baseline':'middle','font-size':15,fill:ink,...at},t);
 const line=(root,x1,y1,x2,y2,at)=>sv(root,'line',{x1,y1,x2,y2,stroke:axis,'stroke-width':1,...at});
 const active=cfg.series.map((st,j)=>st.show?j:-1).filter(j=>j>=0);
 const W=845,H=468,L=108,T=99;
 const defs=sv(svg,'defs',{});const cols=Math.min(active.length,6),rows=Math.ceil(active.length/cols);
 const names=active.map(j=>cfg.series[j].name);
 const longest=Math.max(...names.map(x=>Array.from(x).reduce((n,t)=>n+(t.charCodeAt(0)>255?2:1),0)));
 const itemW=Math.min(884/cols,Math.max(102,55+longest*7.55));
 const legendSize=Math.min(14.2,Math.max(9,(itemW-49)/Math.max(1,longest)*1.8));
 let lineHeight=23;const sim=rows===1?70:56;
 if(cfg.title)txt(svg,520,22,cfg.title,{'font-size':20,'font-weight':650});
 active.forEach((j,p)=>{
    const st=cfg.series[j];const px=L+(W-itemW*cols)*.5+(p%cols)*itemW+4,py=sim+Math.floor(p/cols)*lineHeight;
    line(svg,px,py,px+36,py,{stroke:st.color,'stroke-width':cfg.width,'stroke-dasharray':dash[st.ls]});
    if(cfg.marks)mark(svg,px+18,py,st,cfg.size);
    const label=txt(svg,px+44,py,st.name,{'font-size':legendSize,'text-anchor':'start'});
    if(label.getComputedTextLength()>itemW-50){label.setAttribute('textLength',itemW-50);label.setAttribute('lengthAdjust','spacingAndGlyphs')}
 });
 const drawRegion=(id,left,top,width,height,bounds,clr=ink)=>{
    const {x0,x1,y0,y1}=bounds;const dx=x1-x0,dy=y1-y0;
    const X=v=>left+width*(v-x0)/dx,Y=v=>top+height*(y1-v)/dy;
    const detail=id!=='main',fs=detail?12:14;
    const grp=sv(svg,'g',{'data-region':id});sv(grp,'rect',{x:left,y:top,width,height,fill:'#fff'});
    for(const n of ticks(x0,x1,detail?4:8)){
      const x=X(n);if(cfg.grid)line(grp,x,top,x,top+height,{stroke:grid,'stroke-width':.9});
      line(grp,x,top+height,x,top+height-5,{stroke:axis,'stroke-width':1.2});
      txt(grp,x,top+height+17,num(n),{'font-size':fs})
    }
    for(const v of ticks(y0,y1,detail?3:6)){
      const y=Y(v);if(cfg.grid)line(grp,left,y,left+width,y,{stroke:grid,'stroke-width':.9});
      line(grp,left+5,y,left,y,{stroke:axis,'stroke-width':1.2});txt(grp,left-9,y,num(v),{'font-size':fs,'text-anchor':'end'})
    }
    const clip=sv(defs,'clipPath',{id:'c_'+id});sv(clip,'rect',{x:left,y:top,width,height});
    const paths=sv(grp,'g',{'clip-path':'url(#c_'+id+')'});
    active.forEach(j=>{
      const st=cfg.series[j];let d='',moving=true;let chosen=[];let index0=0;
      for(let i=0;i<data.length;i++){
        const row=data[i],t=row[0],v=row[j+1];if(!isFinite(v)){moving=true;continue}
        if(detail&&((t<x0&&data[i+1]?.[0]<x0)||(t>x1&&data[i-1]?.[0]>x1)))continue;
        d+=(moving?'M':'L')+X(t).toFixed(2)+' '+Y(v).toFixed(2);moving=false;
        if(t>=x0&&t<=x1)chosen.push(i)
      }
      sv(paths,'path',{d,fill:'none',stroke:st.color,'stroke-linejoin':'round','stroke-width':cfg.width*(detail?.78:1),'stroke-dasharray':dash[st.ls]});
      if(st.marker!=='none'&&cfg.marks){
        const gap=Math.max(1,Math.round(chosen.length/cfg.marks));
        for(let i=Math.floor(gap*((j*.381966)%1));i<chosen.length;i+=gap){const row=data[chosen[i]];mark(paths,X(row[0]),Y(row[j+1]),st,cfg.size*(detail?.76:1))}
      }
    });
    sv(grp,'rect',{class:'axisFrame',x:left,y:top,width,height,fill:'none',stroke:axis,'stroke-width':1.47});
    return {X,Y,x0,x1,y0,y1}
 };
 const main=drawRegion('main',L,T,W,H,labBounds(),ink);
 const {X,Y,x0,x1}=main;txt(svg,L+W/2,623,cfg.xlabel,{'font-size':17});txt(svg,24,T+H/2,cfg.ylabel,{'font-size':17,transform:'rotate(-90 24 '+(T+H/2)+')'});
 const details=[];
 cfg.zones.forEach((z,k)=>{
   const info=labBounds(z);if(!info)return;
   const left=cfg.zones.length===1?357:158+407*k,top=128,w=cfg.zones.length===1?451:334,h=146;
   const clr=cfg.series[active[Math.min(k,active.length-1)]].color;
   const u=X(z[0]),v=X(z[1]),y=Y(info.y1),height=Y(info.y0)-y;
   sv(svg,'rect',{x:u,y,width:v-u,height,fill:clr,'fill-opacity':.045,'stroke-width':1.55,stroke:clr,'stroke-dasharray':'6 4'});
   for(let side=0;side<2;side++)line(svg,side?v:u,y,left+side*w,top+h+Math.min(26,Math.max(0,(y-top-h)*.80)),{stroke:clr,opacity:.56,'stroke-dasharray':'5 4','stroke-width':1.1});
   details.push({id:'AB'[k],left,top,w,h,info,clr})
 });
 for(const {id,left,top,w,h,info,clr} of details){
    drawRegion(id,left,top,w,h,info,clr);
    sv(svg,'rect',{x:left+3,y:top+3,width:18,height:18,fill:'white',opacity:.88});
    txt(svg,left+12,top+13,id,{'font-size':13,'font-weight':700,fill:ink})
 }
 const connectors=sv(svg,'g',{});
 cfg.notes.forEach((note,k)=>{
    const st=cfg.series[note.j];if(!st.show||!data[note.i])return;
    const col=st.color,px=X(data[note.i][0]),py=Y(data[note.i][note.j+1]);
    const g=sv(svg,'g',{'data-note':k,style:'cursor:move'});
    const half=Math.min(448,Math.max(48,[...note.text].reduce((a,c)=>a+(c.charCodeAt(0)>255?7.5:4.4),10)));const nx=Math.max(L+Math.min(half+4,W/2),Math.min(L+W-Math.min(half+4,W/2),px+note.dx)),ny=Math.max(113,Math.min(554,py-note.dy));
    note.dx=nx-px;note.dy=py-ny;
    line(connectors,px,py,nx,ny,{stroke:col,'stroke-width':1.4});
    sv(g,'circle',{cx:px,cy:py,r:5.2,fill:col,stroke:'white','stroke-width':1.6});
    const label=txt(g,nx,ny,note.text,{'font-size':14.2,'font-weight':600,fill:ink});
    const maxWidth=2*Math.min(nx-L-5,L+W-nx-5);
    if(label.getComputedTextLength()>maxWidth){label.setAttribute('textLength',maxWidth);label.setAttribute('lengthAdjust','spacingAndGlyphs')}
    const box=label.getBBox();const rect=sv(g,'rect',{x:box.x-4,y:box.y-2,width:box.width+8,height:box.height+4,fill:'white',opacity:.94,rx:3});
    g.insertBefore(rect,label)
 });
 const pt=e=>{const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform(svg.getScreenCTM().inverse())};
 const valueX=p=>Math.min(x1,Math.max(x0,x0+(p.x-L)/W*(x1-x0)));
 let drag=null;
 svg.onpointerdown=e=>{
    if(e.button!==0)return;const p=pt(e);const g=e.target.closest('[data-note]');
    if(g){const note=cfg.notes[+g.dataset.note];drag={kind:'note',g,note,p};svg.setPointerCapture(e.pointerId);return}
    if(p.x<L-5||p.x>L+W+5||p.y<T-5||p.y>T+H+5)return;
    if(lmode!=='note'){
      drag={kind:'zone',p,start:valueX(p),overlay:sv(svg,'rect',{x:p.x,y:T,height:H,width:0,fill:'#0a8270','fill-opacity':.095,stroke:'#287e74','stroke-dasharray':'5 3'})};svg.setPointerCapture(e.pointerId);return
    }
    let q={dist:Infinity};
    data.forEach((row,i)=>{const dx=X(row[0])-p.x;if(Math.abs(dx)>25)return;
       for(const j of active){const dy=Y(row[j+1])-p.y,dist=dx*dx+dy*dy;if(isFinite(dist)&&dist<q.dist)q={i,j,dist}}
    });
    if(q.dist>625){toast('请在主图曲线附近单击，或拖选放大区间。');return}
    const row=data[q.i],old=cfg.notes.findIndex(t=>t.j===q.j&&t.i===q.i);
    if(old>=0){cfg.notes.splice(old,1)}
    else{cfg.notes.push({i:q.i,j:q.j,text:cfg.series[q.j].name+'  '+num(row[q.j+1]),dx:p.x>803?-52:52,dy:42})}
    drawLab();refreshNotes()
 };
 svg.onpointermove=e=>{
   if(!drag)return;const p=pt(e);
   if(drag.kind==='zone'){const x=X(valueX(p));drag.overlay.setAttribute('x',Math.min(x,drag.p.x));drag.overlay.setAttribute('width',Math.abs(x-drag.p.x))}
   else{drag.g.setAttribute('transform','translate('+(p.x-drag.p.x)+' '+(p.y-drag.p.y)+')')}
 };
 svg.onpointerup=e=>{
    if(!drag)return;const p=pt(e);
    if(drag.kind==='note'){const q=drag.note;q.dx=Math.round(q.dx+p.x-drag.p.x);q.dy=Math.round(q.dy-p.y+drag.p.y);drawLab()}
    else{
      const q=[drag.start,valueX(p)].sort((a,b)=>a-b);
      drag.overlay.remove();
      if(lmode==='b'&&!cfg.zones.length){toast('请先选定窗口 A。');switchMode('a')}
      else if(setZone(lmode==='a'?0:1,...q))switchMode('note')
    }
    drag=null
 };
 svg.onpointercancel=()=>{drag=null;drawLab()};
 $$('[data-sample]',$('lab')).forEach(node=>lineSample(node,cfg.series[+node.dataset.sample],cfg));
 $('noteCount').textContent=cfg.notes.filter(n=>cfg.series[n.j].show).length+' 个标注';
 $('zoomCount').textContent=cfg.zones.length+' 个放大窗';
}
