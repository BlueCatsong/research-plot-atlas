// Plot Atlas project files are local data, never evaluated as source.
function saveSession(){
 const {cfg,pal,h,data}=lab;
 const project=JSON.stringify({format:'plot-atlas-lines',version:1,pal,cfg,h,data});
 saveBlob('atlas_lines.json',project,'application/json;charset=utf-8')
}
function readSession(content){
 const input=JSON.parse(content.replace(/^\uFEFF/,''));
 const need=(test,msg='不是可读的折线工程，请选择工作台保存的 JSON。')=>{if(!test)throw Error(msg)};
 const list=(x,min,max)=>Array.isArray(x)&&x.length>=min&&x.length<=max;
 const text=(x,max)=>typeof x==='string'&&x.length<=max&&!/[\u0000-\u001f\u007f]/.test(x);
 const range=(n,a,b)=>Number.isFinite(n)&&n>=a&&n<=b;
 const flag=x=>typeof x==='boolean';
 const index=(x,n)=>Number.isInteger(x)&&x>=0&&x<n;
 need(input&&input.format==='plot-atlas-lines'&&input.version===1&&typeof input.pal==='string'&&Object.hasOwn(palettes,input.pal));
 const {h,data,cfg,pal}=input;
 need(list(h,2,13)&&h.every(q=>text(q,128))&&list(data,2,50000),'列名或行数超出工作台范围。');
 const values=Array(h.length).fill(false);
 data.forEach((row,i)=>{
    need(list(row,h.length,h.length)&&Number.isFinite(row[0])&&(!i||row[0]>data[i-1][0]),'横坐标需要严格递增，数据列数须与表头一致。');
    row.forEach((v,j)=>{if(j&&v===null){row[j]=NaN;return}need(Number.isFinite(v),'数据列需为数值或缺测值。');values[j]=true});
 });
 need(values.every(Boolean),'至少有一路信号完全缺测。');
 need(cfg&&text(cfg.title,128)&&text(cfg.xlabel,128)&&text(cfg.ylabel,128)&&['Arial','Times New Roman','Microsoft YaHei'].includes(cfg.font));
 need(flag(cfg.grid)&&flag(cfg.ordered)&&range(cfg.width,.7,4)&&range(cfg.size,2.5,12)&&Number.isInteger(cfg.marks)&&range(cfg.marks,0,32));
 need(list(cfg.series,h.length-1,h.length-1)&&cfg.series.some(v=>v&&v.show));
 const series=cfg.series.map(s=>{
   need(s&&text(s.name,128)&&text(s.color,7)&&/^#[A-Fa-f0-9]{6}$/.test(s.color)&&
      typeof s.ls==='string'&&Object.hasOwn(styleNames,s.ls)&&typeof s.marker==='string'&&Object.hasOwn(markNames,s.marker)&&flag(s.fill)&&flag(s.show));
   return {name:s.name,color:s.color,ls:s.ls,marker:s.marker,fill:s.fill,show:s.show};
 });
 need(list(cfg.zones,0,2));
 const zones=cfg.zones.map(z=>{
    need(list(z,2,2)&&range(z[0],data[0][0],data.at(-1)[0])&&range(z[1],data[0][0],data.at(-1)[0])&&z[0]<z[1]);
    const rows=data.filter(r=>r[0]>=z[0]&&r[0]<=z[1]);
    need(rows.length>=2&&rows.some(r=>series.some((s,j)=>s.show&&Number.isFinite(r[j+1]))),'放大区域没有可见数据。');
    return z
 });
 need(list(cfg.notes,0,data.length*series.length));
 const notes=cfg.notes.map(obj=>{
    need(obj&&index(obj.i,data.length)&&index(obj.j,series.length)&&Number.isFinite(data[obj.i][obj.j+1])&&text(obj.text,256));
    need(range(obj.dx,-1000,1000)&&range(obj.dy,-700,700));
    return {j:obj.j,i:obj.i,text:obj.text,dx:obj.dx,dy:obj.dy}
 });
 return {h,data,pal,cfg:{title:cfg.title,xlabel:cfg.xlabel,ylabel:cfg.ylabel,font:cfg.font,width:cfg.width,size:cfg.size,
        marks:cfg.marks,grid:cfg.grid,ordered:cfg.ordered,series,zones,notes}}
}
function sessionButtons(parent,err){
 const load=el('input');load.type='file';load.accept='.json';load.hidden=true;load.id='loadSession';
 const read=btn('打开工程','textbutton',()=>load.click(),'book','从本机读取折线工作台 JSON');
 const save=btn('保存工程','textbutton',saveSession,'download','保存可继续编辑的本地图表、样式和原始数据');
 read.id='openSession';save.id='saveSession';
 load.onchange=async()=>{
    if(!load.files.length)return;
    try{
       const file=load.files[0];if(file.size>32*1024*1024)throw Error('请选择 32 MB 以内的折线工程。');
       const project=readSession(await file.text());
       ++studioSerial;
       customData={h:project.h,data:project.data,filename:file.name};
       lab={...project,key:'local',n:1,filename:file.name,hover:null};
       lmode='note';editingNote=-1;renderLab();toast('已恢复曲线、配色、放大范围和标注')
    }catch(e){err.hidden=false;err.textContent=e.message;load.value=''}
 };
 parent.append(load,read,save)
}
