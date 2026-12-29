function csvBody(){return lab.data.map(row=>row.map(v=>isFinite(v)?String(v):'NaN').join(',')).join('\n')+'\n'}
function labExport(lang){
 const cfg=JSON.parse(JSON.stringify(lab.cfg));
 if(lang==='csv'){
    const clean=t=>{let v=String(t).replace(/[\r\n]/g,' ').trim();if(/^[=+\-@]/.test(v))v="'"+v;return quoteCSV(v)};
    return ['atlas_custom.csv',[lab.h[0],...cfg.series.map(v=>v.name)].map(clean).join(',')+'\n'+csvBody()]
 }
 if(lang==='python'){
    cfg.series.forEach(t=>{if(t.marker==='X')t.marker='x'});
    return ['atlas_custom.py',PY_BODY.replace('@JSON@',()=>JSON.stringify(JSON.stringify(cfg))).replace('@DATA@',()=>csvBody().trim())]
 }
 cfg.series.forEach(t=>{if(t.marker==='D')t.marker='d';if(t.marker==='X')t.marker='x'});
 const escaped=JSON.stringify(cfg).replaceAll("'","''").replace(/\u2028/g,'\\u2028').replace(/\u2029/g,'\\u2029');
 return ['atlas_custom.m',MATLAB_BODY.replace('@JSON@',()=>"'"+escaped+"'").replace('@DATA@',()=>csvBody().split('\n').filter(Boolean).map(v=>'    '+v.replaceAll(',',' ')+';').join('\n'))]
}
function exportedSVG(){
 const drawing=$('canvasView').querySelector('svg').cloneNode(true);drawing.removeAttribute('class');drawing.removeAttribute('role');drawing.removeAttribute('aria-label');
 $$('[data-note]',drawing).forEach(n=>{n.removeAttribute('data-note');n.removeAttribute('style')});
 return '<?xml version="1.0" encoding="UTF-8"?>\n'+new XMLSerializer().serializeToString(drawing)
}
async function canvasDownload(type){
 if(type==='svg'){saveBlob('atlas_custom.svg',exportedSVG(),'image/svg+xml;charset=utf-8');return}
 if(type==='png'){
    const url=URL.createObjectURL(new Blob([exportedSVG()],{type:'image/svg+xml;charset=utf-8'}));
    try{const im=new Image();im.src=url;await im.decode();
     const c=document.createElement('canvas');c.width=4000;c.height=2600;const ctx=c.getContext('2d');ctx.drawImage(im,0,0,c.width,c.height);
     const b=await new Promise(resolve=>c.toBlob(resolve,'image/png'));if(!b)throw Error('无法生成图片');
     saveBlob('atlas_custom.png',b,'image/png')
    }catch(e){toast('PNG 导出未完成，请改用 SVG。')}finally{URL.revokeObjectURL(url)}
    return
 }
 const [file,value]=labExport(type);saveBlob(file,type==='csv'?'\uFEFF'+value:value,type==='csv'?'text/csv;charset=utf-8':'text/plain;charset=utf-8')
}
function renderLab(){
 const top=$('lab');const {cfg,data,filename}=lab;
 top.replaceChildren();
 const title=el('div','studioTop'),titles=el('div');
 titles.append(el('h1',null,'折线工作台'),el('p',null,'逐路设置线型与标记，框选细节，标注关键点。数据只在当前页面处理。'));
 const actions=el('div','labActions');
 for(const [k,name,cls] of [['svg','SVG','plain'],['png','PNG 4×','plain'],['csv','CSV','plain'],['python','Python','plain'],['matlab','MATLAB','primary']]){
    const b=btn(name,cls,()=>canvasDownload(k),'download','下载 '+name);b.dataset.export=k;actions.append(b)
 }
 title.append(titles,actions);top.append(title);
 const gridEl=el('div','labGrid'),column=el('div','labLayout'),art=el('div','artboard'),right=el('aside','labPane'),styles=el('div','toolCard');gridEl.append(column,right);column.append(art,styles);top.append(gridEl);
 const pick=el('div','labSource');const samples=Object.fromEntries(labKeys.map(k=>[k,byKey.get(k).cn]));if(customData)samples.local='本地 · '+customData.filename;
 const sc=makeSelect(samples,lab.key,k=>loadSample(k,1),'选择示例类型');sc.id='labSources';
 const scenarioList=byKey.get(lab.key)?.cases.map((m,i)=>[i+1,(i+1)+' · '+m.name])||[[1,'本地数据']];
 const ex=makeSelect(Object.fromEntries(scenarioList),lab.n,n=>loadSample(lab.key,+n),'选择示例场景');ex.id='labCases';
 const up=el('input');up.type='file';up.accept='.csv,.tsv,.txt';up.id='csvImport';up.hidden=true;
 const openFile=btn('导入 CSV','plain fileTrigger',()=>up.click(),'chart');openFile.id='loadCSV';
 const err=el('p','labError');err.hidden=true;err.id='csvError';err.setAttribute('role','alert');
 up.onchange=async()=>{
  if(!up.files.length)return;
  try{
   const file=up.files[0];if(file.size>25*1024*1024)throw Error('请选择 25 MB 以内的 UTF-8 CSV 文件。');
   const parsed=parseNumeric(await file.text());customData={...parsed,filename:file.name};await loadSample('local',1);toast('已载入 '+parsed.data.length+' 行，数据保留在本页')
  }catch(e){err.hidden=false;err.textContent=e.message;up.value=''}
 };
 pick.append(sc,ex,up,openFile);art.append(pick,err);
 const bar=el('div','artbar'),modes=el('div','seg solid');
 for(const [k,name] of [['note','标注点'],['a','框选 A'],['b','框选 B']]){const b=btn(name,'',()=>switchMode(k));b.dataset.mode=k;modes.append(b)}
 const dataInfo=el('span','badge',filename?'本地 · '+filename:'合成数据  ·  '+data.length+' 行 × '+cfg.series.length+' 路');
 bar.append(modes,dataInfo);art.append(bar);
 const hint=el('p','labHint');hint.id='modeHelp';art.append(hint);
 const canvas=el('div');canvas.id='canvasView';art.append(canvas);
 const bottom=el('div','labBottom'),tw=el('div','actions');
 for(const id of ['zoomCount','noteCount']){const v=el('span','labChip');v.id=id;tw.append(v)}
 const sessions=el('div','actions sessionActions');sessionButtons(sessions,err);
 sessions.append(btn('重置当前样式','textbutton',()=>loadSample(lab.key,lab.n),'reload'));bottom.append(tw,sessions);art.append(bottom);
 const hd=el('div','toolTitle');
 const sub=el('h3',null,'每路样式');sub.append(el('small',null,'勾选左侧开关隐藏或显示曲线'));
 const commands=el('div','actions');commands.append(btn('全用实线','plain mini-btn',()=>{cfg.series.forEach(s=>s.ls='-');renderLab()}),btn('重排线型与标记','plain mini-btn',()=>{cfg.series.forEach((s,j)=>{s.marker=markCodes[j];s.ls=seriesStyle[j]});renderLab()}));
 hd.append(sub,commands);styles.append(hd);
 const scroll=el('div','seriesScroll'),list=el('div','seriesBody');scroll.append(list);styles.append(scroll);
 const headings=el('div','seriesGrid hd');for(const h of ['显示','名称','预览','颜色','线型','标记','实心'])headings.append(el('span',null,h));list.append(headings);
 cfg.series.forEach((st,j)=>{
   const row=el('div','seriesGrid'),label='第 '+(j+1)+' 路 ';
   const show=makeInput('checkbox',st.show,v=>{if(!v&&cfg.series.filter(t=>t.show).length<2){show.checked=true;toast('至少保留一路可见信号。');return}st.show=v;cfg.zones=cfg.zones.filter(z=>rangeUsable(z));refreshNotes();drawLab()},{'aria-label':label+'显示'});
   const name=makeInput('text',st.name,v=>{st.name=v;drawLab()},{maxlength:32,'aria-label':label+'名称'});
   const slot=el('span');slot.dataset.sample=j;
   const color=makeInput('color',st.color,v=>{st.color=v;drawLab();refreshNotes()},{'aria-label':label+'颜色'});
   const style=makeSelect(styleNames,st.ls,v=>{st.ls=v;drawLab()},label+'线型');
   const mk=makeSelect(markNames,st.marker,v=>{st.marker=v;drawLab()},label+'标记');
   const fill=makeInput('checkbox',st.fill,v=>{st.fill=v;drawLab()},{'aria-label':label+'实心'});
   row.append(show,name,slot,color,style,mk,fill);list.append(row)
 });
 function section(text){const root=el('section');root.append(el('h3','',text));right.append(root);return root}
 function control(root,label,node){const r=el('label','control');r.append(el('span',null,label),node);root.append(r);return r}
 const paint=section('配色与线条');
 const palettesEl=paletteSelect(lab.pal,k=>usePalette(k),false);palettesEl.id='labPalette';control(paint,'配色',palettesEl);
 paint.append(swatches(lab.pal,false,cfg.ordered));
 control(paint,'截图原序',makeInput('checkbox',cfg.ordered,v=>usePalette(lab.pal,v),{id:'labOrdered','aria-label':'截图原序'}));
 if(cfg.series.length>palettes[lab.pal].colors.length){
     const warn=el('p','labHint','当前色卡循环取色。');warn.append(btn('改用 12 路组合','textbutton',()=>usePalette('duo')));paint.append(warn)
 }else if(['petal','pastel'].includes(lab.pal))paint.append(el('p','labHint','浅色更适合填充。细线可加粗或改为深色。'));
 for(const [key,title,min,max,step] of [['width','线宽',.7,4,.05],['size','点大小',2.5,12,.5],['marks','每路标记',0,32,1]]){
    const out=el('output',null,cfg[key]);const input=makeInput('range',cfg[key],v=>{cfg[key]=v;out.value=String(v);drawLab()},{min,max,step,'aria-label':title});input.id='lab_'+key;
    control(paint,title,input).append(out)
 }
 control(paint,'辅助网格',makeInput('checkbox',cfg.grid,v=>{cfg.grid=v;drawLab()},{'aria-label':'显示网格'}));
 const zoom=section('局部放大'),zones=el('div');zones.id='zList';zoom.append(zones);
 const zb=el('div','twoSteps');zb.style.marginTop='10px';zb.append(btn('自动双窗','plain mini-btn',()=>{
    const x=lab.data.map(v=>v[0]);const n=x.length;cfg.zones=[[x[Math.floor(n*.2)],x[Math.min(n-1,Math.max(Math.floor(n*.2)+1,Math.floor(n*.36)))]],[x[Math.min(n-2,Math.floor(n*.63))],x[Math.min(n-1,Math.max(Math.floor(n*.63)+1,Math.floor(n*.81)))]]].filter(z=>rangeUsable(z));
    if(n<4)cfg.zones=cfg.zones.slice(0,1);drawLab();refreshNotes()
 }),btn('取消放大','plain mini-btn',()=>{cfg.zones=[];drawLab();refreshNotes()}));zoom.append(zb);
 const note=section('局部标注');const notes=el('div','annotationList');notes.id='noteList';note.append(notes);
 const nb=el('div','twoSteps');nb.style.marginTop='10px';
 const pk=btn('标出每路峰值','plain mini-btn',()=>{peakNotes();drawLab();refreshNotes()});pk.id='autoPeaks';
 nb.append(pk,btn('清除标注','plain mini-btn',()=>{cfg.notes=[];drawLab();refreshNotes()}));note.append(nb);
 const ax=section('标题与坐标轴');
 const font=makeSelect({'Times New Roman':'Times New Roman','Arial':'Arial','Microsoft YaHei':'微软雅黑'},cfg.font,v=>{cfg.font=v;drawLab()},'图表字体');font.id='labFont';control(ax,'字体',font);
 for(const [k,v] of [['title','标题'],['xlabel','横轴'],['ylabel','纵轴']]){
   const i=makeInput('text',cfg[k],val=>{cfg[k]=val;drawLab()},{maxlength:k==='title'?58:42,'aria-label':v});i.id='lab_'+k;control(ax,v,i)
 }
 const tips=section('输入与导出');tips.append(el('p','labHint','导入 UTF-8 CSV，首列为递增横坐标，后面为 1–12 路信号。可选列名，空值或 NaN 表示缺测。可导出原始数值与当前样式，脚本内含数据。'));
 tips.append(el('p','labHint','工作台展示原始折线，独立于图形库的分析步骤。SVG、PNG 保留当前版面，双语脚本重绘时字体、标记和留白可能略有差异。切换示例前可先保存工程。JSON 含原始数据、样式、放大窗和标注，可在本机重新打开。'));
 const foot=el('div','actions');foot.style.marginTop='12px';
 foot.append(btn('查看 MATLAB 代码','textbutton',()=>showSource(...labExport('matlab')),'code'),btn('返回图形库','textbutton',()=>{navGallery();render();window.scrollTo(0,0)}));tips.append(foot);
 refreshNotes();switchMode(lmode);
}
