const $=id=>document.getElementById(id),$$=(s,el=document)=>Array.from(el.querySelectorAll(s));
const index=JSON.parse($('indexData').textContent),charts=index.charts,byKey=new Map(charts.map(x=>[x.key,x])),palettes=index.palettes;
const featureKeys=['dumbbell','radar','rank_bump','zoom_dual','group_interval','paired_forest','radar_facets','diverging_bar','triangular_heatmap','slope','dot_interval','radar_band','win_matrix','lollipop','radar_delta','confusion','fft','task_delta','likert_share','gradient_boxes','calibration_grid','multi_style','raincloud','tracking_board','gradient_profiles','profile_events','paired_change','spectral_board','zoom_stack','bubble_pairs','event_cycle','dose_response','scatter_ellipse','field_comparison','paired_boot','multipeak','frequency_fan','map_slices','end_label','split_cloud','trend_boxes','profile_ribbons','density_fit','anomaly_band','interval_compare','class_bubble','model_board','interval_lines','pi_ci','residual_map','roc_zoom','joint_cloud','log_tail','km_censored','bode_multi','confusion_pair','scatter_zoom','surface','cascade_lines','shift_function','alluvial','spectrogram_ridge','threshold_window','meta_forest','clustermap','impact_board','umap','stacked_bar','cwt','rank_trace','line_gaps','box_jitter','pr_iso','time_dist','event_board','shap','order_map','campbell','phase_lines','density_contour','paired_sources','motion_board','contour_surface'];
let colorMode='raw',detailOrdered=false,detailFont='';
const allTags=['类别对比','雷达对比','排名','原始点','置信区间','多源折线','局部放大','局部标注','统计图','区间估计','多面板','三维','带色条'];
const recOrder=['A','D','I','J','K','B','C','E','F','G','H'];
const themeTags={I:'多源折线 多曲线 仿真 传感器 多线 line',J:'统计 分布 statistics',K:'复合 组合 综合 复杂 多面板',A:'对比 类别 排序',B:'时间 折线',C:'统计 分布 密度',D:'关系 多维',E:'机器学习 AI 模型',F:'机械 控制 信号',G:'构成 关系图',H:'高级 复合'};
const ready=()=>document.readyState==='loading'?new Promise(resolve=>document.addEventListener('DOMContentLoaded',resolve,{once:true})):Promise.resolve();
function el(tag,cls,txt){const v=document.createElement(tag);if(cls)v.className=cls;if(txt!==undefined)v.textContent=String(txt);return v}
function ico(name){const i=document.createElementNS('http://www.w3.org/2000/svg','svg'),u=document.createElementNS(i.namespaceURI,'use');i.setAttribute('class','ico');i.setAttribute('aria-hidden','true');u.setAttribute('href','#i-'+name);i.append(u);return i}
function btn(txt,cls,fn,sym,title){const b=el('button',cls,txt);if(sym)b.prepend(ico(sym));if(title){b.title=title;b.setAttribute('aria-label',title)}b.onclick=fn;return b}
function decorate(parent=document){$$('[data-i]',parent).forEach(b=>{if(!b.querySelector('svg'))b.prepend(ico(b.dataset.i))})}
function option(k,v){const op=el('option',null,v);op.value=k;return op}
function readStore(k,def){try{const raw=localStorage.getItem('plot-atlas-v4:'+k)??localStorage.getItem('plot-atlas-v3:'+k);return raw?JSON.parse(raw):def}catch(e){return def}}
function writeStore(k,v){try{localStorage.setItem('plot-atlas-v4:'+k,JSON.stringify(v));return true}catch(e){return false}}
const state={cat:'all',tag:'',q:'',sort:'best',page:1,view:'type',lang:'matlab',palette:'',fav:false,pane:'gallery'};
const stars=new Set(readStore('favourites',[]).filter(k=>byKey.has(k)));
let results=[],selected=null,modalTab='use',detailPalette='auto',timer=null,lastPayload='',lastName='',renderSerial=0;
const per=18,filesCache=new Map();
function toast(msg){clearTimeout(timer);const t=$('toast');const d=$$('dialog[open]').at(-1)||document.body;d.append(t);t.textContent=msg;t.classList.add('show');timer=setTimeout(()=>t.classList.remove('show'),2450)}
function saveBlob(file,content,type='text/plain;charset=utf-8'){const url=URL.createObjectURL(new Blob([content],{type}));const a=el('a');a.href=url;a.download=file;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),18000)}
function b64bin(data){const raw=atob(data);return Uint8Array.from(raw,ch=>ch.charCodeAt(0))}
function assetPath(id){
 const parts=id.match(/^im_(matlab|python)_([a-z][a-z0-9_]*)_(\d+)$/);
 if(!parts)throw Error('未知预览');
 return 'previews/'+parts[1]+'/'+parts[2]+'_'+parts[3].padStart(2,'0')+'.png'
}
async function bundleFor(c){
 if(filesCache.has(c.key))return filesCache.get(c.key);
 if(!window.DecompressionStream)throw Error('请使用新版 Edge、Chrome、Firefox 或 Safari 解压离线代码。');
 if(!$('file_'+c.key))await ready();
 const node=$('file_'+c.key);if(!node)throw Error('此图的离线数据不完整，请使用完整包。');
 const stream=new Blob([b64bin(node.textContent)]).stream().pipeThrough(new DecompressionStream('gzip'));
 const data=await new Response(stream).json();if(filesCache.size>7)filesCache.delete(filesCache.keys().next().value);filesCache.set(c.key,data);return data;
}
function showSource(name,code){lastName=name;lastPayload=code;$('codeTitle').textContent=name;$('sourceBox').textContent=code;$('codeDialog').showModal();$('sourceBox').scrollTop=0;$('sourceBox').scrollLeft=0}
async function copyText(v){try{await navigator.clipboard.writeText(v)}catch(e){let t=el('textarea');t.value=v;t.style.position='fixed';t.style.left='-10000px';($$('dialog[open]').at(-1)||document.body).append(t);t.select();const ok=document.execCommand('copy');t.remove();if(!ok){toast('浏览器限制复制，请选中文字手动复制');return}}toast('已复制')}
function rawImage(id){return assetPath(id)}
function imgID(c,n,lang=state.lang){return 'im_'+lang+'_'+c.key+'_'+n}
function previewImg(c,n,lang,lazy=false){
 const img=el('img'),id=imgID(c,n,lang);
 img.alt=c.cn+' · '+c.cases[n-1].name+' · '+lang;img.decoding='async';if(lazy)img.loading='lazy';
 const url=rawImage(id);if(url)img.src=url;else ready().then(()=>{if(img.isConnected&&$(id))img.src=rawImage(id)});
 return img
}
function swatches(name,mini=false,ordered=false){
 const c=el('span',mini?'miniSwatches':'paletteLine'),p=palettes[name];
 (ordered?p.raw:p.colors).slice(0,mini?6:12).forEach(x=>{
   const cell=mini?el('i'):btn('','',()=>copyText(x),null,x+' · 点击复制');
   cell.style.backgroundColor=x;c.append(cell)
 });c.title=p.cn;return c
}
function paletteCode(key,lang,order=colorMode){
 const a=palettes[key][order];
 if(lang==='python')return 'colors = '+JSON.stringify(a).replaceAll('","','", "');
 const rgb=a.map(x=>[1,3,5].map(z=>parseInt(x.slice(z,z+2),16)).join(' ')).join('; ');
 return 'C = ['+rgb+']/255;'
}
function paletteGrid(){
 for(const b of $$('[data-order]'))setOn(b,b.dataset.order===colorMode);
 const grid=$('colorCards');grid.replaceChildren();
 for(const [key,p] of Object.entries(palettes)){
   const entry=el('article','colorEntry');entry.dataset.palette=key;
   const row=el('div','colorHeading'),heading=el('h3',null,p.cn);
   row.append(el('span','refIndex',p.ref),heading,el('span','colorKey',key),el('span','badge',p.kind));
   const bar=el('div','colorStripe');
   for(const hex of p[colorMode]){
     const b=btn('','',()=>copyText(hex),null,'复制 '+hex);b.dataset.hex=hex;
     const ink=el('span');ink.style.backgroundColor=hex;b.append(ink,el('small','',hex));bar.append(b)
   }
   const count=charts.reduce((v,c)=>v+c.cases.filter(m=>m.palette===key).length,0);
   const actions=el('div','actions');
   for(const [lang,title] of [['matlab','MATLAB'],['python','Python']]){
     const copy=btn(title,'textbutton',()=>copyText(paletteCode(key,lang)),'copy','复制 '+title+' 配色');copy.dataset.copy=lang;actions.append(copy)
   }
   const pick=btn('查看 '+count+' 例','plain mini-btn',()=>{$('paletteDialog').close();reset({palette:key,view:'case'})});pick.dataset.pick=key;pick.disabled=!count;
   const apply=btn('套用到折线','primary mini-btn',async()=>{
       $('paletteDialog').close();await openStudio();if(lab)usePalette(key,colorMode==='raw')
   });apply.dataset.apply=key;
   actions.append(el('span','flex'),pick,apply);entry.append(row,bar,actions);grid.append(entry)
 }
}
function showPalettes(){paletteGrid();$('paletteDialog').showModal();$('paletteDialog').scrollTop=0}
function paletteSelect(sel,fn,auto=true){const p=el('select');p.setAttribute('aria-label','配色方案');if(auto)p.append(option('auto','随实例'));for(const [k,v] of Object.entries(palettes))p.append(option(k,v.cn+' · '+k));p.value=sel;p.onchange=()=>fn(p.value);return p}
function setOn(b,yes){b.classList.toggle('on',!!yes);b.setAttribute('aria-pressed',String(!!yes))}
function setFav(c){if(stars.has(c.key))stars.delete(c.key);else stars.add(c.key);const saved=writeStore('favourites',[...stars]);if(!saved)toast('浏览器未开放存储，本次收藏仅在当前页面有效');$('favN').textContent=stars.size;$$('[data-star="'+c.key+'"]').forEach(b=>{setOn(b,stars.has(c.key));b.title=stars.has(c.key)?'取消收藏':'收藏'});if(selected)setOn($('detailStar'),stars.has(c.key));if(state.fav)render()}
function navGallery(){state.pane='gallery';$('lab').hidden=true;$('gallery').hidden=false;setOn($('home'),!state.fav);setOn($('starred'),state.fav);setOn($('studioBtn'),false)}
function reset(overrides={}){Object.assign(state,{cat:'all',tag:'',q:'',page:1,view:'type',sort:'best',palette:'',fav:false},overrides);navGallery();$('search').value=state.q;$('sorting').value=state.sort;render();window.scrollTo(0,0)}
function ranks(c){return featureKeys.includes(c.key)?featureKeys.indexOf(c.key):1000+c.index}
function defaultCase(c){return c.pick||({multi_style:4,calibration_grid:4,density_fit:4,trend_boxes:4,gradient_profiles:5,field_comparison:3,profile_events:3})[c.key]||1}
function match(c,words,sc){
 if(state.palette&&sc.palette!==state.palette)return false;
 const p=palettes[sc.palette];
 const joined=[c.cn,c.en,c.alias||'',c.key,c.id,c.use,c.tags.join(' '),index.cats[c.cat],themeTags[c.cat],sc.name,sc.palette,p.cn,p.raw.join(' '),p.kind,sc.note].join(' ').toLowerCase();
 return words.every(w=>joined.includes(w))
}
function buildResults(){
 const words=state.q.trim().toLowerCase().split(/[\s,，]+/).filter(Boolean);
 const subset=charts.filter(c=>(state.cat==='all'||c.cat===state.cat)&&(!state.tag||c.tags.includes(state.tag))&&(!state.fav||stars.has(c.key)));
 subset.sort((a,b)=>state.sort==='abc'?a.en.localeCompare(b.en):state.sort==='id'?a.id.localeCompare(b.id):ranks(a)-ranks(b));
 results=[];let hits=0;
 for(const c of subset){
   const ns=c.cases.map((m,i)=>match(c,words,m)?i+1:0).filter(Boolean);
   if(!ns.length)continue;hits++;
   if(state.view==='case'){for(const n of ns)results.push({c,n})}
   else{const n=ns.includes(defaultCase(c))?defaultCase(c):ns[0];results.push({c,n})}
 }
 return hits
}
function card(row,idx){
 const {c,n}=row,scenario=c.cases[n-1],name=scenario.name;
 const article=el('article','card'),start=()=>openDetail(idx);article.dataset.key=c.key;article.dataset.case=String(n);
 const op=btn('','cardImg',start);op.setAttribute('aria-label',c.cn+' · '+name);op.append(previewImg(c,n,state.lang,true));article.append(op);
 article.append(el('span','seq',c.id+'   /   '+c.key));
 const fav=btn('','favorite',()=>setFav(c),'star',stars.has(c.key)?'取消收藏':'收藏 '+c.cn);fav.dataset.star=c.key;setOn(fav,stars.has(c.key));article.append(fav);
 const cap=btn('','cardText',start),head=el('div','cardName');
 head.append(el('span','',c.cn));
 cap.append(head,el('small',null,state.view==='case'?name+'  ·  '+palettes[scenario.palette].cn:c.use));article.append(cap);
 const foot=el('div','cardFoot');
 foot.append(swatches(scenario.palette,true));
 const count=state.view==='case'?String(n).padStart(2,'0')+' / '+String(c.count).padStart(2,'0'):c.count+' 个实例';
 foot.append(el('span','count',count),btn('代码与数据','textbutton',()=>openDetail(idx,'code'),'code'));
 article.append(foot);return article
}
function changePage(delta,absolute=false){const max=Math.max(1,Math.ceil(results.length/per));state.page=Math.max(1,Math.min(max,absolute?delta:state.page+delta));render();window.scrollTo({top:0,behavior:'auto'})}
function pageBar(id,max,mini){
 const box=$(id);box.replaceChildren();box.hidden=max<2;
 const prev=btn('','',()=>changePage(-1),'back','上一页'),next=btn('','',()=>changePage(1),'next','下一页');
 prev.disabled=state.page===1;next.disabled=state.page===max;box.append(prev);
 if(mini)box.append(el('span','',state.page+' / '+max));
 else{
  let before=0;
  for(const p of Array.from({length:max},(_,i)=>i+1).filter(p=>p===1||p===max||Math.abs(p-state.page)<=1||state.page<=2&&p<=4||state.page>=max-1&&p>=max-3)){
   if(p-before>1)box.append(el('span',null,'…'));const b=btn(p,'',()=>changePage(p,true));setOn(b,p===state.page);box.append(b);before=p;
  }
 }
 box.append(next)
}
function render(){
 const total=buildResults(),max=Math.max(1,Math.ceil(results.length/per));
 state.page=Math.min(state.page,max);const start=(state.page-1)*per;
 const subset=state.cat==='all'?charts:charts.filter(c=>c.cat===state.cat);
 $('favN').textContent=stars.size;$('headline').textContent=state.fav?'我的收藏':state.cat!=='all'?index.cats[state.cat]:'全部图形';
 $('totals').textContent=state.fav?'已收藏 '+stars.size+' 种图形  ·  保存在本机':(state.cat==='all'?recOrder.length+' 类  ·  ':'')+subset.length+' 种图形  ·  '+subset.reduce((a,b)=>a+b.count,0)+' 个数据实例';
 $('summary').replaceChildren(el('strong',null,results.length),document.createTextNode(state.view==='type'?' 种图形':' 个实例  ·  '+total+' 种图形'));
 $('reset').hidden=!state.q&&!state.palette&&!state.fav&&!state.tag&&state.cat==='all'&&state.view==='type'&&state.sort==='best';
 $('categories').value=state.cat;$('byPalette').value=state.palette;
 $$('[data-cat]').forEach(b=>setOn(b,b.dataset.cat===state.cat));
 $$('[data-tag]').forEach(b=>setOn(b,b.dataset.tag===state.tag));
 $$('[data-lang]',$('lang')).forEach(b=>setOn(b,b.dataset.lang===state.lang));
 $$('[data-view]').forEach(b=>setOn(b,b.dataset.view===state.view));
 const board=$('cards');board.replaceChildren();
 if(results.length===0){const box=el('section','empty');box.append(el('h2',null,state.fav&&!stars.size?'还没有收藏的图形':'没有找到相符的图形'),el('p',null,state.fav&&!stars.size?'点击图卡右上角的星标，即可在这里集中查看。':'可以调整关键词或清除当前筛选。'),btn('查看全部图形','primary',()=>reset()));board.append(box)}
 results.slice(start,start+per).forEach((r,i)=>board.append(card(r,start+i)));pageBar('topPager',max,true);pageBar('pager',max,false);
}
function choose(cat){state.cat=cat;state.page=1;state.tag='';render();window.scrollTo(0,0)}
function openDetail(idx,tab='use'){
 if(!results[idx])return;
 selected={...results[idx],idx};detailPalette='auto';detailOrdered=false;detailFont='';modalTab=tab;drawDetail();
 if(!$('detail').open)$('detail').showModal();
 $('detail').scrollTop=0;
}
function stepDetail(d){if(!selected||!results.length)return;const idx=(selected.idx+d+results.length)%results.length;openDetail(idx,modalTab)}
function closeDetail(){$('detail').close()}
function drawDetail(){
 const {c,n}=selected;const lang=state.lang;const scenario=c.cases[n-1];
 $('detailTitle').textContent=c.cn;$('crumb').textContent=[c.id,index.cats[c.cat],c.key].join('  /  ');
 setOn($('detailStar'),stars.has(c.key));$('prevChart').disabled=$('nextChart').disabled=results.length<=1;
 const v=$('preview');v.replaceChildren();
 const line=el('div','plotMeta'),tg=el('div','tagbar');
 for(const tag of c.tags.slice(0,3))tg.append(el('span','badge',tag));
 if(!tg.children.length)tg.append(el('span','caption',c.en));
 const seg=el('div','seg solid');
 for(const [k,name] of [['matlab','MATLAB'],['python','Python']]){
    const b=btn(name,'',()=>{state.lang=k;drawDetail();render()});b.dataset.language=k;setOn(b,k===lang);seg.append(b)
 }
 const image=previewImg(c,n,lang);const big=btn('','plotLarge',()=>{$('large').querySelector('img').src=image.src;$('large').showModal()},null,'查看大图');big.append(image,ico('full'));line.append(tg,seg);
 v.append(line,big);const desc=el('div','thumbText');desc.append(el('strong',null,String(n).padStart(2,'0')+'   '+scenario.name),el('span','',palettes[scenario.palette].cn+'  ·  实际渲染'));v.append(desc);
 const thumb=el('div','thumbs');
 c.cases.forEach((m,j)=>{
   const id=j+1,b=btn('','caseThumb',()=>{selected.n=id;drawDetail()},null,m.name);
   const im=previewImg(c,id,lang);b.append(im,el('span',null,m.name));setOn(b,id===n);thumb.append(b);
 });v.append(thumb);
 requestAnimationFrame(()=>{const b=thumb.querySelector('.on');if(b)thumb.scrollLeft=thumb.scrollLeft+b.getBoundingClientRect().left-thumb.getBoundingClientRect().left-thumb.clientWidth/2+b.clientWidth/2});
 drawSettings()
}
function formatSource(src,lang,k,n,pal,ordered=false,font=''){
 if(lang==='matlab'){
    let code=src.replace('scenario=1; end','scenario='+n+'; end').replace("palette='auto'; end","palette='"+pal+"'; end");
    if(ordered)code=code.replace('o.ordered=false;', 'o.ordered=true;');
    if(font)code=code.replace(/o\.font='[^']+';/,"o.font='"+font+"';");return code
 }
 let code=src.replace('DEFAULT_CASE = 1','DEFAULT_CASE = '+n).replace('DEFAULT_PALETTE = "auto"','DEFAULT_PALETTE = "'+pal+'"');
 if(ordered)code=code.replace('ordered=False,','ordered=True,').replace('"--ordered",','"--ordered", default=True,');
 if(font)code=code.replace(/\n    font="[^"]+",/,'\n    font="'+font+'",');
 return code
}
function drawSettings(){
 const {c,n}=selected;const m=c.cases[n-1],lang=state.lang;
 const side=$('settings');side.replaceChildren();const tabs=el('div','tabbar');
 const serial=++renderSerial;
 for(const [id,name] of [['use','用法'],['code','代码与下载'],['data','数据'],['refs','参考']]){
   const b=btn(name,'',()=>{modalTab=id;drawSettings()});b.dataset.tab=id;setOn(b,id===modalTab);tabs.append(b)
 }
 const box=el('section','detailArticle');side.append(tabs,box);
 const fmt=String(n).padStart(2,'0'),base=c.key+'_'+fmt,fn='atlas_'+c.key;
 const ext=lang==='matlab'?'.m':'.py',fname=fn+ext;
 async function getCode(show){
   try{
    const files=await bundleFor(c);const code=formatSource(files[lang],lang,c.key,n,detailPalette,detailOrdered,detailFont);
    if(show)showSource(fname,code);else saveBlob(fname,code)
   }catch(e){toast(e.message)}
 }
 async function csvSave(){try{const x=await bundleFor(c);saveBlob(base+'.csv',x.csv[n-1],'text/csv;charset=utf-8')}catch(e){toast(e.message)}}
 const script=btn('下载 '+(lang==='matlab'?'MATLAB':'Python')+' 代码','primary',()=>getCode(false),'download');script.id='scriptSave';
 const show=btn('查看源码','plain',()=>getCode(true),'code');show.id='sourceOpen';
 const saveCSV=btn('下载 CSV','plain',csvSave,'download');saveCSV.id='csvSave';
 const buttons=el('div','actions');buttons.append(script,show);
 const assets=el('div','actions assetFiles');
 const imageLink=el('a','plain','打开 PNG');imageLink.id='imgSave';
 imageLink.href=assetPath(imgID(c,n,lang));imageLink.target='_blank';imageLink.rel='noopener';
 imageLink.prepend(ico('link'));assets.append(saveCSV,imageLink);
 const route=el('p','smallNote');route.style.gridColumn='1 / -1';
 const figCommand="plot_atlas('fig','"+c.key+"',"+n+")";
 const copy=btn('复制 MATLAB 图窗命令','textbutton',()=>copyText(figCommand),'copy',figCommand);
 copy.id='figCommand';
 const full=el('a','textbutton','完整包 · FIG 和 PDF ↗');
 full.href='https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0';full.target='_blank';full.rel='noopener noreferrer';full.id='releaseDownload';
 route.append(copy,el('br'),full);assets.append(route);
 const intro=el('div');intro.append(el('h3',null,m.name),el('p',null,c.use));
 const opts=[];if(detailOrdered)opts.push("'ordered',true");if(detailFont)opts.push("'font','"+detailFont+"'");
 const run=lang==='matlab'?"f = "+fn+"("+n+",'"+detailPalette+"',[],'result.fig'"+(opts.length?",struct("+opts.join(',')+")":"")+");":
 "python "+fname+" --case "+n+" --palette "+detailPalette+(detailOrdered?" --ordered":"")+(detailFont?' --font "'+detailFont+'"':'')+" -o result.pdf";
 const command=el('pre',null,run);
 const files=el('div');files.append(el('h4',null,'独立运行'),command);
 const quick=el('div','actions');quick.append(btn('复制命令','textbutton',()=>copyText(run),'copy'));files.append(quick);
 if(modalTab==='use'){
   box.append(intro,el('p',null,m.note),buttons,assets);
   if(isLabReady(c)){
    const labBtn=btn('在折线工作台中调整','plain wide',async()=>{const pal=detailPalette==='auto'?m.palette:detailPalette,ord=detailOrdered;await openStudio(c.key,n);if(lab)usePalette(pal,ord)},'style');labBtn.id='useLab';box.append(labBtn)
   }
   box.append(el('p','smallNote',lang==='matlab'?'保留 .m 函数名，打开后直接运行。可在「代码与下载」更改配色、顺序和字体。':'脚本自带示例数据，需要 NumPy、SciPy 和 Matplotlib。可在「代码与下载」更改配色、顺序和字体。'))
 }else if(modalTab==='code'){
   const row=el('div'),line=el('div','control'),p=paletteSelect(detailPalette,k=>{detailPalette=k;drawSettings()});
   p.id='detailPalette';line.append(el('h4',null,'代码配色'),p);row.append(line,swatches(detailPalette==='auto'?m.palette:detailPalette,false,detailOrdered));
   const opt=el('div','control'),ordering=el('label','orderToggle');
   const chk=makeInput('checkbox',detailOrdered,b=>{detailOrdered=b;drawSettings()},{id:'detailOrdered'});
   ordering.append(chk,document.createTextNode('截图原序'));
   const font=makeSelect({'':'默认字体','Times New Roman':'Times New Roman','Arial':'Arial','Microsoft YaHei':'微软雅黑'},detailFont,t=>{detailFont=t;drawSettings()},'代码字体');font.id='detailFont';opt.append(ordering,font);
   box.append(row,opt,el('p','smallNote','设置写入下载的代码，预览保留实例原色。原序适用于离散系列，连续色带按数据取值插值。'),buttons,files,assets,el('p','smallNote','默认实例 '+fmt+'。可导出 PDF、SVG 或 PNG，MATLAB 另支持 FIG。'))
 }else if(modalTab==='data'){
   const tableDiv=el('div','tableWrap');box.append(el('h3',null,m.rows+' 行 × '+m.cols+' 列'),el('p',null,m.note),tableDiv,el('p','smallNote','预览首 8 行。数据为合成示例，用于展示图形与输入格式。'),saveCSV);
   bundleFor(c).then(files=>{if(renderSerial!==serial)return;const t=el('table');let rows=files.csv[n-1].trim().split(/\r?\n/).slice(0,9);rows.forEach((line,i)=>{const tr=el('tr');line.split(',').forEach(v=>tr.append(el(i?'td':'th',null,v)));t.append(tr)});tableDiv.append(t)}).catch(e=>toast(e.message))
 }else{
   box.append(el('h3',null,c.en),el('p',null,'可查阅下列绘图文档与公开项目。链接需联网，图册与代码下载可离线使用。'));
   c.urls.forEach(url=>{if(!url.startsWith('https://'))return;const a=el('a',null,index.sources[url]||new URL(url).hostname);a.href=url;a.target='_blank';a.rel='noreferrer noopener';a.append(ico('link'));box.append(a)});
   box.append(el('p','smallNote','绘图代码采用公开接口自行实现，示例数据为合成数据。请根据具体的实验设计确认统计假设、单位与专业含义。'))
 }
}
function init(){
 decorate();const cats=[['all','全部图形'],...recOrder.map(k=>[k,index.cats[k]])];
 for(const [key,name] of cats){
   const count=key==='all'?charts.length:charts.filter(c=>c.cat===key).length;
   const b=btn('','rowBtn',()=>choose(key));b.dataset.cat=key;b.append(key==='all'?ico('grid'):el('span','cat',key),el('span',null,name),el('span','n',count));
   $('sidenav').append(b);$('categories').append(option(key,name+'  '+count))
 }
 for(const tag of ['',...allTags]){const b=btn(tag||'不限标签','chip',()=>{state.tag=state.tag===tag?'':tag;state.page=1;render()});b.dataset.tag=tag;$('tags').append(b)}
 $('brand').onclick=$('home').onclick=$('reset').onclick=()=>reset();
 $('starred').onclick=()=>reset({fav:true});
 for(const [k,p] of Object.entries(palettes))$('byPalette').append(option(k,p.cn));
 $('byPalette').onchange=e=>{state.page=1;state.palette=e.target.value;render()};
 $('colorsBtn').onclick=$('paletteEntry').onclick=showPalettes;
 $('colorsClose').onclick=()=>$('paletteDialog').close();
 $('sideColors').append(swatches('balance',true,true),swatches('fusion',true,true));
 for(const b of $$('[data-order]'))b.onclick=()=>{colorMode=b.dataset.order;paletteGrid()};
 $('categories').onchange=e=>choose(e.target.value);
 $('guide').onclick=()=>$('guideDialog').showModal();
 $('guideDialog').querySelector('button').onclick=()=>$('guideDialog').close();
 $('search').oninput=e=>{state.page=1;state.q=e.target.value;render()};
 $('sorting').onchange=e=>{state.page=1;state.sort=e.target.value;render()};
 $$('[data-lang]').forEach(b=>b.onclick=()=>{state.lang=b.dataset.lang;render()});
 $$('[data-view]').forEach(b=>b.onclick=()=>{state.view=b.dataset.view;state.page=1;render()});
 $('detailClose').onclick=closeDetail;
 $('detail').addEventListener('close',()=>{selected=null;detailPalette='auto'});
 $('detailStar').onclick=()=>setFav(selected.c);
 $('prevChart').onclick=()=>stepDetail(-1);$('nextChart').onclick=()=>stepDetail(1);
 $('large').querySelector('button').onclick=()=>$('large').close();$('large').querySelector('img').onclick=()=>$('large').close();
 $('copyAll').onclick=()=>copyText(lastPayload);$('codeSave').onclick=()=>saveBlob(lastName,lastPayload);$('codeClose').onclick=()=>$('codeDialog').close();
 for(const d of $$('dialog'))d.addEventListener('click',e=>{const b=d.getBoundingClientRect();if(e.target===d&&(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom))d.close()});
 document.addEventListener('keydown',e=>{
  if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;
  if($('detail').open&&!$('large').open&&!$('codeDialog').open&&['ArrowLeft','ArrowRight'].includes(e.key)){
   e.preventDefault();stepDetail(e.key==='ArrowLeft'?-1:1)
  }else if(e.key==='/'&&!document.querySelector('dialog[open]')&&state.pane==='gallery'){e.preventDefault();$('search').focus()}
 });
 $('studioBtn').onclick=()=>openStudio();
 render();
 const hash=location.hash.slice(1).split('/');
 const startId=charts.find(c=>c.id===hash[0].toUpperCase());
 if(startId)hash[0]=startId.key;
 if(recOrder.includes(hash[0].toUpperCase()))choose(hash[0].toUpperCase());
 if(hash[0]==='radars')reset({tag:'雷达对比'});
 if(byKey.has(hash[0])){
    const idx=results.findIndex(v=>v.c.key===hash[0]);
    if(idx!==-1){openDetail(idx);if(Number.isInteger(+hash[1])&&+hash[1]>=1&&+hash[1]<=selected.c.count){selected.n=Number(hash[1]);drawDetail()}}
 }
}
