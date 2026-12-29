@@ polar polar_hist
hist=KEY=='polar_hist'
a.set_position([.026,.159,.427,.721]);b=f.add_axes([.564,.159,.398,.721])
a.set_aspect('equal',adjustable='box')
a.set(xticks=[],yticks=[],xlim=(-1.28,1.28),ylim=(-1.28,1.28));a.grid(False)
t=np.linspace(0,2*np.pi,240)
for k in range(1,5):
    a.plot(.25*k*np.cos(t),.25*k*np.sin(t),c='#a0aebe',lw=.63,zorder=0)
for k in range(8):
    theta=k*np.pi/4;x=np.cos(theta);y=np.sin(theta)
    a.plot([0,x],[0,y],color='#b9c5d2',lw=.63,zorder=0)
    centerLabel(a,x*1.136,y*1.136,f'{45*k}°',9.1)
if hist:
    cnt,edges=np.histogram(np.mod(D[:,0],2*np.pi),bins=np.linspace(0,2*np.pi,19))
    mx=cnt.max();angles=np.rad2deg(edges[:-1]);c=tint(P[0],.22)
    for v,ang in zip(cnt,angles):
        a.add_patch(Wedge((0,0),v/mx,ang,ang+20,fc=c,ec='white',lw=.85))
    b.bar(angles,cnt,width=20,align='edge',fc=c,ec='white',lw=1.1)
    b.set_ylabel('Count');panelName(a,'Angular distribution')
    panelName(b,f'Counts per 20° bin   /   n = {len(D)}')
    a.set_xlabel(f'Outer ring = {mx} events',fontsize=10)
else:
    if D[:,1:].min()<0 or D[:,1:].max()<=0:raise ValueError('Use nonnegative response')
    mx=D[:,1:].max();angle=D[:,0]
    handles=[]
    for i,v in enumerate(D[:,1:].T):
        trace(a,v*np.cos(angle)/mx,v*np.sin(angle)/mx,i,None,False,lw=1.87)
        handles.append(trace(b,np.rad2deg(angle),v,i,h[i+1],True,lw=1.75,ms=4.4))
    panelName(a,'Angular response')
    a.set_xlabel(f'Outer ring = {mx:.3g}',fontsize=10)
    b.set_ylabel(yl);doubleLegend(b,handles,h[1:])
b.set_xlim(0,360);b.set_xticks(np.arange(0,361,60));b.set_xlabel('Direction (degrees)');b.grid(axis='y',lw=.52)
%%
hist0=strcmp(key,'polar_hist');
a.Position=[.026 .159 .427 .721];b=axes('Parent',f,'Position',[.564 .159 .398 .721]);hold(b,'on');
set(a,'XTick',[],'YTick',[],'XLim',[-1.28 1.28],'YLim',[-1.28 1.28],'DataAspectRatio',[1 1 1]);grid(a,'off');
t=linspace(0,2*pi,240);
for k=1:4,plot(a,.25*k*cos(t),.25*k*sin(t),'Color',[160 174 190]/255,'LineWidth',.63);end
for k=0:7
    theta=k*pi/4;x=cos(theta);y=sin(theta);
    plot(a,[0 x],[0 y],'Color',[185 197 210]/255,'LineWidth',.63);
    centerLabel(a,x*1.136,y*1.136,sprintf('%d°',45*k),9.1);
end
if hist0
    [cnt,edges]=histcounts(mod(D(:,1),2*pi),linspace(0,2*pi,19));
    mx=max(cnt);angles=rad2deg(edges(1:end-1));c=tint(P(1,:),.22);
    for k=1:numel(cnt)
        phi=linspace(angles(k),angles(k)+20,27);
        patch(a,[0 cosd(phi)*cnt(k)/mx],[0 sind(phi)*cnt(k)/mx],c,'EdgeColor','w','LineWidth',.85);
    end
    bar(b,angles+10,cnt,1,'FaceColor',c,'EdgeColor','w','LineWidth',1.1);
    ylabel(b,'Count');panelName(a,'Angular distribution');panelName(b,sprintf('Counts per 20° bin   /   n = %d',size(D,1)));xlabel(a,sprintf('Outer ring = %d events',mx),'FontSize',10);
else
    mx=max(D(:,2:end),[],'all');assert(min(D(:,2:end),[],'all')>=0 && mx>0,'Use nonnegative response.');
    angle=D(:,1);handles=gobjects(1,numel(h)-1);
    for i=1:numel(h)-1
        v=D(:,i+1);drawLine(a,v.*cos(angle)/mx,v.*sin(angle)/mx,i,'',false,'LineWidth',1.87);
        handles(i)=drawLine(b,rad2deg(angle),v,i,h{i+1},true,'LineWidth',1.75,'MarkerSize',4.4);
    end
    panelName(a,'Angular response');xlabel(a,sprintf('Outer ring = %.3g',mx),'FontSize',10);ylabel(b,yl);doubleLegend(b,handles,h(2:end));
end
xlim(b,[0 360]);xticks(b,0:60:360);xlabel(b,'Direction (degrees)');set(b,'YGrid','on','GridColor',[.85 .88 .92]);
@@ pie donut
V=D[0];n=len(h);donut=KEY=='donut'
if len(D)!=1 or np.any(V<0) or not V.sum()>0:raise ValueError('Use a row of nonnegative values')
idx=np.argsort(-V,kind='stable');share=V/V.sum()
a.set_position([.035,.15,.409,.747]);a.set_aspect('equal',adjustable='box')
a.set(xticks=[],yticks=[],xlim=(-1.127,1.127),ylim=(-1.127,1.127));a.grid(False)
b=f.add_axes([.562,.15,.398,.747]);b.set_xlim(0,max(V)*1.56);rowFrame(b,[h[i] for i in idx],n)
b.set_xticks(np.linspace(0,max(V),3));b.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.3g}'))
start=90.
for j,i in enumerate(idx,1):
    end=start-360*share[i];c=P[i]
    a.add_patch(Wedge((0,0),1,end,start,width=.49 if donut else 1,fc=tint(c,.165),ec='white',lw=1.72))
    phi=np.deg2rad((start+end)/2);radius=.752 if donut else .657
    if share[i]>.066:centerLabel(a,radius*np.cos(phi),radius*np.sin(phi),h[i],9.7,'center',True).set_bbox(dict(boxstyle='round,pad=.201',fc='white',ec='none',alpha=.87))
    start=end
    b.barh(j,V[i],height=.53,color=tint(c,.22),ec=tint(c,-.11),lw=.76)
    centerLabel(b,max(V)*1.095,j,f'{V[i]:g}',9.5)
    centerLabel(b,max(V)*1.39,j,f'{share[i]:.1%}',9.45,'center',True)
if donut:
    centerLabel(a,0,.066,f'{V.sum():g}',16,'center',True);centerLabel(a,0,-.148,'Total',10)
panelName(a,'Composition');panelName(b,'Absolute values and shares')
b.set_xlabel('Value');a.set_xlabel(f'{n} categories   /   total {V.sum():g}',fontsize=10)
%%
V=D(1,:);n=numel(h);donut=strcmp(key,'donut');
assert(size(D,1)==1 && min(V)>=0 && sum(V)>0,'Use a row of nonnegative values.');
[~,idx]=sort(V,'descend');share=V/sum(V);
a.Position=[.035 .15 .409 .747];set(a,'XLim',[-1.127 1.127],'YLim',[-1.127 1.127],'DataAspectRatio',[1 1 1],'XTick',[],'YTick',[]);grid(a,'off');
b=axes('Parent',f,'Position',[.562 .15 .398 .747]);hold(b,'on');
xlim(b,[0 max(V)*1.56]);rowFrame(b,h(idx),n);xticks(b,linspace(0,max(V),3));xticklabels(b,compose('%.3g',xticks(b)));start=90;
for j=1:n
    i=idx(j);stop=start-360*share(i);c=P(i,:);t=linspace(start,stop,130);inner=.51*donut;
    patch(a,[cosd(t) inner*fliplr(cosd(t))],[sind(t) inner*fliplr(sind(t))],tint(c,.165),'EdgeColor','w','LineWidth',1.72);
    phi=(start+stop)/2;radius=.657+.095*donut;
    if share(i)>.066
        obj=centerLabel(a,radius*cosd(phi),radius*sind(phi),h{i},9.7,'center',true);obj.BackgroundColor='white';obj.Margin=1.5;
    end
    start=stop;
    patch(b,[0 1 1 0]*V(i),j+[-1 -1 1 1]*.265,tint(c,.22),'EdgeColor',tint(c,-.11),'LineWidth',.76);
    centerLabel(b,max(V)*1.095,j,sprintf('%g',V(i)),9.5);centerLabel(b,max(V)*1.39,j,sprintf('%.1f%%',share(i)*100),9.45,'center',true);
end
if donut,centerLabel(a,0,.066,sprintf('%g',sum(V)),16,'center',true);centerLabel(a,0,-.148,'Total',10);end
panelName(a,'Composition');panelName(b,'Absolute values and shares');
xlabel(b,'Value');xlabel(a,sprintf('%d categories   /   total %g',n,sum(V)),'FontSize',10);
