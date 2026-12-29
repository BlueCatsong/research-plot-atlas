@@ radar
scoreCheck(D)
names=condNames(o['names'],len(D))
b=radarPair(f,a)
x,y=webFrame(a,h)
handles=[webTrace(a,x,y,v,P[i],i) for i,v in enumerate(D)]
doubleLegend(a,handles,names,len(names))
a.set_xlabel('Score   /   0 to 1 in steps of 0.25',fontsize=10)
chipTable(b,D.T,P,h,names,leaders=True)
panelName(b,'Scores by metric')
b.set_xlabel('Outlined cells mark the highest score',fontsize=9.3)
%%
scoreCheck(D);
names=condNames(o.names,size(D,1));b=radarPair(f,a);
[x,y]=webFrame(a,h);handles=gobjects(1,size(D,1));
for i=1:size(D,1),handles(i)=webTrace(a,x,y,D(i,:),P(i,:),i);end
doubleLegend(a,handles,names,numel(names));
xlabel(a,'Score   /   0 to 1 in steps of 0.25','FontSize',10);
chipTable(b,D',P,h,names,'%.2f',false,true);
panelName(b,'Scores by metric');xlabel(b,'Outlined cells mark the highest score','FontSize',9.3);
@@ radar_facets
scoreCheck(D)
n=len(D)-1
if not 2<=n<=4:raise ValueError('Use a reference followed by 2 to 4 candidates')
names=condNames(o['names'],len(D)) if o['names'] else ['Reference',*condNames(None,n)]
f.clear()
for j in range(n):
    ax=f.add_axes([.016+j*.969/n,.138,.969/n-.012,.705])
    x,y=webFrame(ax,webLabels(h),fs=8.4)
    base=webTrace(ax,x,y,D[0],np.array([.32,.35,.4]),1,False,1.42)
    act=webTrace(ax,x,y,D[j+1],P[j],0)
    panelName(ax,names[j+1]+'   /   '+str(np.sum(D[j+1]>D[0]))+' of '+str(len(h))+' higher')
    ax.legend([base,act],[names[0],names[j+1]],ncol=2,loc='upper center',bbox_to_anchor=(.5,-.015),borderaxespad=0,fontsize=9.35,handlelength=2.35,handletextpad=.55,columnspacing=1.25)
f.text(.5,.042,'Same reference in every panel    /    score 0 to 1 in steps of 0.25',ha='center',va='center',fontsize=10.1)
%%
scoreCheck(D);n=size(D,1)-1;
assert(n>=2 && n<=4,'Use a reference followed by 2 to 4 candidates.');
names=[{'Reference'} condNames({},n)];
if ~isempty(o.names),names=condNames(o.names,size(D,1));end
delete(a);
for j=1:n
    ax=axes('Parent',f,'Position',[.016+(j-1)*.969/n .138 .969/n-.012 .705]);hold(ax,'on');
    [x,y]=webFrame(ax,webLabels(h),0,8.4);
    base=webTrace(ax,x,y,D(1,:),[.32 .35 .4],2,false,1.42);
    act=webTrace(ax,x,y,D(j+1,:),P(j,:),1);
    panelName(ax,sprintf('%s   /   %d of %d higher',names{j+1},sum(D(j+1,:)>D(1,:)),numel(h)));
    lg=doubleLegend(ax,[base act],{names{1} names{j+1}},2);lg.FontSize=9.35;
    p=ax.Position;l=lg.Position;lg.Position=[p(1)+(p(3)-l(3))/2 p(2)-l(4)-.003 l(3:4)];
end
annotation(f,'textbox',[.08 .01 .84 .067],'String','Same reference in every panel    /    score 0 to 1 in steps of 0.25','EdgeColor','none','Color','k','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10.1,'Interpreter','none');
@@ radar_band
scoreCheck(D)
if len(D)<4:raise ValueError('At least four trials are required')
b=radarPair(f,a);x,y=webFrame(a,h)
lo,med,hi=sampleQuant(D,[.25,.5,.75])
for j in range(len(h)):
    k=[j-1,j,j,j-1];v=[lo[j-1],lo[j],hi[j],hi[j-1]]
    a.fill(x[k]*v,y[k]*v,fc=tint(P[0],.48),ec='none',zorder=1)
for v in [lo,hi]:
    a.plot(np.r_[x*v,x[0]*v[0]],np.r_[y*v,y[0]*v[0]],color=P[0],lw=.97,zorder=2)
webTrace(a,x,y,med,P[0],0,False,2.05)
a.set_xlabel('Score   /   0 to 1 in steps of 0.25',fontsize=10)
panelName(a,'Median and interquartile band')
b.set_xlim(-.035,1.035);rowFrame(b,h,len(h))
for j,v in enumerate(D.T):
    b.scatter(v,j+1+swarm(v,.26),s=13,lw=.5,edgecolors=tint(P[0],.24),facecolors=tint(P[0],.78))
    b.plot([lo[j],hi[j]],[j+1]*2,color=P[0],lw=3.75,solid_capstyle='butt',zorder=3)
    b.plot(med[j],j+1,'D',ms=5.7,mfc='white',mec=tint(P[0],-.2),mew=1.5,zorder=5)
panelName(b,f'Individual trials   /   n = {len(D)}')
b.set_xlabel(yl)
%%
scoreCheck(D);assert(size(D,1)>=4,'At least four trials are required.');
b=radarPair(f,a);[x,y]=webFrame(a,h);
q=sampleQuant(D,[.25 .5 .75]);lo=q(1,:);med=q(2,:);hi=q(3,:);
for j=1:numel(h)
    idx=mod(j-2,numel(h))+1;k=[idx j j idx];v=[lo(idx) lo(j) hi(j) hi(idx)];
    patch(a,x(k).*v,y(k).*v,tint(P(1,:),.48),'EdgeColor','none');
end
for ix=[1 3]
    v=q(ix,:);plot(a,[x.*v x(1)*v(1)],[y.*v y(1)*v(1)],'Color',P(1,:),'LineWidth',.97);
end
webTrace(a,x,y,med,P(1,:),1,false,2.05);xlabel(a,'Score   /   0 to 1 in steps of 0.25','FontSize',10);
panelName(a,'Median and interquartile band');
xlim(b,[-.035 1.035]);rowFrame(b,h,numel(h));
for j=1:numel(h)
    v=D(:,j);
    scatter(b,v,j+swarm(v,.26),13,'LineWidth',.5,'MarkerEdgeColor',tint(P(1,:),.24),'MarkerFaceColor',tint(P(1,:),.78));
    plot(b,[lo(j) hi(j)],[j j],'Color',P(1,:),'LineWidth',3.75);
    plot(b,med(j),j,'d','MarkerSize',5.7,'MarkerFaceColor','w','MarkerEdgeColor',tint(P(1,:),-.2),'LineWidth',1.5);
end
panelName(b,sprintf('Individual trials   /   n = %d',size(D,1)));xlabel(b,yl);
@@ radar_delta
scoreCheck(D)
if len(D)!=2:raise ValueError('Two rows required')
labels=twoNames(o['groups'])
b=radarPair(f,a);x,y=webFrame(a,h)
handles=[webTrace(a,x,y,v,P[1-i],1-i) for i,v in enumerate(D)]
doubleLegend(a,handles,labels,2)
a.set_xlabel('Score   /   0 to 1 in steps of 0.25',fontsize=10)
signedBars(b,D[1]-D[0],P,'%+.2f')
b.set_yticks(np.arange(1,len(h)+1),h)
panelName(b,labels[1]+' minus '+labels[0])
b.set_xlabel('Score difference')
%%
scoreCheck(D);assert(size(D,1)==2,'Two rows required.');
labels=twoNames(o.groups);b=radarPair(f,a);[x,y]=webFrame(a,h);
handles=gobjects(1,2);
for i=1:2,handles(i)=webTrace(a,x,y,D(i,:),P(3-i,:),3-i);end
doubleLegend(a,handles,labels,2);xlabel(a,'Score   /   0 to 1 in steps of 0.25','FontSize',10);
signedBars(b,D(2,:)-D(1,:),P,'%+.2f');set(b,'YTick',1:numel(h),'YTickLabel',h);
panelName(b,[labels{2} ' minus ' labels{1}]);xlabel(b,'Score difference');
@@ radar_target
scoreCheck(D)
if len(D)!=3:raise ValueError('Use one target row and two candidates')
names=condNames(o['names'],3) if o['names'] else ['Target','M1','M2']
b=radarPair(f,a);x,y=webFrame(a,h)
handles=[webTrace(a,x,y,D[0],np.array([.29,.33,.37]),1,False,1.55)]
for j in (1,2):handles.append(webTrace(a,x,y,D[j],P[j-1],(j-1)*2))
doubleLegend(a,handles,names)
a.set_xlabel('Score   /   0 to 1 in steps of 0.25',fontsize=10)
delta=(D[1:]-D[0]).T
chipTable(b,delta,P,h,names[1:],'%+.2f',True)
panelName(b,'Score minus '+names[0])
b.set_xlabel('Signed differences',fontsize=10)
%%
scoreCheck(D);assert(size(D,1)==3,'Use one target row and two candidates.');
names={'Target','M1','M2'};if ~isempty(o.names),names=condNames(o.names,3);end
b=radarPair(f,a);[x,y]=webFrame(a,h);
handles=gobjects(1,3);handles(1)=webTrace(a,x,y,D(1,:),[.29 .33 .37],2,false,1.55);
for j=2:3,handles(j)=webTrace(a,x,y,D(j,:),P(j-1,:),2*j-3);end
doubleLegend(a,handles,names);xlabel(a,'Score   /   0 to 1 in steps of 0.25','FontSize',10);
delta=(D(2:end,:)-D(1,:))';chipTable(b,delta,P,h,names(2:end),'%+.2f',true);
panelName(b,['Score minus ' names{1}]);xlabel(b,'Signed differences','FontSize',10);
