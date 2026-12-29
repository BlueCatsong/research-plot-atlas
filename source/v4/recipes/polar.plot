@@ radial_groups
scoreCheck(D)
n,m=D.shape;names=condNames(o['names'],n)
b=radarPair(f,a);webFrame(a,h,1)
handles=[]
for i in range(n):
    for j in range(m):
        mid=90-360*j/m+(n-1-2*i)*.39*360/(n*m)
        delta=360/(n*m)*.355
        wedge=Wedge((0,0),D[i,j],mid-delta,mid+delta,fc=tint(P[i],.1),ec=tint(P[i],-.18),lw=.7)
        a.add_patch(wedge)
        if not j:handles.append(wedge)
doubleLegend(a,handles,names,n)
a.set_xlabel('Radial length   /   0 to 1 in steps of 0.25',fontsize=10)
chipTable(b,D.T,P,h,names,leaders=True)
panelName(b,'Scores by metric')
b.set_xlabel('Outlined cells mark the highest score',fontsize=9.3)
%%
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);
b=radarPair(f,a);webFrame(a,h,1);handles=gobjects(1,n);
for i=1:n
    for j=1:m
        mid=90-360*(j-1)/m+(n+1-2*i)*.39*360/(n*m);delta=360/(n*m)*.355;
        t=linspace(mid-delta,mid+delta,30);
        obj=patch(a,[0 D(i,j)*cosd(t)],[0 D(i,j)*sind(t)],tint(P(i,:),.1),'EdgeColor',tint(P(i,:),-.18),'LineWidth',.7);
        if j==1,handles(i)=obj;end
    end
end
doubleLegend(a,handles,names,n);
xlabel(a,'Radial length   /   0 to 1 in steps of 0.25','FontSize',10);
chipTable(b,D',P,h,names,'%.2f',false,true);
panelName(b,'Scores by metric');xlabel(b,'Outlined cells mark the highest score','FontSize',9.3);
@@ ring_heatmap
scoreCheck(D)
n,m=D.shape;names=condNames(o['names'],n)
b=radarPair(f,a);webFrame(a,h,2)
for i in range(n):
    for j in range(m):
        mid=90-360*j/m
        v=D[i,j];col=tint(P[i],1-v)
        a.add_patch(Wedge((0,0),.225+.775*(i+1)/n,mid-178/m,mid+178/m,width=.775/n,fc=col,ec='white',lw=1.05))
centerLabel(a,0,.062,names[0],9,'center',True);centerLabel(a,0,-.077,'inside',8.7)
panelName(a,'Scores by method')
a.set_xlabel('Inner to outer    /    '+'  ·  '.join(names),fontsize=9.45)
rowFrame(b,h,m)
b.set_xlim(-.03,1.03)
handles=[]
for i in range(n):
    handles.append(b.plot(D[i],np.arange(1,m+1),color=tint(P[i],-.08),marker='os^Dvp'[i%6],ls=['-','--','-.',':'][i%4],lw=1.6,ms=5.55,mec=tint(P[i],-.05),mfc='white' if i%2 else P[i],mew=1.3)[0])
doubleLegend(b,handles,names,n)
b.set_xlabel(yl)
%%
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);
b=radarPair(f,a);webFrame(a,h,2);
for i=1:n
    for j=1:m
        mid=90-360*(j-1)/m;t=linspace(mid-178/m,mid+178/m,36);
        outer=.225+.775*i/n;inner=outer-.775/n;col=tint(P(i,:),1-D(i,j));
        patch(a,[outer*cosd(t) inner*fliplr(cosd(t))],[outer*sind(t) inner*fliplr(sind(t))],col,'EdgeColor','w','LineWidth',1.05);
    end
end
centerLabel(a,0,.062,names{1},9,'center',true);centerLabel(a,0,-.077,'inside',8.7);
panelName(a,'Scores by method');xlabel(a,['Inner to outer    /    ' strjoin(names,'  ·  ')],'FontSize',9.45);
xlim(b,[-.03 1.03]);rowFrame(b,h,m);handles=gobjects(1,n);mk={'o','s','^','d','v','p'};ls={'-','--','-.',':'};
for i=1:n
    fc=P(i,:);if mod(i,2)==0,fc=[1 1 1];end
    handles(i)=plot(b,D(i,:),1:m,'Color',tint(P(i,:),-.08),'Marker',mk{mod(i-1,6)+1},'LineStyle',ls{mod(i-1,4)+1},'LineWidth',1.6,'MarkerSize',5.55,'MarkerEdgeColor',tint(P(i,:),-.05),'MarkerFaceColor',fc);
end
doubleLegend(b,handles,names,n);xlabel(b,yl);
@@ parallel
scoreCheck(D)
n,m=D.shape;names=condNames(o['names'],n)
a.set_position([.112,.475,.852,.421])
b=f.add_axes([.112,.118,.852,.267])
a.set(xlim=(.5,m+.5),ylim=(-.025,1.035),xticks=np.arange(1,m+1),xticklabels=[],yticks=[0,.25,.5,.75,1])
a.grid(axis='y',lw=.57,alpha=.78)
for j in range(m):
    a.plot([j+1,j+1],[0,1],color='#c4ced9',lw=1,zorder=0)
    a.plot([j+1,j+1],[D[:,j].min(),D[:,j].max()],color='#e1e7ef',lw=9,zorder=0,solid_capstyle='butt')
handles=[]
for i in range(n):
    handles.append(a.plot(np.arange(1,m+1),D[i],ls=['-','--','-.',':'][i%4],marker='os^Dp'[i%5],mec=P[i],mfc=P[i] if not i%2 else 'white',color=P[i],lw=1.95,ms=6.3,mew=1.33)[0])
doubleLegend(a,handles,names,n);a.set_ylabel(yl)
chipTable(b,D-D.max(0),np.tile(P[0],(m,1)),names,h,fmt='%.2f')
panelName(b,'Gap to the highest score on each metric')
%%
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);
a.Position=[.112 .475 .852 .421];b=axes('Parent',f,'Position',[.112 .118 .852 .267]);hold(b,'on');
set(a,'XLim',[.5 m+.5],'YLim',[-.025 1.035],'XTick',1:m,'XTickLabel',{},'YTick',[0 .25 .5 .75 1],'YGrid','on');
for j=1:m
    plot(a,[j j],[0 1],'Color',[196 206 217]/255,'LineWidth',1);
    plot(a,[j j],[min(D(:,j)) max(D(:,j))],'Color',[225 231 239]/255,'LineWidth',9);
end
handles=gobjects(1,n);mk={'o','s','^','d','p'};ls={'-','--','-.',':'};
for i=1:n
    fc=P(i,:);if mod(i,2)==0,fc=[1 1 1];end
    handles(i)=plot(a,1:m,D(i,:),'LineStyle',ls{mod(i-1,4)+1},'Marker',mk{mod(i-1,5)+1},'MarkerEdgeColor',P(i,:),'MarkerFaceColor',fc,'Color',P(i,:),'LineWidth',1.95,'MarkerSize',6.3);
end
doubleLegend(a,handles,names,n);ylabel(a,yl);
chipTable(b,D-max(D,[],1),repmat(P(1,:),m,1),names,h,'%.2f');
panelName(b,'Gap to the highest score on each metric');
