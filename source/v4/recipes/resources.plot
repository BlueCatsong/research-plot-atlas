@@ efficiency ablation_board
x,y=D[:,:2].T;n=len(D);names=condNames(o['names'],n)
abl=KEY=='ablation_board'
a.set_position([.099,.169,.356,.706]);b=f.add_axes([.565,.169,.399,.706])
if abl:
    gain=y-y[0]
    signedBars(a,gain,P)
    lim=max(np.max(np.abs(gain)),1e-9)
    a.set_xlim(min(0,gain.min())-.17*lim,gain.max()+.324*lim)
    a.set_xticks(np.unique([min(0,gain.min()) if gain.min()<-.25*lim else 0,0,gain.max()*.5,gain.max()]))
    a.set_yticks(np.arange(1,n+1),names)
    a.set_xlabel('Accuracy gain (percentage points)')
    panelName(a,'Accuracy relative to '+names[0])
    b.set_yticks([])
else:
    a.set(xlim=spanPad(x,.162),ylim=spanPad(y,.149))
    span=np.maximum(np.ptp(D[:,:2],axis=0),1e-8)
    pos=D[:,:2]/span;used=pos.copy()
    for i in range(n):
        t=np.arange(12)*np.pi/6+np.pi/4
        candidates=pos[i]+np.column_stack((np.cos(t),np.sin(t)))*.091
        dist=np.linalg.norm(candidates[:,None,:]-used[None,:,:],axis=2)
        loc=candidates[np.argmax(np.min(np.delete(dist,i,axis=1),axis=1))]
        used=np.vstack((used,loc))
        a.plot(*np.array([D[i,:2],loc*span]).T,color=tint(P[0],.21),lw=.84,zorder=2)
        a.plot(x[i],y[i],'o',mfc=P[0],mec='white',mew=.7,ms=6.85,zorder=4)
        centerLabel(a,*(loc*span),str(i+1),9,'center',True)
    axes_label(a,xl,yl);panelName(a,'Accuracy and latency')
b.set(xlim=(.5,4.5),ylim=(n+.5,.5),xticks=[1,2,3,4],xticklabels=[h[j] for j in [1,0,2,3]],yticks=np.arange(1,n+1),yticklabels=names if abl else [f'{i+1}   {v}' for i,v in enumerate(names)])
b.tick_params(length=0,pad=5.25,labelsize=9)
for j,k in enumerate([1,0,2,3],1):
    u=D[:,k];q=(u-u.min())/max(1e-9,np.ptp(u))
    if j>1:q=1-q
    for i,v in enumerate(u,1):
        c=tint(P[0],.96-.53*q[i-1])
        b.add_patch(Rectangle((j-.492,i-.492),.984,.984,ec='white',fc=c,lw=.75))
        centerLabel(b,j,i,f'{v:.2f}',9.15,'center',q[i-1]==1)
panelName(b,'Measured values by method')
b.set_xlabel('Darker = better within each column',fontsize=10)
%%
x=D(:,1);y=D(:,2);n=size(D,1);names=condNames(o.names,n);abl=strcmp(key,'ablation_board');
a.Position=[.099 .169 .356 .706];b=axes('Parent',f,'Position',[.565 .169 .399 .706]);hold(b,'on');
if abl
    gain=y-y(1);signedBars(a,gain,P);
    lim=max(max(abs(gain)),1e-9);
    xlim(a,[min(0,min(gain))-.17*lim max(gain)+.324*lim]);ticks=[0 max(gain)*.5 max(gain)];
    if min(gain)<-.25*lim,ticks=[min(gain) ticks];end
    ticks=unique(ticks);xticks(a,ticks);xticklabels(a,compose('%.3g',ticks));
    set(a,'YTick',1:n,'YTickLabel',names);xlabel(a,'Accuracy gain (percentage points)');panelName(a,['Accuracy relative to ' names{1}]);labs=names;
else
    xlim(a,spanPad(x,.162));ylim(a,spanPad(y,.149));labs=cell(1,n);
    span=max(max(D(:,1:2),[],1)-min(D(:,1:2),[],1),1e-8);
    pos=D(:,1:2)./span;used=pos;
    for i=1:n
        t=(0:11)'*pi/6+pi/4;candidates=pos(i,:)+[cos(t) sin(t)]*.091;
        dist=hypot(candidates(:,1)-used(:,1)',candidates(:,2)-used(:,2)');dist(:,i)=Inf;
        [~,pick]=max(min(dist,[],2));loc=candidates(pick,:);used=[used;loc];pt=loc.*span;
        plot(a,[x(i) pt(1)],[y(i) pt(2)],'-','Color',tint(P(1,:),.21),'LineWidth',.84);
        plot(a,x(i),y(i),'o','MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.7,'MarkerSize',6.85);
        centerLabel(a,pt(1),pt(2),sprintf('%d',i),9,'center',true);labs{i}=sprintf('%d   %s',i,names{i});
    end
    labelAxes(a,xl,yl);panelName(a,'Accuracy and latency');
end
seq=[2 1 3 4];
set(b,'XLim',[.5 4.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:4,'XTickLabel',h(seq),'YTick',1:n,'YTickLabel',labs,'TickLabelInterpreter','none','FontSize',9,'TickLength',[0 0]);
for j=1:4
    u=D(:,seq(j));q=(u-min(u))/max(1e-9,max(u)-min(u));
    if j>1,q=1-q;end
    for i=1:n
        c=tint(P(1,:),.96-.53*q(i));
        rectangle(b,'Position',[j-.492 i-.492 .984 .984],'FaceColor',c,'EdgeColor','w','LineWidth',.75);
        centerLabel(b,j,i,sprintf('%.2f',u(i)),9.15,'center',q(i)==1);
    end
end
panelName(b,'Measured values by method');xlabel(b,'Darker = better within each column','FontSize',10);
@@ pareto_front
sel=frontIndex(D);x,y=D[:,:2].T
gap=np.array([y[x<=limit].max() for limit in x])-y
a.set_position([.089,.164,.393,.70]);b=f.add_axes([.606,.164,.357,.70])
a.scatter(x,y,s=25,fc=tint(P[1],.42),ec='white',lw=.55)
a.plot(x[sel],y[sel],'o-',drawstyle='steps-post',color=P[0],ms=5.5,lw=1.6,mec=P[0],mew=1.28,mfc='white')
b.vlines(x,0,gap,color=tint(P[1],.4),lw=1.45)
b.scatter(x,gap,c=np.where((gap==0)[:,None],P[0],P[1]),s=25,ec='white',lw=.54,zorder=3)
for ax in [a,b]:
    ax.set_xlim(spanPad(x,.06));ax.set_xlabel(xl);ax.grid(axis='y',lw=.55)
a.set_ylabel(yl);b.set_ylabel('Accuracy loss (percentage points)',fontsize=10.3)
panelName(a,f'{len(sel)} nondominated configurations')
panelName(b,'Gap to the best feasible accuracy')
%%
sel=frontIndex(D);x=D(:,1);y=D(:,2);gap=zeros(size(y));
for i=1:numel(x),gap(i)=max(y(x<=x(i)))-y(i);end
a.Position=[.089 .164 .393 .70];b=axes('Parent',f,'Position',[.606 .164 .357 .70]);hold(b,'on');
scatter(a,x,y,25,'MarkerFaceColor',tint(P(2,:),.42),'MarkerEdgeColor','w','LineWidth',.55);
[xx,yy]=stepCoords(x(sel),y(sel));plot(a,xx,yy,'-','Color',P(1,:),'LineWidth',1.6);
plot(a,x(sel),y(sel),'o','MarkerEdgeColor',P(1,:),'MarkerFaceColor','w','MarkerSize',5.5,'LineWidth',1.28);
for i=1:numel(y),plot(b,[x(i) x(i)],[0 gap(i)],'Color',tint(P(2,:),.4),'LineWidth',1.45);end
scatter(b,x,gap,25,P(1+(gap>0),:),'filled','MarkerEdgeColor','w','LineWidth',.54);
for ax=[a b],xlim(ax,spanPad(x,.06));xlabel(ax,xl);set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
ylabel(a,yl);ylabel(b,'Accuracy loss (percentage points)','FontSize',10.3);
panelName(a,sprintf('%d nondominated configurations',numel(sel)));panelName(b,'Gap to the best feasible accuracy');
