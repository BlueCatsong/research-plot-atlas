@@ bar error_bar
n=len(h);mu=D.mean(0);ci=KEY=='error_bar'
err=intervalWidth(D) if ci else np.zeros(n)
lim=spanPad(np.r_[D.ravel(),mu-err,mu+err],.11)
a.set_position([.084,.171,.385,.689])
b=f.add_axes([.57,.171,.397,.689])
lo,hi=spanPad(np.r_[mu-err,mu+err,0],.137)
a.set(ylim=(min(lo,0) if np.min(mu-err)<0 else 0,max(hi,0)),xlim=(.45,n+.55))
b.set(ylim=lim,xlim=(.45,n+.55))
for ax in (a,b):
    ax.set_xticks(np.arange(1,n+1),h,rotation=35 if n>5 else 0,ha='right' if n>5 else 'center',fontsize=9)
    ax.grid(axis='y',lw=.55,alpha=.85)
    if n>5:ax.tick_params(axis='x',pad=8.4)
    ax.set_ylabel(yl,fontsize=10)
a.axhline(0,lw=.8,color='k')
for j,v in enumerate(mu,1):
    c=P[0] if ci else P[j-1];edge=tint(c,-.25)
    a.bar(j,v,width=.66,fc=tint(c,.34),ec=edge,lw=.9,zorder=2)
    if ci:a.errorbar(j,v,yerr=err[j-1],fmt='none',capsize=3.7,lw=1.3,color=edge,zorder=4)
    centerLabel(a,j,v+err[j-1]+.048*(hi-lo),f'{v:.1f}',8.35 if n>5 else 9.4,'center',True)
    vals=D[:,j-1]
    b.scatter(j+swarm(vals,.234),vals,s=14,fc=tint(c,.72),ec=tint(c,.065),lw=.65,zorder=2)
    if ci:
        b.errorbar(j,v,yerr=err[j-1],fmt='s',ms=5.4,capsize=4,mfc=c,mec=edge,mew=1.3,color=edge,lw=1.7,zorder=4)
    else:
        b.plot([j-.32,j+.32],[v,v],color=edge,lw=2.15,zorder=4)
panelName(a,'Means and 95% CI' if ci else 'Mean by method')
panelName(b,'Trials and 95% CI' if ci else 'Trials and group means')
%%
n=numel(h);mu=mean(D,1);ci=strcmp(key,'error_bar');err=zeros(1,n);
if ci,err=intervalWidth(D);end
lim=spanPad([D(:)' mu-err mu+err],.11);
a.Position=[.084 .171 .385 .689];b=axes('Parent',f,'Position',[.57 .171 .397 .689]);hold(b,'on');
bound=spanPad([mu-err mu+err 0],.137);
if min(mu-err)>=0,bound(1)=0;end
ylim(a,bound);ylim(b,lim);
for ax=[a b]
    set(ax,'XLim',[.45 n+.55],'XTick',1:n,'XTickLabel',h,'TickLabelInterpreter','none','YGrid','on','FontSize',9.25,'GridColor',[.82 .86 .91],'GridAlpha',.52);
    if n>5,xtickangle(ax,35);if isprop(ax.XAxis,'TickLabelGapOffset'),ax.XAxis.TickLabelGapOffset=4;end;else,xtickangle(ax,0);end
    ylabel(ax,yl,'FontSize',10);
end
plot(a,[.45 n+.55],[0 0],'k-','LineWidth',.8);ts=9.4;if n>5,ts=8.35;end
for j=1:n
    c=P(j,:);if ci,c=P(1,:);end
    edge=tint(c,-.25);v=mu(j);
    patch(a,j+[-1 1 1 -1]*.33,[0 0 v v],tint(c,.34),'EdgeColor',edge,'LineWidth',.9);
    if ci,errorbar(a,j,v,err(j),'CapSize',7.4,'LineWidth',1.3,'Color',edge,'LineStyle','none');end
    centerLabel(a,j,v+err(j)+.048*diff(bound),sprintf('%.1f',v),ts,'center',true);
    vals=D(:,j);
    scatter(b,j+swarm(vals,.234),vals,14,'MarkerFaceColor',tint(c,.72),'MarkerEdgeColor',tint(c,.065),'LineWidth',.65);
    if ci
        errorbar(b,j,v,err(j),'s','MarkerSize',5.4,'CapSize',8,'MarkerFaceColor',c,'MarkerEdgeColor',edge,'Color',edge,'LineWidth',1.7);
    else
        plot(b,[j-.32 j+.32],[v v],'-','Color',edge,'LineWidth',2.15);
    end
end
if ci,panelName(a,'Means and 95% CI');panelName(b,'Trials and 95% CI');
else,panelName(a,'Mean by method');panelName(b,'Trials and group means');end
@@ horizontal_bar
mu=D.mean(0);sd=D.std(0,ddof=1);n=len(h)
idx=np.argsort(-mu,kind='stable')
b=rowPair(f,a,n,.11,.501,.048)
lim=spanPad(np.r_[mu,0],.22);a.set_xlim(min(0,lim[0]) if min(mu)<0 else 0,lim[1])
rowFrame(a,[h[j] for j in idx],n,False)
a.axvline(0,color='k',lw=.8)
b.set_xlim(0,max(max(sd),1e-10)*1.31);rowFrame(b,None,n,False)
for i,j in enumerate(idx,1):
    rgb=P[0];v=mu[j]
    a.barh(i,v,height=.603,color=tint(rgb,.15+.43*(i-1)/n),ec=tint(rgb,-.15),lw=.75)
    offset=.012*np.ptp(lim)*(1 if v>=0 else -1)
    centerLabel(a,v+offset,i,f'{v:.2f}',9.45,'left' if v>=0 else 'right',True)
    b.plot([0,sd[j]],[i,i],color=tint(P[1],.42),lw=2.75)
    b.plot(sd[j],i,'D',ms=6.6,mfc=P[1],mec=tint(P[1],-.2))
    centerLabel(b,sd[j]+.066*max(sd),i,f'{sd[j]:.2f}',9.45,'left')
panelName(a,'Ordered means')
panelName(b,'Standard deviation')
a.set_xlabel(yl);b.set_xlabel(f'SD   /   n = {len(D)}')
%%
mu=mean(D,1);sd=std(D,0,1);n=numel(h);[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.11,.501,.048);
lim=spanPad([mu 0],.22);if min(mu)>=0,lim(1)=0;end
xlim(a,lim);rowFrame(a,h(idx),n,false);plot(a,[0 0],[.5 n+.5],'k-','LineWidth',.8);
xlim(b,[0 max(max(sd),1e-10)*1.31]);rowFrame(b,{},n,false);
for i=1:n
    j=idx(i);rgb=P(1,:);v=mu(j);
    patch(a,[0 v v 0],i+[-1 -1 1 1]*.3015,tint(rgb,.15+.43*(i-1)/n),'EdgeColor',tint(rgb,-.15),'LineWidth',.75);
    offset=.012*diff(lim);ha='left';if v<0,offset=-offset;ha='right';end
    centerLabel(a,v+offset,i,sprintf('%.2f',v),9.45,ha,true);
    plot(b,[0 sd(j)],[i i],'-','Color',tint(P(2,:),.42),'LineWidth',2.75);
    plot(b,sd(j),i,'d','MarkerSize',6.6,'MarkerFaceColor',P(2,:),'MarkerEdgeColor',tint(P(2,:),-.2));
    centerLabel(b,sd(j)+.066*max(sd),i,sprintf('%.2f',sd(j)),9.45,'left');
end
panelName(a,'Ordered means');panelName(b,'Standard deviation');
xlabel(a,yl);xlabel(b,sprintf('SD   /   n = %d',size(D,1)));
@@ grouped_bar
G=np.unique(D[:,0]);n=len(G);m=len(h)-1
M=np.stack([D[D[:,0]==g,1:].mean(0) for g in G])
labels=condNames(o['groups'],n) if o['groups'] else [f'{z:g}' for z in G]
a.set_position([.083,.165,.407,.682]);b=f.add_axes([.581,.165,.391,.682])
xx=np.arange(1,n+1);w=.8/m
handles=[]
for j,v in enumerate(M.T):
    a.bar(xx+w*(j-(m-1)/2),v,width=w*.928,color=tint(P[j],.24),ec=tint(P[j],-.23),lw=.79)
    handles.append(b.plot(xx,v,ls=o['styles'][j%len(o['styles'])],marker='os^Dvp'[j%6],ms=6.75,mec=tint(P[j],-.22),mfc=P[j],color=tint(P[j],-.15),lw=1.8)[0])
a.set_xlim(.41,n+.59);b.set_xlim(.79,n+.21);b.set_ylim(spanPad(M,.115))
for ax in (a,b):
    ax.set_xticks(xx,labels);ax.set_xlabel(xl);ax.set_ylabel(yl,fontsize=10)
    ax.grid(axis='y',lw=.55)
f.legend(handles,h[1:],loc='upper center',ncol=m,bbox_to_anchor=(.52,.982),columnspacing=2.2,fontsize=10.3)
%%
G=unique(D(:,1));n=numel(G);m=numel(h)-1;M=zeros(n,m);
for i=1:n,M(i,:)=mean(D(D(:,1)==G(i),2:end),1);end
names=cellstr(compose('%g',G));if ~isempty(o.groups),names=condNames(o.groups,n);end
a.Position=[.083 .165 .407 .682];b=axes('Parent',f,'Position',[.581 .165 .391 .682]);hold(b,'on');
w=.8/m;handles=gobjects(1,m);mk={'o','s','^','d','v','p'};
for j=1:m
    for i=1:n
        xv=i+w*(j-(m+1)/2);
        patch(a,xv+[-1 1 1 -1]*w*.464,[0 0 1 1]*M(i,j),tint(P(j,:),.24),'EdgeColor',tint(P(j,:),-.23),'LineWidth',.79);
    end
    handles(j)=plot(b,1:n,M(:,j),'LineStyle',o.styles{mod(j-1,numel(o.styles))+1},'Marker',mk{mod(j-1,6)+1},'MarkerSize',6.75,'MarkerEdgeColor',tint(P(j,:),-.22),'MarkerFaceColor',P(j,:),'Color',tint(P(j,:),-.15),'LineWidth',1.8);
end
xlim(a,[.41 n+.59]);xlim(b,[.79 n+.21]);ylim(b,spanPad(M,.115));
ylim(a,[min(0,min(M(:))*1.08) max(0,max(M(:))*1.08)]);
for ax=[a b],set(ax,'XTick',1:n,'XTickLabel',names,'TickLabelInterpreter','none','YGrid','on','GridColor',[.82 .86 .91],'GridAlpha',.52);xlabel(ax,xl);ylabel(ax,yl,'FontSize',10);end
lg=doubleLegend(b,handles,h(2:end),m);lg.FontSize=10.3;lg.Units='normalized';q=lg.Position;lg.Position=[.522-q(3)/2 .876 q(3:4)];
