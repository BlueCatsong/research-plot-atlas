@@ bullet
ref=o['reference']
if ref is None:
    if source is not None:raise ValueError("Set reference in the same units as the measurements")
    ref=85.
mu=D.mean(0);n=len(h)
idx=np.argsort(-mu,kind='stable');b=rowPair(f,a,n,.112,.531,.043)
a.set_xlim(spanPad(np.r_[D.ravel(),ref],.074))
rowFrame(a,[h[i] for i in idx],n,False)
for j,k in enumerate(idx,1):
    lo,lq,uq,hi=np.quantile(D[:,k],[0,.25,.75,1]);c=P[0]
    for x0,x1,ht,ff in [(lo,hi,.56,.85),(lq,uq,.56,.49)]:
        a.barh(j,x1-x0,height=ht,left=x0,fc=tint(c,ff),ec='none',zorder=1)
    a.barh(j,mu[k]-ref,left=ref,height=.16,fc=tint(c,-.18),ec='none',zorder=4)
    a.plot(mu[k],j,'o',ms=5.35,mfc=tint(c,-.18),mec='white',mew=.85,zorder=5)
    a.plot([ref,ref],[j-.342,j+.342],color=P[1],lw=2.45,zorder=6)
signedBars(b,mu[idx]-ref,P)
panelName(a,'Range, middle 50% and mean')
panelName(b,f'Mean minus target {ref:g}')
a.set_xlabel(yl);b.set_xlabel(deltaUnit(yl),fontsize=10)
%%
ref=o.reference;
if isempty(ref),assert(isempty(source),'Set reference in the same units as the measurements.');ref=85;end
mu=mean(D,1);n=numel(h);[~,idx]=sort(mu,'descend');b=rowPair(f,a,n,.112,.531,.043);
xlim(a,spanPad([D(:);ref],.074));rowFrame(a,h(idx),n,false);
for j=1:n
    k=idx(j);q=sampleQuant(D(:,k),[0 .25 .75 1]);c=P(1,:);
    patch(a,q([1 4 4 1]),j+[-1 -1 1 1]*.28,tint(c,.85),'EdgeColor','none');
    patch(a,q([2 3 3 2]),j+[-1 -1 1 1]*.28,tint(c,.49),'EdgeColor','none');
    patch(a,[ref mu(k) mu(k) ref],j+[-1 -1 1 1]*.08,tint(c,-.18),'EdgeColor','none');
    plot(a,mu(k),j,'o','MarkerSize',5.35,'MarkerFaceColor',tint(c,-.18),'MarkerEdgeColor','w','LineWidth',.85);
    plot(a,[ref ref],j+[-.342 .342],'Color',P(2,:),'LineWidth',2.45);
end
signedBars(b,mu(idx)-ref,P);
panelName(a,'Range, middle 50% and mean');panelName(b,sprintf('Mean minus target %g',ref));
xlabel(a,yl);xlabel(b,deltaUnit(yl),'FontSize',10);
@@ butterfly
if D.shape[0]!=2 or D.min()<0:raise ValueError('Use two nonnegative observations per category')
n=len(h);labels=twoNames(o['groups']);d=D[1]-D[0]
idx=np.argsort(-D.mean(0),kind='stable')
b=rowPair(f,a,n,.105,.57,.044)
lim=max(np.max(D),1e-8)
a.set_xlim(-1.36*lim,1.36*lim);rowFrame(a,[h[k] for k in idx],n,False)
a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{abs(x):g}'))
for j,i in enumerate(idx,1):
    handles=[]
    for k in range(2):
        sign=k*2-1;v=sign*D[k,i];c=P[1-k]
        handles.append(a.barh(j,v,height=.59,fc=tint(c,.31),ec=c,lw=.8))
        centerLabel(a,v+sign*.047*lim,j,f'{abs(v):.1f}',9.3,'left' if sign>0 else 'right')
a.axvline(0,lw=1,color='k')
signedBars(b,d[idx],P)
doubleLegend(a,handles,labels,2)
panelName(b,labels[1]+' minus '+labels[0])
a.set_xlabel(yl);b.set_xlabel(deltaUnit(yl),fontsize=9.35)
%%
assert(size(D,1)==2 && min(D(:))>=0,'Use two nonnegative observations per category.');
n=numel(h);labels=twoNames(o.groups);d=D(2,:)-D(1,:);
[~,idx]=sort(mean(D,1),'descend');b=rowPair(f,a,n,.105,.57,.044);
lim=max(max(D(:)),1e-8);xlim(a,[-1.36 1.36]*lim);rowFrame(a,h(idx),n,false);
ticks=xticks(a);xticks(a,ticks);xticklabels(a,compose('%g',abs(ticks)));
for j=1:n
    i=idx(j);handles=gobjects(1,2);
    for k=1:2
        sg=k*2-3;v=sg*D(k,i);c=P(3-k,:);
        handles(k)=patch(a,[0 v v 0],j+[-1 -1 1 1]*.295,tint(c,.31),'EdgeColor',c,'LineWidth',.8);
        ha='left';if sg<0,ha='right';end
        centerLabel(a,v+sg*.047*lim,j,sprintf('%.1f',abs(v)),9.3,ha);
    end
end
plot(a,[0 0],[.5 n+.5],'k-','LineWidth',1);signedBars(b,d(idx),P);doubleLegend(a,handles,labels,2);
panelName(b,[labels{2} ' minus ' labels{1}]);xlabel(a,yl);xlabel(b,deltaUnit(yl),'FontSize',9.35);
@@ range_bar
n=len(h);idx=np.argsort(-np.median(D,axis=0),kind='stable')
b=rowPair(f,a,n,.11,.527,.045)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
a.set_xlim(spanPad(D,.065));rowFrame(a,[h[i] for i in idx],n,False)
for x0 in [.304,.693]:b.axvline(x0,color='#c9d1dc',lw=.65)
for j,k in enumerate(idx,1):
    c=P[k];v=D[:,k]
    lo,lq,med,uq,hi=np.quantile(v,[0,.25,.5,.75,1])
    centerLabel(b,.15,j,f'{lq:.2f}',9.45)
    centerLabel(b,.50,j,f'{med:.2f}',9.75,'center',True)
    centerLabel(b,.845,j,f'{uq:.2f}',9.45)
    a.plot([lo,hi],[j,j],color=tint(c,-.21),lw=1.45)
    a.plot([lo,hi],[j,j],ls='none',marker='|',color=tint(c,-.18),mew=1.25,ms=9)
    a.barh(j,uq-lq,left=lq,height=.33,ec=tint(c,-.15),fc=tint(c,.43),lw=.95)
    a.plot([med,med],[j-.165,j+.165],lw=1.8,color='#152535')
    a.scatter(v,j+.275+swarm(v,.095),s=17,fc=tint(c,.52),ec=tint(c,-.2),lw=.6,zorder=3)
    a.plot(v.mean(),j,'D',mfc='white',ms=6.25,mec='#1a2837',mew=1.08,zorder=4)
a.set_xlabel(yl)
panelName(a,'Range, middle 50% and raw trials')
panelName(b,'Q1        Median         Q3')
b.set_xlabel('Diamond = mean',fontsize=10)
%%
n=numel(h);[~,idx]=sort(median(D,1),'descend');
b=rowPair(f,a,n,.11,.527,.045);xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);xlim(a,spanPad(D,.065));rowFrame(a,h(idx),n,false);
for x0=[.304 .693],plot(b,[x0 x0],[.5 n+.5],'-','Color',[201 209 220]/255,'LineWidth',.65);end
for j=1:n
    k=idx(j);c=P(k,:);v=D(:,k);
    q=sampleQuant(v,[0 .25 .5 .75 1]);
    centerLabel(b,.15,j,sprintf('%.2f',q(2)),9.45);
    centerLabel(b,.50,j,sprintf('%.2f',q(3)),9.75,'center',true);
    centerLabel(b,.845,j,sprintf('%.2f',q(4)),9.45);
    plot(a,q([1 5]),[j j],'Color',tint(c,-.21),'LineWidth',1.45);
    for r0=[1 5],plot(a,[q(r0) q(r0)],j+[-.092 .092],'Color',tint(c,-.18),'LineWidth',1.25);end
    patch(a,q([2 4 4 2]),j+[-1 -1 1 1]*.165,tint(c,.43),'EdgeColor',tint(c,-.15),'LineWidth',.95);
    plot(a,[q(3) q(3)],j+[-.165 .165],'LineWidth',1.8,'Color',[.08 .15 .21]);
    scatter(a,v,j+.275+swarm(v,.095),17,'MarkerFaceColor',tint(c,.52),'MarkerEdgeColor',tint(c,-.2),'LineWidth',.6);
    plot(a,mean(v),j,'d','MarkerFaceColor','w','MarkerSize',6.25,'MarkerEdgeColor',[.1 .16 .22],'LineWidth',1.08);
end
xlabel(a,yl);panelName(a,'Range, middle 50% and raw trials');panelName(b,'Q1        Median         Q3');xlabel(b,'Diamond = mean','FontSize',10);
@@ deviation_table
n=len(h);idx=np.argsort(-D.mean(0),kind='stable')
b=rowPair(f,a,n,.106,.626,.047)
a.set_position([.106,.239,.626,.627]);b.set_position([.779,.239,.189,.627])
avg=D.mean();Z=D[:,idx].T-avg;lim=max(np.max(abs(Z)),1e-12)
step=max(1,int(np.ceil(len(D)/12)))
im=a.imshow(Z,cmap=LinearSegmentedColormap.from_list('signed',[P[1],'#ffffff',P[0]]),aspect='auto',vmin=-lim,vmax=lim,interpolation='nearest')
a.set_xticks(np.arange(0,len(D),step),np.arange(1,len(D)+1,step));a.set_yticks(np.arange(n),[h[j] for j in idx])
a.set_xticks(np.arange(.5,len(D)-1),minor=True);a.set_yticks(np.arange(.5,n-1),minor=True)
a.grid(False);a.grid(which='minor',color='white',lw=1.2,alpha=1)
a.tick_params(axis='both',which='minor',length=0)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,j in enumerate(idx,1):
    centerLabel(b,.26,i,f'{D[:,j].mean():.2f}',9.8,'center',True)
    centerLabel(b,.755,i,f'{D[:,j].std(ddof=1):.2f}',9.6)
panelName(a,f'Trial deviation from overall mean {avg:.2f}')
panelName(b,'Mean         SD')
b.set_xlabel(yl,fontsize=10)
cb=f.colorbar(im,cax=f.add_axes([.147,.087,.544,.028]),orientation='horizontal',ticks=[-lim,0,lim])
cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}'))
%%
n=numel(h);[~,idx]=sort(mean(D,1),'descend');
b=rowPair(f,a,n,.106,.626,.047);avg=mean(D(:));Z=D(:,idx)'-avg;lim=max(max(abs(Z(:))),1e-12);
a.Position=[.106 .239 .626 .627];b.Position=[.779 .239 .189 .627];
nt=size(D,1);step=max(1,ceil(nt/12));imagesc(a,Z,[-lim lim]);
colormap(a,interp1([0 .5 1],[P(2,:);1 1 1;P(1,:)],linspace(0,1,257)));
set(a,'XLim',[.5 nt+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:step:nt,'YTick',1:n,'YTickLabel',h(idx),'TickLabelInterpreter','none');
for j=1:nt-1,plot(a,[j j]+.5,[.5 n+.5],'w-','LineWidth',1.2);end
for j=1:n-1,plot(a,[.5 nt+.5],[j j]+.5,'w-','LineWidth',1.2);end
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);centerLabel(b,.26,i,sprintf('%.2f',mean(D(:,j))),9.8,'center',true);
    centerLabel(b,.755,i,sprintf('%.2f',std(D(:,j))),9.6);
end
panelName(a,sprintf('Trial deviation from overall mean %.2f',avg));panelName(b,'Mean         SD');
xlabel(b,yl,'FontSize',10);pos=a.Position;
cb=colorbar(a,'southoutside');a.Position=pos;cb.Position=[.147 .087 .544 .028];cb.Ticks=[-lim 0 lim];cb.TickLabels=compose('%.2f',[-lim 0 lim]);
