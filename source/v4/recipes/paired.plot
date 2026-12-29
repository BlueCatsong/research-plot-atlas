@@ paired_forest
if D.shape[1]!=3:raise ValueError('Use group, before, after')
G=np.unique(D[:,0]);n=len(G)
names=condNames(o['groups'],n) if o['groups'] else [f'{h[0]} {g:g}' for g in G]
diffs=[D[D[:,0]==g,2]-D[D[:,0]==g,1] for g in G]
mu=np.array([v.mean() for v in diffs]);ci=np.array([intervalWidth(v) for v in diffs])
idx=np.argsort(-mu,kind='stable')
b=rowPair(f,a,n,.125,.489,.046)
a.set_xlim(spanPad(np.r_[np.concatenate(diffs),mu-ci,mu+ci,0],.065))
rowFrame(a,[names[j] for j in idx],n)
a.axvline(0,color='#303d4a',ls='--',lw=1)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,j in enumerate(idx,1):
    vals=diffs[j];c=P[int(mu[j]<0)]
    a.scatter(vals,i+.15+swarm(vals,.142),s=16,fc=tint(c,.69),ec=tint(c,.03),lw=.55)
    a.errorbar(mu[j],i-.137,xerr=ci[j],fmt='D',color=tint(c,-.24),capsize=3.15,ms=5.75,mfc=c,lw=1.7,mew=1.2)
    centerLabel(b,.119,i,f'{mu[j]:+.2f}',9.45,'center',True)
    centerLabel(b,.537,i,f'[{mu[j]-ci[j]:+.2f},  {mu[j]+ci[j]:+.2f}]',9.55)
    centerLabel(b,.907,i,f'{len(vals)}',9.6)
for x0 in [.239,.827]:b.axvline(x0,lw=.65,color='#b9c4ce')
panelName(a,'Paired changes and mean estimates')
panelName(b,'Mean           95% CI             n')
a.set_xlabel(deltaUnit(yl));b.set_xlabel(h[2]+' minus '+h[1])
%%
assert(size(D,2)==3,'Use group, before, after.');
G=unique(D(:,1));n=numel(G);
names=arrayfun(@(g)sprintf('%s %g',h{1},g),G,'UniformOutput',false);
if ~isempty(o.groups),names=condNames(o.groups,n);end
diffs=cell(1,n);mu=zeros(1,n);ci=mu;
for j=1:n
    diffs{j}=D(D(:,1)==G(j),3)-D(D(:,1)==G(j),2);
    mu(j)=mean(diffs{j});ci(j)=intervalWidth(diffs{j});
end
[~,idx]=sort(mu,'descend');b=rowPair(f,a,n,.125,.489,.046);
xlim(a,spanPad([D(:,3)-D(:,2);mu'-ci';mu'+ci';0],.065));rowFrame(a,names(idx),n);
plot(a,[0 0],[.5 n+.5],'--','Color',[48 61 74]/255,'LineWidth',1);xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);vals=diffs{j};c=P(1+(mu(j)<0),:);
    scatter(a,vals,i+.15+swarm(vals,.142),16,'MarkerFaceColor',tint(c,.69),'MarkerEdgeColor',tint(c,.03),'LineWidth',.55);
    errorbar(a,mu(j),i-.137,ci(j),'horizontal','d','Color',tint(c,-.24),'CapSize',6.3,'MarkerSize',5.75,'MarkerFaceColor',c,'LineWidth',1.7);
    centerLabel(b,.119,i,sprintf('%+.2f',mu(j)),9.45,'center',true);
    centerLabel(b,.537,i,sprintf('[%+.2f,  %+.2f]',mu(j)-ci(j),mu(j)+ci(j)),9.55);
    centerLabel(b,.907,i,sprintf('%d',numel(vals)),9.6);
end
for x0=[.239 .827],plot(b,[x0 x0],[.5 n+.5],'-','Color',[185 196 206]/255,'LineWidth',.65);end
panelName(a,'Paired changes and mean estimates');panelName(b,'Mean           95% CI             n');
xlabel(a,deltaUnit(yl));xlabel(b,[h{3} ' minus ' h{2}]);
@@ win_matrix
n=len(h);nt=len(D)
if n<2:raise ValueError('At least two methods required')
W=np.zeros((n,n))
for i in range(n):
    W[i]=np.mean((D[:,[i]]>D)+.5*(D[:,[i]]==D),axis=0)
mean=(W.sum(1)-.5)/(n-1);idx=np.argsort(-mean,kind='stable')
b=rowPair(f,a,n,.101,.567,.052)
labs=[h[j] for j in idx]
a.set(xlim=(.5,n+.5),ylim=(n+.5,.5),xticks=range(1,n+1),xticklabels=labs,yticks=range(1,n+1),yticklabels=labs)
a.tick_params(length=0,pad=6,labelsize=9.45)
a.grid(False)
b.set_xlim(0,1.35);b.set_xticks([0,.5,1]);rowFrame(b,None,n,False);b.axvline(.5,ls='--',color='#4c5966',lw=.95,zorder=2)
for i,j in enumerate(idx,1):
    for k,l in enumerate(idx,1):
        if j==l:continue
        v=W[j,l];col=tint(P[int(v<.5)],.96-1.17*abs(v-.5))
        a.add_patch(Rectangle((k-.49,i-.49),.98,.98,ec='white',fc=col,lw=.9))
        centerLabel(a,k,i,f'{v*100:.0f}',9.6)
    c=P[int(mean[j]<.5)]
    b.barh(i,mean[j],height=.57,ec=c,fc=tint(c,.23),lw=.8)
    centerLabel(b,1.17,i,f'{mean[j]:.1%}',9.15,'center',True)
panelName(a,'Row wins against column (%)');panelName(b,'Mean win rate')
a.set_xlabel(f'{nt} tasks   /   each tie counts as half a win',fontsize=10)
b.set_xlabel('Win fraction',fontsize=10)
%%
n=numel(h);nt=size(D,1);assert(n>=2,'At least two methods required.');
W=zeros(n);
for i=1:n,W(i,:)=mean((D(:,i)>D)+.5*(D(:,i)==D),1);end
rates=(sum(W,2)-.5)/(n-1);[~,idx]=sort(rates,'descend');
b=rowPair(f,a,n,.101,.567,.052);labs=h(idx);
set(a,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:n,'XTickLabel',labs,'YTick',1:n,'YTickLabel',labs,'FontSize',9.45,'TickLabelInterpreter','none','TickLength',[0 0]);grid(a,'off');
xlim(b,[0 1.35]);xticks(b,[0 .5 1]);rowFrame(b,{},n,false);plot(b,[.5 .5],[.5 n+.5],'--','Color',[76 89 102]/255,'LineWidth',.95);
for i=1:n
    j=idx(i);
    for k=1:n
        l=idx(k);if j==l,continue;end
        v=W(j,l);col=tint(P(1+(v<.5),:),.96-1.17*abs(v-.5));
        rectangle(a,'Position',[k-.49 i-.49 .98 .98],'EdgeColor','w','FaceColor',col,'LineWidth',.9);
        centerLabel(a,k,i,sprintf('%.0f',v*100),9.6);
    end
    c=P(1+(rates(j)<.5),:);
    patch(b,[0 1 1 0]*rates(j),i+[-1 -1 1 1]*.285,tint(c,.23),'EdgeColor',c,'LineWidth',.8);
    centerLabel(b,1.17,i,sprintf('%.1f%%',rates(j)*100),9.15,'center',true);
end
panelName(a,'Row wins against column (%)');panelName(b,'Mean win rate');
xlabel(a,sprintf('%d tasks   /   each tie counts as half a win',nt),'FontSize',10);xlabel(b,'Win fraction','FontSize',10);
@@ task_delta
nt,n=D.shape
if n<2:raise ValueError('Use baseline column followed by candidate columns')
delta=(D[:,1:]-D[:,[0]]).T
avg=delta.mean(1)
idx=np.argsort(-avg,kind='stable');lim=max(np.max(np.abs(delta)),1e-8)
b=rowPair(f,a,n-1,.097,.593,.045)
labs=condNames(o['groups'],nt,'T')
a.set(xlim=(.5,nt+.5),ylim=(n-.5,.5),xticks=range(1,nt+1),xticklabels=labs,yticks=range(1,n),yticklabels=[h[i+1] for i in idx])
a.tick_params(length=0,pad=6,labelsize=9.45)
for i,j in enumerate(idx,1):
    for t,v in enumerate(delta[j],1):
        col=tint(P[int(v<0)],.965-.63*abs(v)/lim)
        a.add_patch(Rectangle((t-.495,i-.495),.99,.99,ec='white',fc=col,lw=1.2))
        centerLabel(a,t,i,f'{v:+.1f}',9.1)
signedBars(b,avg[idx],P)
panelName(a,'Task differences relative to '+h[0]);panelName(b,'Mean difference')
a.set_xlabel(deltaUnit(yl));b.set_xlabel(f'Across {nt} tasks')
%%
[nt,n]=size(D);assert(n>=2,'Use baseline column followed by candidate columns.');
delta=(D(:,2:end)-D(:,1))';avg=mean(delta,2);
[~,idx]=sort(avg,'descend');lim=max(max(abs(delta(:))),1e-8);b=rowPair(f,a,n-1,.097,.593,.045);
labs=condNames(o.groups,nt,'T');
set(a,'XLim',[.5 nt+.5],'YLim',[.5 n-.5],'YDir','reverse','XTick',1:nt,'XTickLabel',labs,'YTick',1:n-1,'YTickLabel',h(idx+1),'TickLabelInterpreter','none','TickLength',[0 0],'FontSize',9.45);
for i=1:n-1
    j=idx(i);
    for t=1:nt
        v=delta(j,t);col=tint(P(1+(v<0),:),.965-.63*abs(v)/lim);
        rectangle(a,'Position',[t-.495 i-.495 .99 .99],'EdgeColor','w','FaceColor',col,'LineWidth',1.2);
        centerLabel(a,t,i,sprintf('%+.1f',v),9.1);
    end
end
signedBars(b,avg(idx),P);panelName(a,['Task differences relative to ' h{1}]);panelName(b,'Mean difference');
xlabel(a,deltaUnit(yl));xlabel(b,sprintf('Across %d tasks',nt));
