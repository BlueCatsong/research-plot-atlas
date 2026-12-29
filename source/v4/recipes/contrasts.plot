@@ lollipop
mu=D.mean(0);sd=D.std(0,ddof=1);n=len(mu);ref=mu.mean()
idx=np.argsort(-mu,kind='stable')
b=rowPair(f,a,n,.111,.543,.05)
a.set_xlim(spanPad(D,.125))
rowFrame(a,[h[j] for j in idx],n)
a.axvline(ref,color='#434d57',lw=1.1,ls=(0,(4,2)))
b.set(xlim=(0,1),xticks=[])
rowFrame(b,None,n)
scale=max(.00001,max(sd))
for i,j in enumerate(idx,1):
    c=P[int(mu[j]<ref)]
    a.plot([ref,mu[j]],[i-.11]*2,'-',color=tint(c,.13),lw=2.8,solid_capstyle='round')
    a.plot(mu[j],i-.11,'o',ms=9,mfc=c,mec='white',mew=.95,zorder=5)
    a.scatter(D[:,j],i+.19+swarm(D[:,j],.108),s=12,fc=tint(c,.57),ec=tint(c,-.06),lw=.45,zorder=4)
    centerLabel(b,.155,i,f'{mu[j]:.2f}',9.7,'center',True)
    b.barh(i,.38*sd[j]/scale,left=.345,height=.35,ec=tint(c,.13),fc=tint(c,.52),lw=.75,zorder=3)
    centerLabel(b,.87,i,f'{sd[j]:.2f}',9.45)
b.axvline(.295,lw=.65,color='#b9c4ce')
panelName(a,f'Means and trials   /   overall mean {ref:.2f}')
panelName(b,'Mean                 SD')
a.set_xlabel(yl);b.set_xlabel(f'{len(D)} trials per method')
%%
mu=mean(D,1);sd=std(D,0,1);n=numel(mu);ref=mean(mu);
[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.111,.543,.05);
xlim(a,spanPad(D,.125));rowFrame(a,h(idx),n);
plot(a,[ref ref],[.5 n+.5],'--','Color',[.26 .30 .34],'LineWidth',1.1);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);scale=max(.00001,max(sd));
for i=1:n
    j=idx(i);c=P(1+(mu(j)<ref),:);
    plot(a,[ref mu(j)],[i i]-.11,'-','Color',tint(c,.13),'LineWidth',2.8);
    plot(a,mu(j),i-.11,'o','MarkerSize',9,'MarkerFaceColor',c,'MarkerEdgeColor','w','LineWidth',.95);
    scatter(a,D(:,j),i+.19+swarm(D(:,j),.108),13,'MarkerFaceColor',tint(c,.57),'MarkerEdgeColor',tint(c,-.06),'LineWidth',.45);
    centerLabel(b,.155,i,sprintf('%.2f',mu(j)),9.7,'center',true);
    patch(b,.345+[0 1 1 0]*.38*sd(j)/scale,i+[-1 -1 1 1]*.175,tint(c,.52),'EdgeColor',tint(c,.13),'LineWidth',.75);
    centerLabel(b,.87,i,sprintf('%.2f',sd(j)),9.45);
end
plot(b,[.295 .295],[.5 n+.5],'-','LineWidth',.65,'Color',[.72 .77 .81]);
panelName(a,sprintf('Means and trials   /   overall mean %.2f',ref));panelName(b,'Mean                 SD');
xlabel(a,yl);xlabel(b,sprintf('%d trials per method',size(D,1)));
@@ dumbbell
if D.shape[0]!=2:raise ValueError("Two rows required")
groups=twoNames(o['groups'])
n=len(h);d=D[1]-D[0];idx=np.argsort(-d,kind='stable')
b=rowPair(f,a,n,.109,.51,.043)
lim=spanPad(D,.195);a.set_xlim(lim);rowFrame(a,[h[j] for j in idx],n)
for i,j in enumerate(idx,1):
    a.plot(D[:,j],[i,i],color='#87949f',lw=2.35,solid_capstyle='round',zorder=2)
    handles=[]
    for k in range(2):
        offset=(2*k-1)*.108 if abs(d[j])<.032*np.ptp(lim) else 0
        handles.append(a.plot(D[k,j],i+offset,['o','D'][k],mfc='white' if not k else P[0],mec=P[1-k],ms=7.25 if not k else 6.6,mew=1.65,zorder=4)[0])
        side=1 if (k==1)==(d[j]>=0) else -1
        centerLabel(a,D[k,j]+side*.028*np.ptp(lim),i,f'{D[k,j]:.1f}',9,'left' if side>0 else 'right')
doubleLegend(a,handles,groups)
signedBars(b,d[idx],P)
panelName(b,groups[1]+' minus '+groups[0])
a.set_xlabel(yl);b.set_xlabel(deltaUnit(yl),fontsize=10)
%%
assert(size(D,1)==2,'Two rows required.');groups=twoNames(o.groups);
n=numel(h);d=D(2,:)-D(1,:);[~,idx]=sort(d,'descend');
b=rowPair(f,a,n,.109,.51,.043);lim=spanPad(D,.195);
xlim(a,lim);rowFrame(a,h(idx),n);
for i=1:n
    j=idx(i);
    plot(a,D(:,j),[i i],'-','Color',[.53 .58 .62],'LineWidth',2.35);
    handles=gobjects(1,2);mk={'o','d'};
    for k=1:2
        offset=0;if abs(d(j))<.032*diff(lim),offset=(2*k-3)*.108;end
        face=[1 1 1];if k==2,face=P(1,:);end
        handles(k)=plot(a,D(k,j),i+offset,mk{k},'MarkerFaceColor',face,'MarkerEdgeColor',P(3-k,:),'MarkerSize',7.25,'LineWidth',1.65);
        side=1;ha='left';if (k==2)~=(d(j)>=0),side=-1;ha='right';end
        centerLabel(a,D(k,j)+side*.028*diff(lim),i,sprintf('%.1f',D(k,j)),9,ha);
    end
end
doubleLegend(a,handles,groups);signedBars(b,d(idx),P);
panelName(b,[groups{2} ' minus ' groups{1}]);xlabel(a,yl);xlabel(b,deltaUnit(yl),'FontSize',10);
@@ diverging_bar
ref=o['reference']
if ref is None:
    if source is not None:raise ValueError('Set reference to the target in your measurement units')
    ref=85.
mu=D.mean(0);n=len(h);diff=mu-ref;err=intervalWidth(D)
idx=np.argsort(-diff,kind='stable');b=rowPair(f,a,n,.108,.52,.047)
lim=max(np.max(np.abs(diff)+err),1e-6)
a.set_xlim(-lim*1.29,lim*1.29)
rowFrame(a,[h[j] for j in idx],n);a.axvline(0,color='#263040',lw=1.1)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,j in enumerate(idx,1):
    c=P[int(diff[j]<0)];v=diff[j];right=v>=0
    a.barh(i,v,height=.53,ec=c,fc=tint(c,.28),lw=.9)
    a.errorbar(v,i,xerr=err[j],fmt='o',color='#172536',lw=1.25,capsize=3,ms=4.25,zorder=4)
    centerLabel(a,v+(1 if right else -1)*(err[j]+.055*lim),i,f'{v:+.1f}',9,'left' if right else 'right',True)
    hit=np.sum(D[:,j]>=ref);prop=hit/len(D)
    b.barh(i,.49,.4,left=.045,fc='#dfe4e9')
    b.barh(i,.49*prop,.4,left=.045,fc=c)
    centerLabel(b,.678,i,f'{hit}/{len(D)}',9)
    centerLabel(b,.895,i,f'{prop:.0%}',9.3,'center',True)
panelName(a,f'Mean minus target {ref:g}   /   95% CI')
panelName(b,'At or above target')
a.set_xlabel(deltaUnit(yl))
b.set_xlabel(yl)
%%
ref=o.reference;
if isempty(ref)
    assert(isempty(source),'Set reference to the target in your measurement units.');ref=85;
end
mu=mean(D,1);n=numel(h);delta=mu-ref;err=intervalWidth(D);[~,idx]=sort(delta,'descend');
b=rowPair(f,a,n,.108,.52,.047);lim=max(max(abs(delta)+err),1e-6);
xlim(a,[-lim lim]*1.29);rowFrame(a,h(idx),n);plot(a,[0 0],[.5 n+.5],'-','Color',[.15 .19 .25],'LineWidth',1.1);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);c=P(1+(delta(j)<0),:);v=delta(j);
    patch(a,[0 v v 0],i+[-1 -1 1 1]*.265,tint(c,.28),'EdgeColor',c,'LineWidth',.9);
    errorbar(a,v,i,err(j),'horizontal','o','Color',[.09 .14 .21],'MarkerFaceColor',[.09 .14 .21],'LineWidth',1.25,'CapSize',6,'MarkerSize',4.25);
    sg=1;ha='left';if v<0,sg=-1;ha='right';end
    centerLabel(a,v+sg*(err(j)+.055*lim),i,sprintf('%+.1f',v),9,ha,true);
    hit=sum(D(:,j)>=ref);prop=hit/size(D,1);yy=i+[-1 -1 1 1]*.2;
    patch(b,.045+[0 1 1 0]*.49,yy,[.875 .895 .915],'EdgeColor','none');
    patch(b,.045+[0 1 1 0]*.49*prop,yy,c,'EdgeColor','none');
    centerLabel(b,.678,i,sprintf('%d/%d',hit,size(D,1)),9);
    centerLabel(b,.895,i,sprintf('%.0f%%',100*prop),9.3,'center',true);
end
panelName(a,sprintf('Mean minus target %g   /   95%% CI',ref));panelName(b,'At or above target');
xlabel(a,deltaUnit(yl));xlabel(b,yl);
@@ dot_interval
mu=D.mean(0);n=len(h);err=intervalWidth(D)
idx=np.argsort(-mu,kind='stable');b=rowPair(f,a,n,.109,.504,.042)
a.set_xlim(spanPad(np.r_[D.ravel(),mu-err,mu+err],.084));rowFrame(a,[h[j] for j in idx],n)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,j in enumerate(idx,1):
    c=P[0]
    v=mu[j]
    a.scatter(D[:,j],i+swarm(D[:,j],.255),s=15,lw=.6,ec=tint(c,.31),fc=tint(c,.77),zorder=2)
    a.errorbar(v,i,xerr=err[j],fmt='s',color=tint(c,-.21),ms=6.2,mfc=c,mew=1.35,capsize=4,lw=2,zorder=4)
    centerLabel(b,.155,i,f'{v:.2f}',10,'center',True)
    centerLabel(b,.595,i,f'[{v-err[j]:.2f},  {v+err[j]:.2f}]',9.65)
    centerLabel(b,.922,i,str(len(D)),9.65)
for x0 in [.305,.847]:b.axvline(x0,lw=.65,color='#b9c4ce')
panelName(a,'Individual trials and mean estimates')
panelName(b,'Mean            95% CI             n')
a.set_xlabel(yl);b.set_xlabel('Two-sided t intervals',fontsize=10)
%%
mu=mean(D,1);n=numel(h);err=intervalWidth(D);[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.109,.504,.042);
xlim(a,spanPad([D(:)' mu-err mu+err],.084));rowFrame(a,h(idx),n);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);c=P(1,:);v=mu(j);
    scatter(a,D(:,j),i+swarm(D(:,j),.255),15,'MarkerFaceColor',tint(c,.77),'MarkerEdgeColor',tint(c,.31),'LineWidth',.6);
    errorbar(a,v,i,err(j),'horizontal','s','Color',tint(c,-.21),'MarkerSize',6.2,'MarkerFaceColor',c,'CapSize',8,'LineWidth',1.7);
    centerLabel(b,.155,i,sprintf('%.2f',v),10,'center',true);
    centerLabel(b,.595,i,sprintf('[%.2f,  %.2f]',v-err(j),v+err(j)),9.65);
    centerLabel(b,.922,i,sprintf('%d',size(D,1)),9.65);
end
for xt=[.305 .847],plot(b,[xt xt],[.5 n+.5],'-','LineWidth',.65,'Color',[.72 .77 .81]);end
panelName(a,'Individual trials and mean estimates');panelName(b,'Mean            95% CI             n');
xlabel(a,yl);xlabel(b,'Two-sided t intervals','FontSize',10);
