@@ paired
if D.shape[1]!=2:raise ValueError('Use matched observations in two columns')
change=D[:,1]-D[:,0];n=len(D)
a.set_position([.092,.16,.455,.715]);b=f.add_axes([.66,.16,.311,.715])
a.set(xticks=[1,2],xticklabels=h,xlim=(.56,2.44),ylim=spanPad(D,.086))
a.grid(axis='y',lw=.55)
for left,right in D:
    c=P[int(right<left)]
    a.plot([1,2],[left,right],lw=1.13,color=tint(c,.60),zorder=1)
for j,v in enumerate(D.T):
    a.scatter(np.full(n,j+1),v,s=23,ec='white',fc=P[j],lw=.63,zorder=3)
    bins=np.linspace(D.min(),D.max() if np.ptp(D)>0 else D.max()+1,10)
    cnt,edge=np.histogram(v,bins)
    a.barh((edge[1:]+edge[:-1])*.5,cnt/max(cnt)*.32*(j*2-1),height=.9*np.diff(edge),left=j+1+.06*(j*2-1),fc=tint(P[j],.53),ec='none')
a.plot([1,2],D.mean(0),'-D',color='#141f2c',lw=2.25,ms=6.35,zorder=4)
v=change.mean()
b.axhline(0,c='#606c79',lw=1.15,ls='--')
b.scatter(1+swarm(change,.27),change,s=33,ec='white',fc=np.where(change[:,None]<0,P[1],P[0]),lw=.6,zorder=3)
q=np.quantile(change,[.25,.5,.75])
b.plot([1.58,1.58],q[[0,2]],color=tint(P[0],.55),lw=12,solid_capstyle='butt')
b.plot([1.48,1.68],[q[1]]*2,c='k',lw=1.4)
b.plot(1.58,v,'D',mfc='white',mec='k',ms=6.5,zorder=5)
b.set(xlim=(.53,1.94),ylim=spanPad(np.r_[change,0],.115),xticks=[1,1.58],xticklabels=[f'n = {n}','IQR'])
a.set_ylabel(yl);b.set_ylabel('Change in '+yl,fontsize=10)
panelName(a,'Paired observations and means')
panelName(b,f'Mean change   {v:+.3g}')
%%
assert(size(D,2)==2,'Use matched observations in two columns.');
change=D(:,2)-D(:,1);n=size(D,1);
a.Position=[.092 .16 .455 .715];b=axes('Parent',f,'Position',[.66 .16 .311 .715]);hold(b,'on');
set(a,'XTick',[1 2],'XTickLabel',h,'TickLabelInterpreter','none','XLim',[.56 2.44],'YLim',spanPad(D,.086),'YGrid','on','GridColor',[.84 .88 .92]);
for i=1:n
    c=P(1+(change(i)<0),:);
    plot(a,[1 2],D(i,:),'LineWidth',1.13,'Color',tint(c,.6));
end
for j=1:2
    v=D(:,j);scatter(a,j*ones(n,1),v,23,'MarkerEdgeColor','w','MarkerFaceColor',P(j,:),'LineWidth',.63);
    hi=max(D(:));if hi==min(D(:)),hi=hi+1;end
    edges=linspace(min(D(:)),hi,10);cnt=histcounts(v,edges);sg=2*j-3;
    for k=1:numel(cnt)
        xv=j+.06*sg+[0 1 1 0]*cnt(k)/max(cnt)*.32*sg;
        yv=edges(k)+[.05 .05 .95 .95]*(edges(k+1)-edges(k));
        patch(a,xv,yv,tint(P(j,:),.53),'EdgeColor','none');
    end
end
plot(a,[1 2],mean(D,1),'-d','Color',[.08 .12 .17],'MarkerFaceColor',[.08 .12 .17],'LineWidth',2.25,'MarkerSize',6.35);
v=mean(change);
plot(b,[.53 1.94],[0 0],'--','Color',[.38 .42 .47],'LineWidth',1.15);
scatter(b,1+swarm(change,.27),change,33,P(1+(change<0),:),'filled','MarkerEdgeColor','w','LineWidth',.6);
q=sampleQuant(change,[.25 .5 .75]);plot(b,[1.58 1.58],q([1 3]),'Color',tint(P(1,:),.55),'LineWidth',12);
plot(b,[1.48 1.68],[q(2) q(2)],'k-','LineWidth',1.4);
plot(b,1.58,v,'d','MarkerFaceColor','w','MarkerEdgeColor','k','MarkerSize',6.5);
set(b,'XLim',[.53 1.94],'YLim',spanPad([change;0],.115),'XTick',[1 1.58],'XTickLabel',{sprintf('n = %d',n),'IQR'});
ylabel(a,yl);ylabel(b,['Change in ' yl],'FontSize',10);
panelName(a,'Paired observations and means');panelName(b,sprintf('Mean change   %+.3g',v));
@@ qq normal_pp
z=np.sort(D[:,0]);n=len(z);p=(np.arange(n)+.5)/n
if n<3 or np.ptp(z)<=0:raise ValueError("Use a nonconstant sample")
if KEY=='qq':
    x=stats.norm.ppf(p);v=z;b1,b0=np.polyfit(x,z,1);fit=b0+b1*x
    xlabel='Standard normal quantile';ylabel=yl;tag='Quantile'
else:
    x=stats.norm.cdf((z-z.mean())/z.std(ddof=1));v=p;fit=x
    xlabel='Fitted normal probability';ylabel='Empirical probability';tag='Probability'
a.set_position([.09,.177,.375,.694]);b=f.add_axes([.596,.177,.373,.694])
res=v-fit;cols=np.where((res<0)[:,None],P[1],P[0])
a.plot(x,fit,color='#4e5d69',ls='--',lw=1.5)
a.scatter(x,v,s=26,fc=cols,ec='white',lw=.6,zorder=3)
b.axhline(0,lw=.9,c='#596573')
b.vlines(x,0,res,colors=cols,lw=1.04)
b.scatter(x,res,s=17,fc=cols,ec='white',lw=.35,zorder=4)
for ax in (a,b):
    ax.set_xlabel(xlabel,fontsize=10);ax.set_xlim(spanPad(x,.04));ax.grid(axis='y',lw=.45)
a.set_ylabel(ylabel,fontsize=10);b.set_ylabel('Observed minus fitted',fontsize=10)
panelName(a,tag+' comparison');panelName(b,'Pointwise departures')
%%
z=sort(D(:,1));n=numel(z);p=((1:n)'-.5)/n;assert(n>=3 && max(z)>min(z),'Use a nonconstant sample.');
if strcmp(key,'qq')
    x=sqrt(2)*erfinv(2*p-1);v=z;fit=polyval(polyfit(x,z,1),x);
    xlabel0='Standard normal quantile';ylabel0=yl;tag='Quantile';
else
    x=.5*erfc(-(z-mean(z))/std(z)/sqrt(2));v=p;fit=x;
    xlabel0='Fitted normal probability';ylabel0='Empirical probability';tag='Probability';
end
a.Position=[.09 .177 .375 .694];b=axes('Parent',f,'Position',[.596 .177 .373 .694]);hold(b,'on');
res=v-fit;cols=P(1+(res<0),:);
plot(a,x,fit,'--','Color',[.305 .365 .412],'LineWidth',1.5);
scatter(a,x,v,26,cols,'filled','MarkerEdgeColor','w','LineWidth',.6);
plot(b,spanPad(x,.04),[0 0],'-','Color',[.35 .395 .45],'LineWidth',.9);
for j=1:n,plot(b,[x(j) x(j)],[0 res(j)],'Color',cols(j,:),'LineWidth',1.04);end
scatter(b,x,res,17,cols,'filled','MarkerEdgeColor','w','LineWidth',.35);
for ax=[a b],xlabel(ax,xlabel0,'FontSize',10);xlim(ax,spanPad(x,.04));set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
ylabel(a,ylabel0,'FontSize',10);ylabel(b,'Observed minus fitted','FontSize',10);
panelName(a,[tag ' comparison']);panelName(b,'Pointwise departures');
@@ bland_altman
x=D.mean(1);d=D[:,1]-D[:,0];mu=d.mean();sd=d.std(ddof=1)
a.set_position([.106,.16,.579,.702]);b=f.add_axes([.773,.16,.194,.702])
lims=[mu,mu-1.96*sd,mu+1.96*sd];bound=spanPad(np.r_[d,lims],.107)
a.set(ylim=bound,xlim=spanPad(x,.075));b.set(ylim=bound,yticks=[])
a.axhspan(lims[1],lims[2],color=tint(P[0],.939),ec='none')
a.scatter(x,d,s=37,fc=P[0],ec='white',lw=.65,zorder=4)
b.hist(d,bins=np.linspace(*bound,12),orientation='horizontal',color=tint(P[0],.38),ec='white',lw=1)
for j,v in enumerate(lims):
    for ax in [a,b]:ax.axhline(v,color=P[1] if not j else '#667988',ls='-' if not j else '--',lw=1.45 if not j else 1.05)
    if sd>0 or not j:a.text(1.015,v,f'{v:+.2f}',transform=a.get_yaxis_transform(),ha='left',va='center',fontsize=9.4)
panelName(a,'Bias and limits of agreement   /   mean ± 1.96 SD')
panelName(b,'Differences')
a.set_xlabel('Pair mean   /   '+yl);a.set_ylabel(h[1]+' minus '+h[0])
b.set_xlabel('Count');b.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=4))
%%
x=mean(D,2);d=D(:,2)-D(:,1);mu=mean(d);sd=std(d);
a.Position=[.106 .16 .579 .702];b=axes('Parent',f,'Position',[.773 .16 .194 .702]);hold(b,'on');
lims=[mu mu-1.96*sd mu+1.96*sd];bound=spanPad([d;lims'],.107);xx=spanPad(x,.075);
set(a,'YLim',bound,'XLim',xx);set(b,'YLim',bound,'YTick',[]);
patch(a,xx([1 2 2 1]),lims([2 2 3 3]),tint(P(1,:),.939),'EdgeColor','none');
histogram(b,d,linspace(bound(1),bound(2),12),'Orientation','horizontal','FaceColor',tint(P(1,:),.38),'FaceAlpha',1,'EdgeColor','w','LineWidth',1);
for j=1:3
    v=lims(j);c=[.4 .475 .533];ls='--';lw=1.05;
    if j==1,c=P(2,:);ls='-';lw=1.45;end
    for ax=[a b],plot(ax,xlim(ax),[v v],'Color',c,'LineStyle',ls,'LineWidth',lw);end
    if sd>0 || j==1,centerLabel(a,xx(2)+.015*diff(xx),v,sprintf('%+.2f',v),9.4,'left');end
end
scatter(a,x,d,37,'MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.65);
panelName(a,'Bias and limits of agreement   /   mean ± 1.96 SD');panelName(b,'Differences');
xlabel(a,['Pair mean   /   ' yl]);ylabel(a,[h{2} ' minus ' h{1}]);xlabel(b,'Count');
@@ parity
x,y=D.T;res=y-x;bound=spanPad(D,.055)
a.set_position([.089,.176,.373,.70]);b=f.add_axes([.59,.176,.378,.70])
a.set(xlim=bound,ylim=bound)
a.plot(bound,bound,color=P[1],lw=1.4,ls='--')
a.scatter(x,y,c=[P[0]],s=24,alpha=.81,ec='white',lw=.58,zorder=3)
b.axhline(0,lw=.95,c='#53616e')
b.axhline(np.mean(res),ls='--',lw=1.5,c=P[1])
b.scatter(x,res,c=[P[0]],s=24,alpha=.81,ec='white',lw=.58,zorder=3)
b.set_xlim(bound)
axes_label(a,xl,yl);axes_label(b,xl,'Prediction minus observation')
panelName(a,f'Identity line   /   n = {len(x)}')
panelName(b,f'MAE {np.mean(abs(res)):.3g}     RMSE {np.sqrt(np.mean(res**2)):.3g}')
%%
x=D(:,1);y=D(:,2);res=y-x;bound=spanPad(D,.055);
a.Position=[.089 .176 .373 .70];b=axes('Parent',f,'Position',[.59 .176 .378 .70]);hold(b,'on');
set(a,'XLim',bound,'YLim',bound);
plot(a,bound,bound,'--','Color',P(2,:),'LineWidth',1.4);
scatter(a,x,y,24,'MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.58,'MarkerFaceAlpha',.81);
plot(b,bound,[0 0],'-','LineWidth',.95,'Color',[.32 .38 .43]);
plot(b,bound,mean(res)*[1 1],'--','LineWidth',1.5,'Color',P(2,:));
scatter(b,x,res,24,'MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.58,'MarkerFaceAlpha',.81);
xlim(b,bound);labelAxes(a,xl,yl);labelAxes(b,xl,'Prediction minus observation');
panelName(a,sprintf('Identity line   /   n = %d',numel(x)));
panelName(b,sprintf('MAE %.3g     RMSE %.3g',mean(abs(res)),sqrt(mean(res.^2))));
