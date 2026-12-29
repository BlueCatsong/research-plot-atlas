@@ regression residual_model
x,y=D[:,:2].T;n=len(x)
if n<4 or np.ptp(x)<=0 or np.ptp(y)<=0:raise ValueError('Use at least four varying pairs')
fit,e,lev,sigma,q,pred,se=regressFit(x,y)
rmse=np.sqrt(np.mean(e**2));rsq=1-np.dot(e,e)/np.sum((y-y.mean())**2)
side=KEY=='regression'
if side:
    a.set_position([.094,.155,.431,.711]);b=f.add_axes([.644,.155,.325,.711])
    delta=tcrit(n-1)*sigma*se
    a.fill_between(q,pred-delta,pred+delta,color=tint(P[1],.71),lw=0,zorder=1)
    a.scatter(x,y,s=18,fc=tint(P[0],.44),ec=tint(P[0],-.08),lw=.42,zorder=2)
    a.plot(q,pred,c=P[1],lw=1.8,zorder=3)
    axes_label(a,xl,yl)
    a.set_xlim(spanPad(x,.05))
    panelName(a,f'OLS and 95% mean CI    /    R² = {rsq:.3f}')
else:
    a.set_position([.103,.16,.582,.706]);b=f.add_axes([.723,.16,.243,.706])
u=b if side else a
u.scatter(fit,e,s=19,fc=tint(P[0],.38),ec=tint(P[0],-.16),lw=.5,zorder=2)
u.axhline(0,c='#202530',lw=1.2,ls='--')
bound=max(1e-10,max(abs(e)))*1.07
u.set_ylim(-bound,bound)
axes_label(u,'Fitted '+yl,'Residual')
panelName(u,f'RMSE = {rmse:.3g}    /    n = {n}')
if not side:
    bins=np.linspace(-bound,bound,18)
    b.hist(e,bins=bins,orientation='horizontal',color=tint(P[1],.39),ec='white',lw=1)
    b.set(ylim=(-bound,bound),yticks=[])
    b.axhline(0,c='#202530',ls='--',lw=1)
    b.set_xlabel('Count')
    panelName(b,'Residuals')
%%
x=D(:,1);y=D(:,2);n=numel(x);
assert(n>=4 && max(x)>min(x) && max(y)>min(y),'Use at least four varying pairs.');
[fit,e,lev,sigma,q,pred,se]=regressFit(x,y);
rmse=sqrt(mean(e.^2));rsq=1-sum(e.^2)/sum((y-mean(y)).^2);
side=strcmp(key,'regression');
if side
    a.Position=[.094 .155 .431 .711];b=axes('Parent',f,'Position',[.644 .155 .325 .711]);hold(b,'on');
    delta=tcrit(n-1)*sigma*se;
    patch(a,[q;flipud(q)],[pred-delta;flipud(pred+delta)],tint(P(2,:),.71),'EdgeColor','none');
    scatter(a,x,y,18,'MarkerFaceColor',tint(P(1,:),.44),'MarkerEdgeColor',tint(P(1,:),-.08),'LineWidth',.42);
    plot(a,q,pred,'Color',P(2,:),'LineWidth',1.8);labelAxes(a,xl,yl);xlim(a,spanPad(x,.05));
    panelName(a,sprintf('OLS and 95%% mean CI    /    R² = %.3f',rsq));u=b;
else
    a.Position=[.103 .16 .582 .706];b=axes('Parent',f,'Position',[.723 .16 .243 .706]);hold(b,'on');u=a;
end
scatter(u,fit,e,19,'MarkerFaceColor',tint(P(1,:),.38),'MarkerEdgeColor',tint(P(1,:),-.16),'LineWidth',.5);
bound=max(1e-10,max(abs(e)))*1.07;xlim(u,spanPad(fit));ylim(u,[-bound bound]);
plot(u,xlim(u),[0 0],'--','Color',[.12 .15 .19],'LineWidth',1.2);
labelAxes(u,['Fitted ' yl],'Residual');panelName(u,sprintf('RMSE = %.3g    /    n = %d',rmse,n));
if ~side
    bins=linspace(-bound,bound,18);counts=histcounts(e,bins);
    barh(b,(bins(1:end-1)+bins(2:end))/2,counts,.97,'FaceColor',tint(P(2,:),.39),'EdgeColor','w','LineWidth',1);
    ylim(b,[-bound bound]);yticks(b,[]);xlim(b,[0 max(counts)*1.1]);
    plot(b,xlim(b),[0 0],'--','Color',[.12 .15 .19],'LineWidth',1);
    xlabel(b,'Count');panelName(b,'Residuals');
end
@@ binned_scatter
x,y=D[:,:2].T
if len(x)<20:raise ValueError('Use at least 20 observations')
bins=np.array_split(np.argsort(x,kind='stable'),10)
a.set_position([.094,.159,.455,.696]);b=f.add_axes([.636,.159,.327,.696])
a.scatter(x,y,s=13,fc=tint(P[0],.57),ec=tint(P[0],.08),lw=.38,zorder=2)
v=np.array([y[ix].mean() for ix in bins]);q=np.array([x[ix].mean() for ix in bins])
se=np.array([intervalWidth(y[ix,None])[0] for ix in bins])
a.errorbar(q,v,yerr=se,fmt='o-',ms=5.8,capsize=4.8,c=P[1],lw=1.82,ecolor=tint(P[1],-.15),zorder=4)
axes_label(a,xl,yl);panelName(a,f'Bin means and 95% CI   /   n = {len(x)}')
b.set_xlim(spanPad(y,.09));rowFrame(b,[str(j) for j in range(1,11)],10)
for i,ix in enumerate(bins,1):
    z=y[ix];lo,med,hi=np.percentile(z,[25,50,75])
    b.plot([min(z),max(z)],[i,i],lw=.86,c=tint(P[0],.16))
    b.barh(i,hi-lo,left=lo,height=.49,fc=tint(P[0],.44),ec=tint(P[0],-.12),lw=.9)
    b.plot([med]*2,[i-.245,i+.245],lw=1.65,color='#161e23')
b.set_xlabel(yl);b.set_ylabel('Bin by increasing '+xl,fontsize=9.4);panelName(b,'Range, median and IQR')
%%
x=D(:,1);y=D(:,2);n=numel(x);assert(n>=20,'Use at least 20 observations.');
[~,order]=sort(x);lens=floor(n/10)+((1:10)<=mod(n,10));bounds=[0 cumsum(lens)];
a.Position=[.094 .159 .455 .696];b=axes('Parent',f,'Position',[.636 .159 .327 .696]);hold(b,'on');
scatter(a,x,y,13,'MarkerFaceColor',tint(P(1,:),.57),'MarkerEdgeColor',tint(P(1,:),.08),'LineWidth',.38);
xlim(b,spanPad(y,.09));rowFrame(b,cellstr(string(1:10)),10);q=zeros(1,10);v=q;se=q;
for i=1:10
    ix=order(bounds(i)+1:bounds(i+1));z=y(ix);q(i)=mean(x(ix));v(i)=mean(z);se(i)=intervalWidth(z);
    st=sampleQuant(z,[.25 .5 .75]);
    plot(b,[min(z) max(z)],[i i],'LineWidth',.86,'Color',tint(P(1,:),.16));
    patch(b,st([1 3 3 1]),i+[-1 -1 1 1]*.245,tint(P(1,:),.44),'EdgeColor',tint(P(1,:),-.12),'LineWidth',.9);
    plot(b,[st(2) st(2)],i+[-1 1]*.245,'LineWidth',1.65,'Color',[.09 .12 .14]);
end
errorbar(a,q,v,se,'o-','MarkerSize',5.8,'CapSize',9,'Color',P(2,:),'MarkerFaceColor',P(2,:),'LineWidth',1.62);
labelAxes(a,xl,yl);xlim(a,spanPad(x,.05));ylim(a,spanPad([y;v'+se';v'-se'],.07));
panelName(a,sprintf('Bin means and 95%% CI   /   n = %d',n));
xlabel(b,yl);ylabel(b,['Bin by increasing ' xl],'FontSize',9.4);panelName(b,'Range, median and IQR');
