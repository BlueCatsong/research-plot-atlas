@@ qq normal_pp
z=np.sort(D[:,0]);n=len(z);p=(np.arange(n)+.5)/n
if KEY=='qq':
    q=stats.norm.ppf(p);b1,b0=np.polyfit(q,z,1)
    a.scatter(q,z,c=[P[0]],s=29,ec='white',lw=.5)
    a.plot(q,b0+b1*q,c=P[1],lw=1.65);axes_label(a,'Standard normal quantile','Sample quantile (ms)')
else:
    q=stats.norm.cdf((z-z.mean())/z.std(ddof=1))
    a.plot([0,1],[0,1],'--',c=grey,lw=1.4)
    a.scatter(q,p,c=[P[0]],s=27,ec='white',lw=.55)
    axes_label(a,'Fitted normal probability','Empirical probability');a.set_aspect('equal',adjustable='box')
%%
z=sort(D(:,1));n=numel(z);p=((1:n)'-.5)/n;
if strcmp(key,'qq')
    q=sqrt(2)*erfinv(2*p-1);coef=polyfit(q,z,1);
    scatter(a,q,z,32,P(1,:),'filled','MarkerEdgeColor','w');
    plot(a,q,polyval(coef,q),'Color',P(2,:),'LineWidth',1.65);
    labelAxes(a,'Standard normal quantile','Sample quantile (ms)');
else
    q=.5*(1+erf((z-mean(z))/(sqrt(2)*std(z))));
    plot(a,[0 1],[0 1],'--','Color',grey,'LineWidth',1.4);
    scatter(a,q,p,31,P(1,:),'filled','MarkerEdgeColor','w');
    labelAxes(a,'Fitted normal probability','Empirical probability');axis(a,'square');
end
@@ meta_forest funnel_precision
effect,se=D.T
if (se<=0).any():raise ValueError('SE must be positive')
w=1/se**2;avg=np.average(effect,weights=w);ci=1.96/np.sqrt(w.sum())
if KEY=='meta_forest':
    for i,z in enumerate(effect):
        horizontalCI(a,i+1,z-1.96*se[i],z,z+1.96*se[i],P[0],'s',np.sqrt(w[i]/w.max())*10+2.7)
    k0=len(effect)+1.4
    a.add_patch(Polygon([(avg-ci,k0),(avg,k0-.39),(avg+ci,k0),(avg,k0+.39)],fc=P[1],ec=P[1]))
    a.axvline(0,c=grey,ls=':',lw=1.1);a.axvline(avg,c=P[1],ls='--',lw=1.02)
    a.set_yticks([*range(1,len(effect)+1),k0],[f'S{i+1:02}' for i in range(len(effect))]+['Pooled'])
    a.set_ylim(k0+.7,.3);a.grid(False,axis='y')
    axes_label(a,'Effect estimate',None,f'Common effect   /   {avg:.2f}  [{avg-ci:.2f}, {avg+ci:.2f}]')
else:
    lim=se.max()*1.09
    a.fill_betweenx([0,lim],[avg,avg-1.96*lim],[avg,avg+1.96*lim],fc=tint(P[0],.87),ec=P[0],ls='--')
    a.axvline(avg,c=P[1],lw=1.3);a.scatter(effect,se,s=32,c=[P[0]],ec='white',alpha=.83,lw=.45)
    a.set_ylim(lim,0);axes_label(a,xl,yl,'Reference limits   /   pooled effect ± 1.96 SE')
%%
effect=D(:,1);se=D(:,2);assert(all(se>0),'SE must be positive');
w=1./se.^2;avg=sum(effect.*w)/sum(w);ci=1.96/sqrt(sum(w));
if strcmp(key,'meta_forest')
    for i=1:numel(effect)
        z=effect(i);horizontalCI(a,i,z-1.96*se(i),z,z+1.96*se(i),P(1,:),'s',sqrt(w(i)/max(w))*10+2.7);
    end
    k0=numel(effect)+1.4;
    patch(a,avg+[-ci 0 ci 0],k0+[0 -.39 0 .39],P(2,:),'EdgeColor',P(2,:));
    xline(a,0,':','Color',grey);xline(a,avg,'--','Color',P(2,:),'LineWidth',1);
    yticks(a,[1:numel(effect) k0]);yticklabels(a,[compose("S%02d",1:numel(effect)) "Pooled"]);
    ylim(a,[.3 k0+.7]);a.YDir='reverse';a.YGrid='off';
    labelAxes(a,'Effect estimate','',sprintf('Common effect   /   %.2f  [%.2f, %.2f]',avg,avg-ci,avg+ci));
else
    lim=max(se)*1.09;
    patch(a,avg+[0 -1.96*lim 1.96*lim],[0 lim lim],tint(P(1,:),.87),'EdgeColor',P(1,:),'LineStyle','--');
    xline(a,avg,'Color',P(2,:),'LineWidth',1.3);
    scatter(a,effect,se,33,P(1,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.83);
    ylim(a,[0 lim]);a.YDir='reverse';labelAxes(a,xl,yl,'Reference limits   /   pooled effect ± 1.96 SE');
end
@@ km_censored hazard_steps
groups=np.unique(D[:,2]);tmax=D[:,0].max()*1.04
riskT=np.linspace(0,np.floor(tmax),5)
if KEY=='km_censored':
    # Align the body columns with the time ticks above, keeping labels within the table.
    a.set_position([.03+.95*.16/1.22,.405,.95/1.22,.46])
    b=f.add_axes([.03,.045,.95,.208])
    b.set_xlim(-.16*tmax,1.06*tmax);b.set_ylim(.37,len(groups)+1.65);b.set_axis_off()
    b.axhline(len(groups)+.48,c='black',lw=.65)
    b.text(-.085*tmax,len(groups)+1,'At risk',ha='center',va='center',weight='bold',fontsize=9.3)
    for t in riskT:b.text(t,len(groups)+1,f'{t:g} h',ha='center',va='center',fontsize=9.1,weight='bold')
for i,g in enumerate(groups):
    z,event=D[D[:,2]==g,:2].T
    times=np.unique(z);at=np.array([(z>=t).sum() for t in times]);d=np.array([((z==t)&(event==1)).sum() for t in times])
    km=KEY=='km_censored'
    value=np.r_[1,np.cumprod(1-d/at)] if km else np.r_[0,np.cumsum(d/at)]
    xx,yy=stepCoords(np.r_[0,times],value)
    trace(a,xx,yy,i,f'G{int(g)}',False)
    if km:
        c=z[event==0]
        a.plot(c,value[np.searchsorted(times,c,side='right')],ls='none',marker='+',color=P[i],ms=6.4,mew=1.1)
        b.text(-.085*tmax,len(groups)-i,f'G{int(g)}',ha='center',va='center',color='black',weight='bold',fontsize=9.3)
        for t in riskT:b.text(t,len(groups)-i,str(sum(z>=t)),ha='center',va='center',color='black',fontsize=9.3)
a.set_xlim(0,tmax);a.set_ylim(bottom=0)
if KEY=='km_censored':a.set_ylim(0,1.04);a.set_xticks(riskT)
legend(a,3);axes_label(a,xl,'Survival probability' if KEY=='km_censored' else 'Cumulative hazard')
%%
groups=unique(D(:,3));tmax=max(D(:,1))*1.04;km=strcmp(key,'km_censored');riskT=linspace(0,floor(tmax),5);
if km
    a.Position=[.03+.95*.16/1.22 .405 .95/1.22 .46];
    % 在险人数各列与上方的时间轴刻度对齐，表名和组名在表格内。
    b=axes('Parent',f,'Position',[.03 .045 .95 .208]);hold(b,'on');xlim(b,[-.16 1.06]*tmax);ylim(b,[.37 numel(groups)+1.65]);axis(b,'off');
    plot(b,xlim(b),(numel(groups)+.48)*[1 1],'k-','LineWidth',.65);
    text(b,-.085*tmax,numel(groups)+1,'At risk','HorizontalAlignment','center','FontWeight','bold','FontSize',9);
    for t=riskT,text(b,t,numel(groups)+1,sprintf('%g h',t),'HorizontalAlignment','center','FontSize',9,'FontWeight','bold');end
end
L=gobjects(1,numel(groups));labs=cell(size(L));
for i=1:numel(groups)
    g=groups(i);z=D(D(:,3)==g,1);event=D(D(:,3)==g,2);
    times=unique(z);at=sum(z'>=times,2);d=sum(z'==times & event'==1,2);
    if km,value=[1;cumprod(1-d./at)];else,value=[0;cumsum(d./at)];end
    [xx,yy]=stepCoords([0;times],value);labs{i}=sprintf('G%d',g);
    L(i)=drawLine(a,xx,yy,i,labs{i},false);
    if km
        c=z(event==0);[~,loc]=ismember(c,times);
        plot(a,c,value(loc+1),'+','Color',P(i,:),'MarkerSize',6.4,'LineWidth',1.1);
        text(b,-.085*tmax,numel(groups)+1-i,labs{i},'HorizontalAlignment','center','Color','k','FontWeight','bold','FontSize',9);
        for t=riskT,text(b,t,numel(groups)+1-i,num2str(sum(z>=t)),'HorizontalAlignment','center','Color','k','FontSize',9);end
    end
end
xlim(a,[0 tmax]);topLegend(a,L,labs,3);
if km
    ylim(a,[0 1.04]);xticks(a,riskT);labelAxes(a,xl,'Survival probability');a.Position=[.03+.95*.16/1.22 .405 .95/1.22 .46];
else
    labelAxes(a,xl,'Cumulative hazard');
end
@@ bland_altman ba_trend
x=D.mean(1);diff=D[:,1]-D[:,0];mu=diff.mean();sd=diff.std(ddof=1)
a.scatter(x,diff,s=36,c=[P[0]],ec="white",alpha=.83,lw=.55,zorder=3)
for i,v in enumerate([mu,mu-1.96*sd,mu+1.96*sd]):
    a.axhline(v,lw=1.4,c=P[1] if i==0 else grey,ls='--' if i else '-')
    a.text(1.012,v,f'{v:+.2f}',transform=a.get_yaxis_transform(),va='center',fontsize=9.3)
if KEY=='ba_trend':
    xs=np.sort(x);a.plot(xs,np.polyval(np.polyfit(x,diff,1),xs),c=P[2],lw=2,ls='-.',label='Linear trend')
axes_label(a,'Mean of two measurements (ms)','After - before (ms)','Bias and agreement limits   /   mean ± 1.96 SD')
%%
x=mean(D,2);delta=D(:,2)-D(:,1);mu=mean(delta);sd=std(delta);
scatter(a,x,delta,39,P(1,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.83);
v=[mu mu-1.96*sd mu+1.96*sd];
for i=1:3
    c=grey;st='--';if i==1,c=P(2,:);st='-';end
    yline(a,v(i),st,sprintf('%+.2f',v(i)),'Color',c,'LineWidth',1.35,'LabelHorizontalAlignment','right');
end
if strcmp(key,'ba_trend')
    xs=sort(x);plot(a,xs,polyval(polyfit(x,delta,1),xs),'-.','LineWidth',2,'Color',P(3,:));
end
labelAxes(a,'Mean of two measurements (ms)','After - before (ms)','Bias and agreement limits   /   mean ± 1.96 SD');
@@ lorenz prob_superiority variance_profile
n,m=D.shape
if KEY=='lorenz':
    if D.min()<0 or (D.sum(0)<=0).any():raise ValueError("Nonnegative observations required")
    t=np.linspace(0,1,n+1);a.plot(t,t,ls='--',c=grey,lw=1)
    for i,z in enumerate(D.T):
        w=np.r_[0,np.cumsum(np.sort(z))]/z.sum()
        g=1-np.sum((w[1:]+w[:-1])/n)
        trace(a,t,w,i,h[i]+f'  /  G = {g:.3f}',False)
    legend(a,2);axes_label(a,'Cumulative sample fraction','Cumulative value share')
elif KEY=='prob_superiority':
    M=np.empty((m,m))
    for i,z in enumerate(D.T):
        for j,y in enumerate(D.T):
            e=z[:,None]-y[None,:]
            M[i,j]=(e>0).mean()+.5*(e==0).mean()
    displayHeat(f,a,M,div,'P(row > column) + 0.5 P(tie)',[0,1],'%.2f')
    tickText(a,h);tickText(a,h,True);axes_label(a,'Comparison group','Focal group')
else:
    a,b=panel(f,1,2)
    ix=np.arange(1,m+1)
    a.errorbar(ix,D.mean(0),yerr=D.std(0,ddof=1),c=P[0],fmt='o',ms=6,capsize=5,lw=1.7)
    b.bar(ix-.155,D.std(0,ddof=1),width=.30,color=P[0],label='SD')
    b.bar(ix+.155,np.median(abs(D-np.median(D,axis=0)),axis=0),width=.30,color=P[1],label='MAD')
    for ax in (a,b):tickText(ax,h);ax.set_xlim(.5,m+.5)
    axes_label(a,xl,yl,'a)  Mean ± SD');axes_label(b,xl,yl);legend(b)
%%
[n,m]=size(D);
if strcmp(key,'lorenz')
    assert(all(D>=0,'all') && all(sum(D,1)>0),'Nonnegative observations required.');
    t=linspace(0,1,n+1)';plot(a,t,t,'--','Color',grey,'LineWidth',1);
    L=gobjects(1,m);labs=cell(1,m);
    for i=1:m
        z=D(:,i);w=[0;cumsum(sort(z))]/sum(z);g=1-2*trapz(t,w);
        labs{i}=sprintf('%s  /  G = %.3f',h{i},g);L(i)=drawLine(a,t,w,i,labs{i},false);
    end
    topLegend(a,L,labs,2);labelAxes(a,'Cumulative sample fraction','Cumulative value share');
elseif strcmp(key,'prob_superiority')
    M=zeros(m);
    for i=1:m
        for j=1:m
            e=D(:,i)-D(:,j)';M(i,j)=mean(e>0,'all')+.5*mean(e==0,'all');
        end
    end
    displayHeat(a,M,div,'P(row > column) + 0.5 P(tie)',[0 1],'%.2f');
    tickText(a,h);tickText(a,h,true);labelAxes(a,'Comparison group','Focal group');
else
    aa=panels(f,1,2);a=aa(1);b=aa(2);ix=1:m;
    errorbar(a,ix,mean(D,1),std(D,0,1),'o','Color',P(1,:),'MarkerFaceColor',P(1,:),'CapSize',10);
    L(1)=bar(b,ix-.155,std(D,0,1),.3,'FaceColor',P(1,:),'EdgeColor','none');
    L(2)=bar(b,ix+.155,median(abs(D-median(D,1)),1),.3,'FaceColor',P(2,:),'EdgeColor','none');
    for ax=[a b],tickText(ax,h);xlim(ax,[.5 m+.5]);end
    labelAxes(a,xl,yl,'a)  Mean ± SD');labelAxes(b,xl,yl);topLegend(b,L,{'SD','MAD'});
end
@@ quantile_dots
n,m=D.shape
q=(np.arange(60)+.5)/60
cuts=np.linspace(D.min()-.02,D.max()+.02,32);centers=(cuts[:-1]+cuts[1:])/2
counts=np.array([np.histogram(np.quantile(z,q),bins=cuts)[0] for z in D.T])
d=.77/counts.max()
for i,row in enumerate(counts):
    for j,c in enumerate(row):
        if c:a.scatter(np.full(c,centers[j]),i+1+np.arange(c)*d,fc=[P[i]],s=18,edgecolors="white",lw=.45)
tickText(a,h,True);a.grid(False,axis='x');a.set_ylim(.77,m+1)
axes_label(a,yl,xl,'Equal-mass dots   /   1 point = 1/60 of a group')
%%
[n,m]=size(D);q=((1:60)-.5)/60;
cuts=linspace(min(D,[],'all')-.02,max(D,[],'all')+.02,32);centers=(cuts(1:end-1)+cuts(2:end))/2;
counts=zeros(m,numel(centers));
for i=1:m,counts(i,:)=histcounts(sampleQuant(D(:,i),q),cuts);end
d=.77/max(counts,[],'all');
for i=1:m
    for j=find(counts(i,:)>0)
        c=counts(i,j);scatter(a,centers(j)*ones(c,1),i+(0:c-1)*d,19,P(i,:),'filled','MarkerEdgeColor','w','LineWidth',.45);
    end
end
tickText(a,h,true);a.XGrid='off';ylim(a,[.77 m+1]);
labelAxes(a,yl,xl,'Equal-mass dots   /   1 point = 1/60 of a group');
@@ rad_box
f.clear();a=f.add_subplot(projection='polar');m=D.shape[1]
q=np.quantile(D,[.25,.5,.75],axis=0)
t=np.arange(m)*2*np.pi/m
a.set_theta_zero_location('N');a.set_theta_direction(-1)
a.bar(t,q[2]-q[0],bottom=q[0],width=.38,color=P[0],alpha=.68,ec=P[0],lw=1.1)
a.plot(np.r_[t,2*np.pi],np.r_[q[1],q[1,0]],c=P[1],lw=1.7,marker='o',ms=4.8,mfc='white')
a.set_xticks(t,h);a.set_ylim(0,q.max()*1.07);a.set_title('Median and IQR  /  latency (ms)',pad=25)
%%
delete(a);a=polaraxes('Parent',f);hold(a,'on');m=size(D,2);q=sampleQuant(D,[.25 .50 .75]);
t=(0:m-1)*2*pi/m;
a.ThetaZeroLocation='top';a.ThetaDir='clockwise';
for i=1:m
    polarplot(a,[t(i) t(i)],q([1 3],i),'-','Color',tint(P(1,:),.3),'LineWidth',10);
end
polarplot(a,[t 2*pi],q(2,[1:m 1]),'o-','Color',P(2,:),'MarkerFaceColor','w','LineWidth',1.7,'MarkerSize',5);
thetaticks(a,t*180/pi);thetaticklabels(a,h);rlim(a,[0 max(q,[],'all')*1.07]);title(a,'Median and IQR  /  latency (ms)');
