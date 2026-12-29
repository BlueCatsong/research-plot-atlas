@@ ecdf survival ecdf_band ecdf_delta
if KEY=='ecdf_delta':
    gridx=np.unique(D.ravel())
    cdf=np.array([np.searchsorted(np.sort(z),gridx,side='right')/len(z) for z in D.T])
    delta=cdf[0]-cdf[1];idx=np.argmax(abs(delta))
    a.step(gridx,delta,where='post',c=P[0],lw=1.7)
    a.fill_between(gridx,0,delta,step='post',color=P[0],alpha=.13)
    a.axhline(0,c=grey,lw=.85)
    a.scatter(gridx[idx],delta[idx],s=55,c=[P[1]],zorder=5)
    axes_label(a,yl,'F(A) - F(B)',f'Maximum absolute gap   /   D = {abs(delta[idx]):.3f}')
else:
    for i,z in enumerate(D.T):
        xx,yy=ecdfPoints(z)
        if KEY=='survival':yy=1-yy
        if KEY=='ecdf_band':
            eps=np.sqrt(np.log(2/.05)/(2*len(z)))
            band(a,xx,np.clip(yy-eps,0,1),np.clip(yy+eps,0,1),P[i],.17)
        trace(a,xx,yy,i,h[i],False)
    legend(a)
    lab='Exceedance probability' if KEY=='survival' else ('ECDF with 95% DKW band' if KEY=='ecdf_band' else 'Cumulative probability')
    axes_label(a,yl,lab);a.set_ylim(-.03,1.03)
%%
if strcmp(key,'ecdf_delta')
    gridx=unique(D(:));cdf0=zeros(numel(gridx),2);
    for i=1:2,cdf0(:,i)=mean(D(:,i)'<=gridx,2);end
    delta=cdf0(:,1)-cdf0(:,2);[val,id]=max(abs(delta));
    [xx,yy]=stepCoords(gridx,delta);band(a,xx,zeros(size(yy)),yy,P(1,:),.13);
    plot(a,xx,yy,'Color',P(1,:),'LineWidth',1.7);yline(a,0,'Color',grey);
    scatter(a,gridx(id),delta(id),60,P(2,:),'filled');
    labelAxes(a,yl,'F(A) - F(B)',sprintf('Maximum absolute gap   /   D = %.3f',val));
else
    L=gobjects(1,size(D,2));lab='Cumulative probability';
    for i=1:size(D,2)
        [xx,yy]=ecdfPoints(D(:,i));
        if strcmp(key,'survival'),yy=1-yy;lab='Exceedance probability';end
        if strcmp(key,'ecdf_band')
            hw=sqrt(log(2/.05)/(2*numel(D(:,i))));
            band(a,xx,max(0,yy-hw),min(1,yy+hw),P(i,:),.17);
            lab='ECDF with 95% DKW band';
        end
        L(i)=drawLine(a,xx,yy,i,h{i},false);
    end
    topLegend(a,L,h);labelAxes(a,yl,lab);ylim(a,[-.03 1.03]);
end
@@ histogram hist_kde kde ridgeline rug ridgeline_cdf mirrored_hist
q=np.linspace(D.min()-.45,D.max()+.45,240)
if KEY=='histogram':
    histSeries(a,D[:,0],14,P[0]);axes_label(a,yl,'Count')
elif KEY=='mirrored_hist':
    cuts=np.linspace(D.min(),D.max(),16)
    for i,z in enumerate(D.T):
        counts=np.histogram(z,bins=cuts)[0]
        a.bar((cuts[1:]+cuts[:-1])/2,counts*(1-2*i),width=np.diff(cuts),color=P[i],ec='white',label=h[i])
    a.axhline(0,c=ink,lw=1)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{abs(v):g}'))
    legend(a);axes_label(a,yl,'Count per bin')
elif KEY in ('ridgeline','ridgeline_cdf'):
    if KEY=='ridgeline_cdf':
        a,b=panel(f,1,2)
        f.subplots_adjust(wspace=.32,top=.86,left=.078)
    for i,z in enumerate(D.T):
        y=sampleKde(z,q);y/=y.max()
        band(a,q,np.full(len(q),i+1),i+1+y*.86,P[i],.47)
        a.plot(q,i+1+y*.86,c=P[i],lw=1.5)
        if KEY=='ridgeline_cdf':
            xx,v=ecdfPoints(z);trace(b,xx,v,i,h[i],False)
    tickText(a,h,True);a.grid(False,axis='y')
    axes_label(a,yl,None,'a)  Scaled density' if KEY=='ridgeline_cdf' else 'Scaled density by group')
    if KEY=='ridgeline_cdf':axes_label(b,yl,'Cumulative probability','b)  Empirical CDF')
else:
    cuts=np.linspace(D.min(),D.max(),15)
    for i,z in enumerate(D.T if KEY=='kde' else D.T[:2]):
        if KEY=='hist_kde':histSeries(a,z,cuts,P[i],True,.26)
        trace(a,q,sampleKde(z,q),i,h[i],False,lw=1.95)
        if KEY=='rug':a.plot(z,np.full(len(z),-.034-i*.065),ls='none',marker='|',ms=7,color=P[i],alpha=.75)
    legend(a);axes_label(a,yl,'Probability density')
%%
q=linspace(min(D,[],'all')-.45,max(D,[],'all')+.45,240)';
if strcmp(key,'histogram')
    bars=histSeries(a,D(:,1),14,P(1,:));ylim(a,[0 1.10*max(bars.YData)]);labelAxes(a,yl,'Count');
elseif strcmp(key,'mirrored_hist')
    cuts=linspace(min(D,[],'all'),max(D,[],'all'),16);
    L=gobjects(1,2);
    for i=1:2
        counts=histcounts(D(:,i),cuts);L(i)=bar(a,(cuts(2:end)+cuts(1:end-1))/2,counts*(3-2*i),1,'FaceColor',P(i,:),'EdgeColor','w');
    end
    yline(a,0,'Color',ink);yt=yticks(a);yticks(a,yt);yticklabels(a,string(abs(yt)));
    topLegend(a,L,h);labelAxes(a,yl,'Count per bin');
elseif ismember(key,{'ridgeline','ridgeline_cdf'})
    cap='Scaled density by group';
    if strcmp(key,'ridgeline_cdf')
        aa=panels(f,1,2);a=aa(1);b=aa(2);cap='a)  Scaled density';
    end
    for i=1:size(D,2)
        z=D(:,i);y=sampleKde(z,q);y=y/max(y);
        band(a,q,i*ones(size(y)),i+.86*y,P(i,:),.47);
        plot(a,q,i+.86*y,'Color',P(i,:),'LineWidth',1.5);
        if strcmp(key,'ridgeline_cdf')
            [xx,v]=ecdfPoints(z);drawLine(b,xx,v,i,h{i},false);
        end
    end
    tickText(a,h,true);a.YGrid='off';labelAxes(a,yl,'',cap);
    if strcmp(key,'ridgeline_cdf'),labelAxes(b,yl,'Cumulative probability','b)  Empirical CDF');end
else
    m=2;if strcmp(key,'kde'),m=size(D,2);end
    cuts=linspace(min(D,[],'all'),max(D,[],'all'),15);L=gobjects(1,m);
    for i=1:m
        z=D(:,i);
        if strcmp(key,'hist_kde'),histSeries(a,z,cuts,P(i,:),true,.26);end
        L(i)=drawLine(a,q,sampleKde(z,q),i,h{i},false,'LineWidth',1.95);
        if strcmp(key,'rug'),plot(a,z,repmat(-.034-(i-1)*.065,size(z)),'|','MarkerSize',7,'Color',P(i,:),'LineWidth',1);end
    end
    topLegend(a,L,h(1:m));labelAxes(a,yl,'Probability density');
end
@@ paired paired_slope paired_boot
diff=D[:,1]-D[:,0]
if KEY!='paired':
    a,b=panel(f,1,2,gridspec_kw={'width_ratios':[1,1.13]})
    f.subplots_adjust(left=.105,wspace=.38,top=.845)
pairedLines(a,D,P,ink)
axes_label(a,None,yl,'a)  Matched observations' if KEY!='paired' else f'Mean change   /   {diff.mean():+.2f} ms')
if KEY=='paired_slope':
    idx=np.argsort(diff)
    b.bar(np.arange(len(diff))+1,diff[idx],color=np.where(diff[idx,None]>=0,P[0],P[1]),width=.8)
    b.axhline(0,c=ink,lw=1)
    pick=np.arange(0,len(idx),max(1,len(idx)//6))
    b.set_xticks(pick+1,idx[pick]+1);axes_label(b,'Subject ID (sorted)','After - before (ms)','b)  Individual change')
elif KEY=='paired_boot':
    n=len(diff);boot=diff[r.integers(0,n,(3000,n))].mean(1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    histSeries(b,boot,34,P[0],True,.66)
    b.axvspan(lo,hi,color=P[1],alpha=.12)
    b.axvline(diff.mean(),c=P[1],lw=2)
    for v in (lo,hi):b.axvline(v,c=P[1],lw=1.3,ls='--')
    axes_label(b,'Mean paired change (ms)','Density')
    b.set_title(f'b)  95% CI   [{lo:.2f}, {hi:.2f}]',loc='left')
%%
delta=D(:,2)-D(:,1);
if ~strcmp(key,'paired')
    aa=panels(f,1,2);a=aa(1);b=aa(2);cap='a)  Matched observations';
else
    cap=sprintf('Mean change   /   %+.2f ms',mean(delta));
end
pairedLines(a,D,P,ink);labelAxes(a,'',yl,cap);
if strcmp(key,'paired_slope')
    [z,ix]=sort(delta);v=bar(b,z,.8,'FaceColor','flat','EdgeColor','none');v.CData=P(1+(z<0),:);
    yline(b,0,'Color',ink);pick=1:max(1,floor(numel(ix)/6)):numel(ix);
    xticks(b,pick);xticklabels(b,string(ix(pick)));labelAxes(b,'Subject ID (sorted)','After - before (ms)','b)  Individual change');
elseif strcmp(key,'paired_boot')
    n=numel(delta);boot=mean(delta(randi(n,3000,n)),2);q=sampleQuant(boot,[.025 .975]);
    histSeries(b,boot,34,P(1,:),true,.66);vspan(b,q(1),q(2),P(2,:),.12);
    xline(b,mean(delta),'Color',P(2,:),'LineWidth',2);
    xline(b,q,'--','Color',P(2,:),'LineWidth',1.3);
    labelAxes(b,'Mean paired change (ms)','Density',sprintf('b)  95%% CI   [%.2f, %.2f]',q(1),q(2)));
end
@@ bootstrap_dist permutation shift_function simultaneous_rank
n,m=D.shape;B=3000
if KEY=='shift_function':
    q=np.arange(.1,1,.1)
    delta=np.quantile(D[:,1],q)-np.quantile(D[:,0],q)
    boot=np.quantile(D[r.integers(n,size=(B,n)),1],q,axis=1)-np.quantile(D[r.integers(n,size=(B,n)),0],q,axis=1)
    lo,hi=np.quantile(boot,[.025,.975],axis=1)
    band(a,q,lo,hi,P[0],.18)
    a.axhline(0,c=grey,lw=.95,ls='--');trace(a,q,delta,0)
    axes_label(a,'Quantile','B - A (ms)','Pointwise 95% bootstrap intervals')
elif KEY=='simultaneous_rank':
    samples=np.column_stack([z[r.integers(n,size=(B,n))].mean(1) for z in D.T])
    rank=np.argsort(np.argsort(samples,axis=1),axis=1)
    M=np.stack([(rank==i).mean(0) for i in range(m)],axis=1)
    displayHeat(f,a,M,cm,'Probability',[0,1],'%.2f')
    tickText(a,h,True);a.set_xticks(range(1,m+1));axes_label(a,'Rank (1 = lowest mean)','Group','Bootstrap rank frequencies')
elif KEY=='bootstrap_dist':
    z=D[:,0];means=z[r.integers(n,size=(B,n))].mean(1)
    lo,hi=np.quantile(means,[.025,.975])
    histSeries(a,means,35,P[0]);vspan(a,lo,hi,P[1]);a.axvline(z.mean(),color=P[1],lw=2)
    for v in (lo,hi):a.axvline(v,c=P[1],ls='--',lw=1.15)
    axes_label(a,'Bootstrap mean (ms)','Count',f'{B:,} draws   /   95% percentile interval [{lo:.2f}, {hi:.2f}]')
else:
    pool=D.T.ravel();obs=np.mean(D[:,1])-np.mean(D[:,0])
    null=np.empty(B)
    for j in range(B):
        z=r.permutation(pool);null[j]=z[n:].mean()-z[:n].mean()
    p=(1+np.sum(abs(null)>=abs(obs)))/(1+B)
    histSeries(a,null,36,P[0])
    a.axvline(obs,c=P[1],lw=2.1,label='Observed')
    a.axvline(-obs,c=P[1],lw=1.15,ls='--')
    axes_label(a,'Mean difference B - A (ms)','Count',f'Permutation null   /   observed {obs:.2f} ms   /   two-sided p = {p:.3g}')
%%
[n,m]=size(D);B=3000;
if strcmp(key,'shift_function')
    q=.1:.1:.9;delta=sampleQuant(D(:,2),q)-sampleQuant(D(:,1),q);
    z=D(:,1);y=D(:,2);
    boot=sampleQuant(y(randi(n,n,B)),q)-sampleQuant(z(randi(n,n,B)),q);
    ci=sampleQuant(boot',[.025 .975]);
    band(a,q,ci(1,:),ci(2,:),P(1,:),.18);yline(a,0,'--','Color',grey,'LineWidth',.95);
    drawLine(a,q,delta,1,'',true);
    labelAxes(a,'Quantile','B - A (ms)','Pointwise 95% bootstrap intervals');
elseif strcmp(key,'simultaneous_rank')
    samples=zeros(B,m);
    for j=1:m,z=D(:,j);samples(:,j)=mean(z(randi(n,B,n)),2);end
    [~,order]=sort(samples,2);[~,rank0]=sort(order,2);M=zeros(m);
    for j=1:m,M(:,j)=mean(rank0==j,1)';end
    displayHeat(a,M,cm,'Probability',[0 1],'%.2f');tickText(a,h,true);xticks(a,1:m);
    labelAxes(a,'Rank (1 = lowest mean)','Group','Bootstrap rank frequencies');
elseif strcmp(key,'bootstrap_dist')
    z=D(:,1);means=mean(z(randi(n,B,n)),2);q=sampleQuant(means,[.025 .975]);
    histSeries(a,means,35,P(1,:));vspan(a,q(1),q(2),P(2,:));xline(a,mean(z),'Color',P(2,:),'LineWidth',2);
    xline(a,q,'--','Color',P(2,:),'LineWidth',1.15);
    labelAxes(a,'Bootstrap mean (ms)','Count',sprintf('3,000 draws   /   95%% percentile interval [%.2f, %.2f]',q(1),q(2)));
else
    pool=D(:);obs=mean(D(:,2))-mean(D(:,1));null0=zeros(B,1);
    for j=1:B
        z=pool(randperm(2*n));null0(j)=mean(z(n+1:end))-mean(z(1:n));
    end
    p=(1+sum(abs(null0)>=abs(obs)))/(B+1);
    histSeries(a,null0,36,P(1,:));xline(a,obs,'Color',P(2,:),'LineWidth',2.1);xline(a,-obs,'--','Color',P(2,:),'LineWidth',1.15);
    labelAxes(a,'Mean difference B - A (ms)','Count',sprintf('Permutation null   /   observed %.2f ms   /   two-sided p = %.3g',obs,p));
end
@@ wilson_rate
success,total=D.T
if np.any((success<0)|(total<=0)|(success>total)):raise ValueError('Invalid counts')
p=success/total;z=stats.norm.ppf(.975)
den=1+z*z/total;center=(p+z*z/(2*total))/den;half=z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/den
for i in range(len(p)):horizontalCI(a,i+1,center[i]-half[i],p[i],center[i]+half[i],P[i])
tickText(a,[f'G{i+1}    {int(success[i])}/{int(total[i])}' for i in range(len(p))],True)
a.set_ylim(len(p)+.6,.4);a.set_xlim(-.025,1.025);axes_label(a,'Proportion',None,'Wilson score intervals  /  95%')
%%
success=D(:,1);total=D(:,2);
assert(all(total>0 & success>=0 & success<=total),'Invalid counts.');
p=success./total;z=1.95996398454005;
den=1+z^2./total;center=(p+z^2./(2*total))./den;
half=z*sqrt(p.*(1-p)./total+z^2./(4*total.^2))./den;
for i=1:numel(p),horizontalCI(a,i,center(i)-half(i),p(i),center(i)+half(i),P(i,:));end
yticks(a,1:numel(p));yticklabels(a,compose('G%d    %d/%d',(1:numel(p))',success,total));
ylim(a,[.4 numel(p)+.6]);a.YDir='reverse';xlim(a,[-.025 1.025]);labelAxes(a,'Proportion','','Wilson score intervals  /  95%');
@@ forest dot_interval
if KEY=='forest':
    labs=[x+' vs '+h[0] for x in h[1:]]
    for i,z in enumerate(D.T[1:]):
        diff,half,p=welchCI(D[:,0],z)
        horizontalCI(a,i+1,diff-half,diff,diff+half,P[i+1],o['markers'][i])
    a.axvline(0,color=grey,ls='--',lw=1.1);title='Mean difference  /  Welch 95% CI';yl='Difference (ms)'
else:
    mu=D.mean(0);half=tcrit(len(D))*D.std(0,ddof=1)/np.sqrt(len(D));ix=np.argsort(-mu)
    labs=[h[j] for j in ix]
    for i,j in enumerate(ix):horizontalCI(a,i+1,mu[j]-half[j],mu[j],mu[j]+half[j],P[j],o['markers'][j])
    title='Group means  /  95% t intervals'
tickText(a,labs,True);a.set_ylim(len(labs)+.6,.4);axes_label(a,yl,None,title)
%%
if strcmp(key,'forest')
    labs=cell(1,size(D,2)-1);
    for i=1:numel(labs)
        labs{i}=[h{i+1} ' vs ' h{1}];
        [delta,hw]=welchCI(D(:,1),D(:,i+1));
        horizontalCI(a,i,delta-hw,delta,delta+hw,P(i+1,:),o.markers{i});
    end
    xline(a,0,'--','Color',grey,'LineWidth',1.1);cap='Mean difference  /  Welch 95% CI';yl='Difference (ms)';
else
    mu=mean(D,1);hw=tcrit(size(D,1))*std(D,0,1)/sqrt(size(D,1));
    [~,ix]=sort(mu,'descend');labs=h(ix);
    for i=1:numel(mu)
        j=ix(i);horizontalCI(a,i,mu(j)-hw(j),mu(j),mu(j)+hw(j),P(j,:),o.markers{j});
    end
    cap='Group means  /  95% t intervals';
end
tickText(a,labs,true);ylim(a,[.4 numel(labs)+.6]);a.YDir='reverse';labelAxes(a,yl,'',cap);
