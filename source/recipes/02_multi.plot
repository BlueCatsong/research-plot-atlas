@@ envelope_bundle fan_chart focus_context
x=D[:,0];Y=D[:,1:]
if KEY=='focus_context':
    i=int(o['focus'])-1
    if not 0<=i<Y.shape[1]:raise ValueError('focus is a 1-based column index among the channels')
    base=np.delete(Y,i,axis=1)
    a.plot(x,base,c=tint(grey,.53),lw=1)
    trace(a,x,np.median(base,axis=1),1,'Other channels / median',False)
    trace(a,x,Y[:,i],0,h[i+1]+' / selected',True,lw=2.35)
else:
    levels=[(0,100),(25,75)] if KEY=='envelope_bundle' else [(2.5,97.5),(10,90),(25,75)]
    if KEY=='envelope_bundle':a.plot(x,Y,lw=.8,color=tint(P[0],.4),alpha=.65)
    for i,(lo,hi) in enumerate(levels):
        lower,upper=np.percentile(Y,[lo,hi],axis=1)
        layer=band(a,x,lower,upper,P[0],.15+.13*i)
        layer.set_label('Range' if lo==0 else f'Central {hi-lo:g}%')
    trace(a,x,np.median(Y,axis=1),1,'Median',False,ls='-',lw=2)
a.set_xlim(x[0],x[-1]);legend(a,4);axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'focus_context')
    i=o.focus;assert(i>=1 && i<=size(Y,2),'Invalid channel.');
    B=Y;B(:,i)=[];
    plot(a,x,B,'Color',tint(grey,.53),'LineWidth',1);
    L(1)=drawLine(a,x,median(B,2),2,'',false);
    L(2)=drawLine(a,x,Y(:,i),1,'',true,'LineWidth',2.35);
    names={'Other channels / median',[h{i+1} ' / selected']};
else
    if strcmp(key,'envelope_bundle')
        limits=[0 100;25 75]; names={'Range','Central 50%','Median'};
        plot(a,x,Y,'LineWidth',.8,'Color',tint(P(1,:),.62));
    else
        limits=[2.5 97.5;10 90;25 75]; names={'Central 95%','Central 80%','Central 50%','Median'};
    end
    L=gobjects(1,numel(names));
    for i=1:size(limits,1)
        z=sampleQuant(Y',limits(i,:)/100)';
        L(i)=band(a,x,z(:,1),z(:,2),P(1,:),.15+.13*(i-1));L(i).HandleVisibility='on';
    end
    L(end)=drawLine(a,x,median(Y,2),2,'Median',false,'LineStyle','-','LineWidth',2);
end
xlim(a,[x(1) x(end)]);topLegend(a,L,names);labelAxes(a,xl,yl);
@@ phase_lines threshold_window
x=D[:,0];Y=D[:,1:]
lineSet(a,x,Y,h,trace,False)
a.set_ylim(withPadding(Y,.09,.26))
if KEY=='threshold_window':
    y=Y[:,0];limit=o['threshold'] if o['threshold'] is not None else np.quantile(y,.86)
    larger=y>limit
    a.axhline(limit,color=P[1],ls='--',lw=1.35)
    if larger.any():
        starts=np.where(np.diff(np.r_[False,larger].astype(int))>0)[0]
        ends=np.where(np.diff(np.r_[larger,False].astype(int))<0)[0]
        for p,q in zip(starts,ends):vspan(a,x[p],x[q],P[1],.16)
        pt=starts[0];a.scatter(x[pt],y[pt],s=54,ec='white',fc=P[1],zorder=6)
        a.annotate(f'{h[1]} > {limit:.2f}   /   {x[pt]:.2f} s',xy=(x[pt],y[pt]),xytext=(.08,.92),textcoords='axes fraction',color=P[1],weight='bold',arrowprops=dict(arrowstyle='->',lw=1.1,color=P[1]))
else:
    cut=x[0]+np.array([0,.3,.7,1])*(x[-1]-x[0])
    for i,(left,right) in enumerate(zip(cut,cut[1:])):
        vspan(a,left,right,P[i],.09)
        a.text((left+right)*.5,.91,'Phase '+str(i+1),transform=a.get_xaxis_transform(),ha='center',color=tint(P[i],-.2),weight='bold')
        if i:a.axvline(left,color=grey,lw=.9,ls='--')
axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
lineSet(a,x,Y,h,false,true);
bounds=withPadding(Y,.09,.26);ylim(a,bounds);
if strcmp(key,'threshold_window')
    y=Y(:,1);limit=o.threshold;
    if isempty(limit),limit=sampleQuant(y,.86);end
    larger=y>limit;
    yline(a,limit,'--','LineWidth',1.4,'Color',P(2,:));
    starts=find(diff([false;larger])>0);stops=find(diff([larger;false])<0);
    for i=1:numel(starts), vspan(a,x(starts(i)),x(stops(i)),P(2,:),.16);end
    if ~isempty(starts)
        pt=starts(1);tx=x(1)+.08*(x(end)-x(1));ty=bounds(2)-.08*diff(bounds);
        scatter(a,x(pt),y(pt),60,P(2,:),'filled','MarkerEdgeColor','w');
        plot(a,[tx x(pt)],[ty y(pt)],'-','Color',P(2,:),'LineWidth',1.1);
        text(a,tx,ty,sprintf('%s > %.2f   /   %.2f s',h{2},limit,x(pt)),'VerticalAlignment','bottom','Color',P(2,:),'FontWeight','bold');
    end
else
    cut=x(1)+[0 .3 .7 1]*(x(end)-x(1));
    for i=1:3
        vspan(a,cut(i),cut(i+1),P(i,:),.09);
        text(a,mean(cut(i:i+1)),bounds(2)-.08*diff(bounds),sprintf('Phase %d',i),'HorizontalAlignment','center','Color',tint(P(i,:),-.2),'FontWeight','bold');
        if i>1,xline(a,cut(i),'--','Color',grey);end
    end
end
labelAxes(a,xl,yl);
@@ index_lines rank_trace cumsum_lines rolling_rms
x=D[:,0];Y=D[:,1:]
if KEY=='index_lines':
    if (Y[0]==0).any():raise ValueError('Index baseline must be nonzero')
    Y=100*Y/Y[0];yl='Index (initial = 100)'
    a.axhline(100,c=grey,ls=':',lw=1)
elif KEY=='rank_trace':
    Y=1+np.argsort(np.argsort(-Y,axis=1,kind='stable'),axis=1)
    a.set_yticks(np.arange(1,Y.shape[1]+1));a.set_ylim(Y.shape[1]+.35,.65);yl='Rank (1 = highest)'
    o['marks']=len(x)
elif KEY=='cumsum_lines':
    from scipy.integrate import cumulative_trapezoid
    Y=cumulative_trapezoid(Y,x,axis=0,initial=0);yl='Integral (signal x s)'
else:
    win=17
    Y=np.column_stack([np.sqrt(rolling(row**2,win)) for row in Y.T])
    x=x[win//2:len(x)-win//2];yl=f'RMS / {win} samples'
lineSet(a,x,Y,h,trace,True)
axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
switch key
    case 'index_lines'
        assert(all(Y(1,:)~=0),'Index baseline must be nonzero.');
        Y=100*Y./Y(1,:);yl='Index (initial = 100)';yline(a,100,':','Color',grey);
    case 'rank_trace'
        [~,order]=sort(Y,2,'descend');[~,Y]=sort(order,2);
        yticks(a,1:size(Y,2));ylim(a,[.65 size(Y,2)+.35]);a.YDir='reverse';
        yl='Rank (1 = highest)';o.marks=numel(x);
    case 'cumsum_lines'
        Y=cumtrapz(x,Y);yl='Integral (signal x s)';
    otherwise
        win=17;Y=sqrt(movmean(Y.^2,win,1,'Endpoints','discard'));
        x=x((win+1)/2:end-floor(win/2));yl=sprintf('RMS / %d samples',win);
end
lineSet(a,x,Y,h,true,true);labelAxes(a,xl,yl);
@@ cascade_lines stacked_timeseries horizon
x=D[:,0];Y=D[:,1:]
Y=Y-np.median(Y,axis=0)
amp=np.max(np.abs(Y)) or 1
Y=Y/amp
n=Y.shape[1]
for i,y in enumerate(Y.T):
    base=n-i
    if KEY=='horizon':
        for sign,c in [(1,P[0]),(-1,P[1])]:
            for j in range(3):
                z=np.clip(sign*y*3-j,0,1)
                layer=band(a,x,base-.43,base-.43+z*.86,tint(c,.7-.32*j),1)
                if i==0 and j==1:layer.set_label('Above median' if sign>0 else 'Below median')
    else:
        gain=.56 if KEY=='cascade_lines' else .445
        a.axhline(base,c=grid,lw=.8)
        trace(a,x,base+gain*y,i,None,False,lw=1.38,ls='-')
a.set_xlim(x[0],x[-1]);a.set_ylim(.48,n+.6)
a.set_yticks(np.arange(1,n+1),h[:0:-1]);a.grid(False,axis='y')
axes_label(a,xl,'Channel',None if KEY=='horizon' else 'Centered traces  /  common amplitude scale')
if KEY=='horizon':legend(a,2,title=f'3 bands per sign   /   {amp/3:.2f} per band')
%%
x=D(:,1);Y=D(:,2:end);Y=Y-median(Y,1);
amp=max(eps,max(abs(Y),[],'all'));Y=Y/amp; n=size(Y,2);L=gobjects(1,2);
for i=1:n
    base=n-i+1;y=Y(:,i);
    if strcmp(key,'horizon')
        for sign0=[1 -1]
            c0=P(1+(sign0<0),:);
            for j=0:2
                z=min(1,max(0,sign0*y*3-j));
                pp=band(a,x,repmat(base-.43,size(z)),base-.43+z*.86,tint(c0,.70-.32*j),1);
                pp.HandleVisibility='on';if i==1 && j==1,L(1+(sign0<0))=pp;end
            end
        end
    else
        gain=.445;if strcmp(key,'cascade_lines'),gain=.56;end
        yline(a,base,'Color',gridColor,'LineWidth',.8);
        drawLine(a,x,base+gain*y,i,'',false,'LineWidth',1.38,'LineStyle','-');
    end
end
xlim(a,[x(1) x(end)]);ylim(a,[.48 n+.6]);yticks(a,1:n);yticklabels(a,fliplr(h(2:end)));a.YGrid='off';
cap='Centered traces  /  common amplitude scale';
if strcmp(key,'horizon')
    cap=sprintf('3 bands per sign   /   %.2f per band',amp/3);
    topLegend(a,L,{'Above median','Below median'});
end
labelAxes(a,xl,'Channel',cap);
@@ line_facet small_multiples
x=D[:,0];Y=D[:,1:]
n=Y.shape[1] if KEY=='line_facet' else 4
aa=panel(f,int(np.ceil(n/2)),2)
f.subplots_adjust(top=.926,wspace=.28,hspace=.59,bottom=.12)
for i,ax in enumerate(aa):
    if i>=n:ax.set_visible(False);continue
    ax.plot(x,np.median(Y,axis=1),c=grey,lw=1.05,ls='--')
    trace(ax,x,Y[:,i],i,None,False,lw=1.8,ls='-')
    ax.set(xlim=(x[0],x[-1]),ylim=withPadding(Y))
    axes_label(ax,xl if i>=n-2 else None,yl if i%2==0 else None,chr(97+i)+')  '+h[i+1]+'   /   median')
%%
x=D(:,1);Y=D(:,2:end);n=size(Y,2);
if strcmp(key,'small_multiples'),n=4;end
aa=panels(f,ceil(n/2),2);
for i=1:n
    ax=aa(i);
    plot(ax,x,median(Y,2),'--','Color',grey,'LineWidth',1.05);
    drawLine(ax,x,Y(:,i),i,'',false,'LineWidth',1.8,'LineStyle','-');
    xlim(ax,[x(1) x(end)]);ylim(ax,withPadding(Y));
    if i>n-2,xlabel(ax,xl);end
    if mod(i,2),ylabel(ax,yl);end
    title(ax,[char(96+i) ')  ' h{i+1} '   /   median']);
end
@@ interval_lines multi_ci confidence_band ensemble_lines
x=D[:,0];Y=D[:,1:];reps=8
if Y.shape[1]%reps:raise ValueError('Expected complete blocks of 8 replicate columns')
for i in range(Y.shape[1]//reps):
    A=Y[:,reps*i:reps*(i+1)];mu=A.mean(1);sd=A.std(axis=1,ddof=1)
    label=f'Group {i+1}'
    if KEY=='interval_lines':
        a.errorbar(x,mu,yerr=sd,color=P[i],lw=1.55,elinewidth=1.1,capsize=3.2,ls=o['styles'][i],marker=o['markers'][i],mfc='white',ms=5.4,label=label)
    else:
        if KEY=='ensemble_lines':
            a.plot(x,A,c=P[i],alpha=.20,lw=.78)
        else:
            half=tcrit(reps)*sd/np.sqrt(reps);band(a,x,mu-half,mu+half,P[i],.21)
        trace(a,x,mu,i,label,False,lw=1.95)
desc={'interval_lines':'mean ± SD','ensemble_lines':'mean of 8 trials'}.get(KEY,'pointwise 95% CI')
legend(a,3);axes_label(a,xl,yl+'  /  '+desc)
%%
x=D(:,1);Y=D(:,2:end);reps=8;
assert(mod(size(Y,2),reps)==0,'Expected blocks of 8 replicates.');
n=size(Y,2)/reps;L=gobjects(n,1);names=cell(n,1);
for i=1:n
    A=Y(:,(i-1)*reps+(1:reps));mu=mean(A,2);sd=std(A,0,2);
    names{i}=sprintf('Group %d',i);
    if strcmp(key,'interval_lines')
        L(i)=errorbar(a,x,mu,sd,'Color',P(i,:),'LineWidth',1.45,'CapSize',7,'LineStyle',o.styles{i},'Marker',o.markers{i},'MarkerFaceColor','w','MarkerSize',5.4);
        desc='mean ± SD';
    else
        if strcmp(key,'ensemble_lines')
            plot(a,x,A,'Color',tint(P(i,:),.76),'LineWidth',.75);desc='mean of 8 trials';
        else
            half=tcrit(reps)*sd/sqrt(reps);
            band(a,x,mu-half,mu+half,P(i,:),.21);desc='pointwise 95% CI';
        end
        L(i)=drawLine(a,x,mu,i,names{i},false,'LineWidth',1.95);
    end
end
topLegend(a,L,names,3);labelAxes(a,xl,[yl '  /  ' desc]);
@@ cross_lines difference_fill
x,y,z=D[:,:3].T;diff=y-z
for greater,c in [(True,P[0]),(False,P[1])]:
    a.fill_between(x,y,z,where=(diff>=0)==greater,color=c,alpha=.24,interpolate=True)
trace(a,x,y,0,h[1],False);trace(a,x,z,1,h[2],False)
if KEY=='cross_lines':
    pick=np.where(diff[:-1]*diff[1:]<0)[0]
    t=x[pick]-diff[pick]*(x[pick+1]-x[pick])/(diff[pick+1]-diff[pick])
    v=np.interp(t,x,y)
    a.scatter(t,v,s=44,fc="white",ec=ink,lw=1.2,zorder=5,label='Crossing')
    if len(t):
        a.annotate(f'{t[0]:.2f} s',(t[0],v[0]),xytext=(.18,.95),textcoords='axes fraction',ha='center',va='top',arrowprops=dict(arrowstyle='->',color=ink,lw=.95))
a.set_ylim(withPadding(D[:,1:3],.06,.24));a.set_xlim(x[0],x[-1]);legend(a);axes_label(a,xl,yl)
%%
x=D(:,1);y=D(:,2);z=D(:,3);delta=y-z;
idx=find(delta(1:end-1).*delta(2:end)<0);
t=x(idx)-delta(idx).*(x(idx+1)-x(idx))./(delta(idx+1)-delta(idx));v=interp1(x,y,t);
edges=[x(1);t(:);x(end)];
for i=1:numel(edges)-1
    keep=x>edges(i) & x<edges(i+1);q=[edges(i);x(keep);edges(i+1)];
    ya=interp1(x,y,q);yb=interp1(x,z,q);
    c=1+(mean(ya)<mean(yb));band(a,q,ya,yb,P(c,:),.24);
end
L=gobjects(1,2);L(1)=drawLine(a,x,y,1,h{2},false);L(2)=drawLine(a,x,z,2,h{3},false);names=h(2:3);
lims=withPadding(D(:,2:3),.06,.24);
if strcmp(key,'cross_lines') && ~isempty(t)
    L(3)=scatter(a,t,v,50,'w','filled','MarkerEdgeColor',ink,'LineWidth',1.15);names{3}='Crossing';
    tx=x(1)+.18*(x(end)-x(1));ty=lims(2)-.09*diff(lims);
    plot(a,[t(1) tx],[v(1) ty],'Color',ink,'LineWidth',.9);
    text(a,tx,ty,sprintf('%.2f s',t(1)),'HorizontalAlignment','center','VerticalAlignment','bottom');
end
ylim(a,lims);xlim(a,[x(1) x(end)]);topLegend(a,L,names);labelAxes(a,xl,yl);
