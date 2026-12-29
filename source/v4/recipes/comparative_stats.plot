@@ beeswarm rug
n,m=D.shape
bee=KEY=='beeswarm'
if n<2:raise ValueError('Use two or more independent observations per group')
a.set_position([.09,.156,.515,.717]);b=f.add_axes([.645,.156,.32,.717])
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,m)
a.set_xlim(spanPad(D,.073));rowFrame(a,h,m,False)
for j,v in enumerate(D.T,1):
    v=np.sort(v)
    c=P[j-1];edge=tint(c,-.23)
    low,median,high=sampleQuant(v[:,None],[.25,.5,.75]).ravel()
    base=j+.002 if bee else j+.16
    if np.ptp(v)>0:
        q=np.linspace(v.min(),v.max(),185)
        val=sampleKde(v,q)
        z=base-(.36 if bee else .535)*val/max(val)
        a.fill_between(q,z,base,color=tint(c,.66),lw=0,zorder=1)
        a.plot(q,z,color=edge,lw=1.23,zorder=2)
    a.plot([v.min(),v.max()],[base,base],lw=.72,c=tint(c,.18),zorder=2)
    a.plot([low,high],[base,base],c=edge,lw=3.05,solid_capstyle='butt',zorder=3)
    a.plot(median,base,'D',mfc='white',mec=edge,mew=1.42,ms=5,zorder=5)
    if bee:
        # Place targets in local slots. Horizontal coordinates are the observed values.
        ux=np.zeros(n);step=max(np.ptp(D)*.017,1e-10)
        for i,value in enumerate(v):
            clash=ux[:i][v[:i]>value-step]
            slots=np.arange(len(clash)+1)
            ux[i]=np.setdiff1d(slots,clash)[0]
        ux*=min(.087,.272/max(1,ux.max()))
        a.scatter(v,j+.123+ux,s=20,fc=tint(c,.2),ec=edge,lw=.5,zorder=4)
    else:
        a.vlines(v,base+.075,base+.235,lw=.87,colors=edge)
    for k,value in enumerate((low,median,high)):centerLabel(b,.165+k*.335,j,f'{value:.2f}',9.85,'center',k==1)
a.set_xlabel(yl)
panelName(a,('Beeswarm' if bee else 'Rug')+f' and density   /   n = {n} per group')
panelName(b,'Q1         Median         Q3');b.set_xlabel('Middle 50% by group',fontsize=9.8)
%%
[n,m]=size(D);bee=strcmp(key,'beeswarm');
assert(n>=2,'Use two or more independent observations per group.');
a.Position=[.09 .156 .515 .717];b=axes('Parent',f,'Position',[.645 .156 .32 .717]);hold(b,'on');xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},m);lim=spanPad(D,.073);xlim(a,lim);rowFrame(a,h,m,false);
for j=1:m
    v=sort(D(:,j));c=P(j,:);edge=tint(c,-.23);w=sampleQuant(v,[.25 .5 .75]);med=w(2);base=j+.16;
    if bee,base=j+.002;end
    if max(v)>min(v)
        q=linspace(min(v),max(v),185)';val=sampleKde(v,q);
        ht=.535;if bee,ht=.36;end
        zz=base-ht*val/max(val);
        patch(a,[q;flipud(q)],[zz;base*ones(size(zz))],tint(c,.66),'EdgeColor','none');
        plot(a,q,zz,'Color',edge,'LineWidth',1.23);
    end
    plot(a,[v(1) v(end)],[base base],'Color',tint(c,.18),'LineWidth',.72);
    plot(a,w([1 3]),[base base],'Color',edge,'LineWidth',3.05);
    plot(a,med,base,'d','MarkerFaceColor','w','MarkerEdgeColor',edge,'MarkerSize',5.1,'LineWidth',1.34);
    if bee
        ux=zeros(size(v));step=max((max(D(:))-min(D(:)))*.017,1e-10);
        for i=2:n
            prior=ux(1:i-1);clash=prior(v(1:i-1)>v(i)-step);
            slots=setdiff(0:numel(clash),clash);ux(i)=slots(1);
        end
        ux=ux*min(.087,.272/max(1,max(ux)));
        scatter(a,v,j+.123+ux,20,'MarkerFaceColor',tint(c,.2),'MarkerEdgeColor',edge,'LineWidth',.5);
    else
        plot(a,[v v]',repmat(base+[.075;.235],1,n),'Color',edge,'LineWidth',.87);
    end
    for k=1:3,centerLabel(b,.165+(k-1)*.335,j,sprintf('%.2f',w(k)),9.85,'center',k==2);end
end
xlabel(a,yl);
msg='Rug';if bee,msg='Beeswarm';end
panelName(a,sprintf('%s and density   /   n = %d per group',msg,n));
panelName(b,'Q1         Median         Q3');xlabel(b,'Middle 50% by group','FontSize',9.8);
@@ mean_sd mean_ci_raw
n,m=D.shape;ci=KEY=='mean_ci_raw'
if n<2:raise ValueError('At least two trials per group')
mu=D.mean(0);e=intervalWidth(D) if ci else D.std(0,ddof=1)
a.set_position([.102,.158,.432,.71]);b=f.add_axes([.632,.158,.333,.71])
a.set(xlim=(.45,m+.55),ylim=spanPad(D,.092),xticks=np.arange(1,m+1),xticklabels=h)
if m>6 or max(map(len,h))>5:a.tick_params(axis='x',rotation=30)
a.set_axisbelow(True);a.grid(axis='y',color='#d7dfe7',lw=.62)
b.set_xlim(spanPad(np.r_[mu-e,mu+e],.18));rowFrame(b,h,m)
for j,v in enumerate(D.T):
    i=j+1;c=P[j];edge=tint(c,-.2)
    if np.ptp(v)>0:
        q=np.linspace(v.min(),v.max(),185)
        den=sampleKde(v,q);bound=i+.085+.32*den/max(den)
        a.fill_betweenx(q,i+.085,bound,fc=tint(c,.63),lw=0)
        a.plot(bound,q,color=edge,lw=1.17)
    a.scatter(i-.153+swarm(v,.167),v,s=15,fc=tint(c,.36),ec=edge,lw=.46,zorder=3)
    a.plot([i-.34,i+.17],[mu[j]]*2,c=edge,lw=1.66,zorder=4)
    b.errorbar(mu[j],i+.074,xerr=e[j],fmt='D',mfc=c,mec=edge,ecolor=edge,lw=1.94,ms=6.5,capsize=5)
    if m<=6:
        label=f'{mu[j]:.2f}   [{mu[j]-e[j]:.2f}, {mu[j]+e[j]:.2f}]' if ci else f'{mu[j]:.2f} ± {e[j]:.2f}'
        centerLabel(b,np.mean(b.get_xlim()),i-.237,label,9.25)
panelName(a,f'All observations   /   n = {n} per group')
panelName(b,'Mean and 95% CI' if ci else 'Mean ± 1 SD')
axes_label(a,xl,yl);b.set_xlabel(yl)
%%
[n,m]=size(D);ci=strcmp(key,'mean_ci_raw');assert(n>=2,'At least two trials per group.');
mu=mean(D,1);e=std(D,0,1);if ci,e=intervalWidth(D);end
a.Position=[.102 .158 .432 .71];b=axes('Parent',f,'Position',[.632 .158 .333 .71]);hold(b,'on');
xlim(a,[.45 m+.55]);ylim(a,spanPad(D,.092));xticks(a,1:m);xticklabels(a,h);
if m>6||max(cellfun(@numel,h))>5,xtickangle(a,30);end
set(a,'YGrid','on','GridColor',[215 223 231]/255,'GridAlpha',.78);
xlim(b,spanPad([mu-e mu+e],.18));rowFrame(b,h,m);
for i=1:m
    v=D(:,i);c=P(i,:);edge=tint(c,-.2);
    if max(v)>min(v)
        q=linspace(min(v),max(v),185)';den=sampleKde(v,q);bound=i+.085+.32*den/max(den);
        patch(a,[bound;(i+.085)*ones(size(q))],[q;flipud(q)],tint(c,.63),'EdgeColor','none');
        plot(a,bound,q,'Color',edge,'LineWidth',1.17);
    end
    scatter(a,i-.153+swarm(v,.167),v,15,'MarkerFaceColor',tint(c,.36),'MarkerEdgeColor',edge,'LineWidth',.46);
    plot(a,[i-.34 i+.17],[mu(i) mu(i)],'Color',edge,'LineWidth',1.66);
    errorbar(b,mu(i),i+.074,e(i),'horizontal','d','MarkerFaceColor',c,'MarkerEdgeColor',edge,'Color',edge,'LineWidth',1.8,'CapSize',9,'MarkerSize',6.5);
    if m<=6
        label=sprintf('%.2f ± %.2f',mu(i),e(i));
        if ci,label=sprintf('%.2f   [%.2f, %.2f]',mu(i),mu(i)-e(i),mu(i)+e(i));end
        centerLabel(b,mean(xlim(b)),i-.237,label,9.25);
    end
end
panelName(a,sprintf('All observations   /   n = %d per group',n));
label='Mean ± 1 SD';if ci,label='Mean and 95% CI';end
panelName(b,label);labelAxes(a,xl,yl);xlabel(b,yl);
@@ paired_change
groups=np.unique(D[:,0]);m=len(groups);d=D[:,2]-D[:,1]
labels=condNames(o['groups'],m,'G') if o['groups'] else [f'G{g:g}' for g in groups]
b=rowPair(f,a,m,.098,.498,.048)
samples=[d[D[:,0]==g] for g in groups]
mu=np.array([v.mean() for v in samples]);err=np.array([intervalWidth(v[:,None])[0] for v in samples])
a.set_xlim(spanPad(np.r_[0,d,mu-err,mu+err],.09));rowFrame(a,labels,m)
b.set(xlim=(0,100),xticks=np.arange(0,101,25));rowFrame(b,None,m,False)
a.axvline(0,ls='--',c='#344451',lw=1)
for j,v in enumerate(samples):
    i=j+1;c=P[j%len(P)]
    a.scatter(v,i+.10+swarm(v,.20),s=17,fc=tint(c,.46),ec=tint(c,-.1),lw=.52,zorder=3)
    a.errorbar(mu[j],i-.155,xerr=err[j],fmt='D',mfc=c,mec=tint(c,-.32),ecolor=tint(c,-.22),capsize=4.7,ms=6,lw=1.8,zorder=4)
    base=0
    for cnt,col in zip([sum(v<0),sum(v==0),sum(v>0)],[tint(P[1],.45),np.full(3,.8),tint(P[0],.46)]):
        wd=cnt*100/len(v)
        b.barh(i,wd,height=.58,left=base,color=col,edgecolor='white',lw=.92)
        if wd>9:centerLabel(b,base+wd/2,i,str(cnt),9.55,'center',True)
        base+=wd
a.set_xlabel(yl)
panelName(a,'Paired differences and mean 95% CI')
panelName(b,'Decrease   /   Tie   /   Increase')
b.set_xlabel('Share (%)    /    labels give counts',fontsize=9.4)
%%
groups=unique(D(:,1));m=numel(groups);d=D(:,3)-D(:,2);
labels=cellstr(compose('G%g',groups));if ~isempty(o.groups),labels=condNames(o.groups,m);end
b=rowPair(f,a,m,.098,.498,.048);mu=zeros(m,1);err=mu;
for j=1:m,v=d(D(:,1)==groups(j));mu(j)=mean(v);err(j)=intervalWidth(v);end
xlim(a,spanPad([0;d;mu-err;mu+err],.09));rowFrame(a,labels,m);
xlim(b,[0 100]);xticks(b,0:25:100);rowFrame(b,{},m,false);
plot(a,[0 0],[.5 m+.5],'--','Color',[.2 .26 .32],'LineWidth',1);
for i=1:m
    v=d(D(:,1)==groups(i));c=P(i,:);
    scatter(a,v,i+.10+swarm(v,.2),17,'MarkerFaceColor',tint(c,.46),'MarkerEdgeColor',tint(c,-.1),'LineWidth',.52);
    errorbar(a,mu(i),i-.155,err(i),'horizontal','d','MarkerFaceColor',c,'MarkerEdgeColor',tint(c,-.32),'Color',tint(c,-.22),'CapSize',9,'MarkerSize',6,'LineWidth',1.72);
    base=0;cnt=[sum(v<0) sum(v==0) sum(v>0)];cols=[tint(P(2,:),.45);[.8 .8 .8];tint(P(1,:),.46)];
    for k=1:3
        wd=100*cnt(k)/numel(v);
        patch(b,base+[0 wd wd 0],i+[-.29 -.29 .29 .29],cols(k,:),'EdgeColor','w','LineWidth',.92);
        if wd>9,centerLabel(b,base+wd/2,i,sprintf('%d',cnt(k)),9.55,'center',true);end
        base=base+wd;
    end
end
xlabel(a,yl);panelName(a,'Paired differences and mean 95% CI');
panelName(b,'Decrease   /   Tie   /   Increase');xlabel(b,'Share (%)    /    labels give counts','FontSize',9.4);
