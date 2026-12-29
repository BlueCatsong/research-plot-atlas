@@ gradient_boxes trend_boxes
n,m=D.shape;twin=KEY=='trend_boxes'
if twin:
    if m%2:raise ValueError("Use the same number of bins for A and B")
    m//=2
    axes=panel(f,2,1,sharex=True);f.subplots_adjust(left=.11,right=.963,top=.917,bottom=.108,hspace=.39)
else:axes=[a]
colors=div(np.linspace(0,1,m))[:,:3]
for i,ax in enumerate(axes):
    R=D[:,i*m:(i+1)*m]
    for j,v in enumerate(R.T,1):
        c=colors[j-1];q1,med,q3=np.percentile(v,[25,50,75]);gap=(q3-q1)*1.5
        lo=v[v>=q1-gap].min();hi=v[v<=q3+gap].max()
        ax.plot([j,j],[lo,hi],lw=1.12,color=ink,zorder=1)
        ax.plot([j,j],[lo,hi],marker='_',ms=9.3,mew=1.05,color=ink,ls='none')
        ax.add_patch(Rectangle((j-.288,q1),.576,q3-q1,ec=ink,fc=c,lw=1.07,zorder=2))
        tc='white' if c@[.299,.587,.114]<.49 else ink
        ax.plot([j-.284,j+.284],[med,med],color=tc,lw=1.85,zorder=3)
        out=v[(v<lo)|(v>hi)]
        ax.scatter(np.full(len(out),j),out,facecolors='none',edgecolors=ink,s=15,lw=.85)
        if not twin:ax.plot(j,v.mean(),color=tc,marker='+',ms=8.5,mew=1.15,zorder=4)
    if twin:ax.plot(np.arange(1,m+1),np.median(R,axis=0),ls='--',lw=1.07,color='black',marker='o',ms=4,mfc='white',zorder=4)
    ax.set_xticks(range(1,m+1),[str(q) for q in range(1,m+1)] if twin else h)
    ax.set_xlim(.39,m+.61);ax.set_ylim(*withPadding(R,.14,.14))
    axes_label(ax,xl if i==len(axes)-1 else None,'Response '+('AB'[i] if twin else '(a.u.)'),
               ('ab'[i]+')  Median trend  /  indicator '+'AB'[i]) if twin else 'Box = IQR     /     line = median     /     + = mean')
%%
[n,m]=size(D);twin=strcmp(key,'trend_boxes');
if twin
    assert(mod(m,2)==0,'Use the same number of bins for A and B.');m=m/2;aa=panels(f,2,1);
else,aa=a;end
colors=interp1(linspace(0,1,256),div,linspace(0,1,m));
for i=1:numel(aa)
    ax=aa(i);R=D(:,(1:m)+(i-1)*m);
    for j=1:m
        v=R(:,j);c=colors(j,:);p=sampleQuant(v,[.25 .5 .75]);gap=(p(3)-p(1))*1.5;
        lo=min(v(v>=p(1)-gap));hi=max(v(v<=p(3)+gap));
        plot(ax,[j j NaN j-.124 j+.124 NaN j-.124 j+.124],[lo hi NaN lo lo NaN hi hi],'k-','LineWidth',1.1);
        patch(ax,j+[-1 1 1 -1]*.288,p([1 1 3 3]),c,'EdgeColor','k','LineWidth',1.05);
        tc=ink;if c*[.299;.587;.114]<.49,tc=[1 1 1];end
        plot(ax,j+[-.284 .284],[p(2) p(2)],'Color',tc,'LineWidth',1.85);
        ext=v(v<lo | v>hi);
        if ~isempty(ext),plot(ax,repmat(j,size(ext)),ext,'ko','MarkerSize',4.1,'LineWidth',.9);end
        if ~twin,plot(ax,j,mean(v),'+','Color',tc,'MarkerSize',9,'LineWidth',1.3);end
    end
    xlim(ax,[.39 m+.61]);ylim(ax,withPadding(R,.14,.14));xticks(ax,1:m);
    if twin
        plot(ax,1:m,median(R,1),'ko--','MarkerFaceColor','w','LineWidth',1.08,'MarkerSize',4.4);
        labelAxes(ax,'',['Response ' char(64+i)],sprintf('%c)  Median trend  /  indicator %c',96+i,64+i));
        if i==1,ax.XTickLabel=[];end
    else
        xticklabels(ax,h);labelAxes(ax,'',yl,'Box = IQR     /     line = median     /     + = mean');
    end
    if i==numel(aa),xlabel(ax,xl);end
end
@@ interval_compare
n,m=D.shape
ax=panel(f,1,4,sharey=True);f.subplots_adjust(top=.84,bottom=.16,left=.114,right=.98,wspace=.15)
mu=D.mean(0);sd=D.std(0,ddof=1);se=sd/np.sqrt(n);q=tcrit(n)
for j,(name,width) in enumerate([('SD',sd),('SE',se),('95% CI',se*q),('Range',None)]):
    low,high=(D.min(0),D.max(0)) if width is None else (mu-width,mu+width)
    b=ax[j]
    for i,y in enumerate(mu):
        b.errorbar(i+1,y,yerr=np.array([[y-low[i]],[high[i]-y]]),capsize=4.2,elinewidth=1.5,color=P[i],marker='o',ms=5.4,lw=0,mec=ink,mew=.9)
    b.set(xticks=np.arange(1,m+1),xticklabels=h,xlim=(.46,m+.54),ylim=withPadding(D,.11,.11))
    b.tick_params(labelsize=9);b.set_title(f'{"abcd"[j]})  {name}',loc='left',pad=10)
ax[0].set_ylabel(yl);f.supxlabel(f'Group   /   n = {n} per group',fontsize=11,y=.045)
%%
[n,m]=size(D);aa=panels(f,1,4);mu=mean(D,1);sd=std(D,0,1);se=sd/sqrt(n);
labels={'SD','SE','95% CI','Range'};d=[sd;se;tcrit(n)*se];
for j=1:4
    ax=aa(j);
    if j==4,lo=min(D,[],1);hi=max(D,[],1);else,lo=mu-d(j,:);hi=mu+d(j,:);end
    for i=1:m
        errorbar(ax,i,mu(i),mu(i)-lo(i),hi(i)-mu(i),'o','Color',P(i,:),'MarkerFaceColor',P(i,:),...
            'MarkerEdgeColor','k','MarkerSize',6.1,'LineWidth',1.4,'CapSize',9);
    end
    ax.FontSize=9.5;title(ax,sprintf('%c)  %s',96+j,labels{j}));tickText(ax,h);xlim(ax,[.46 m+.54]);ylim(ax,withPadding(D,.11,.11));
    if j==1,ylabel(ax,yl);else,ax.YTickLabel=[];end
    xlabel(ax,sprintf('n = %d',n));
end
@@ paired_change
groups=np.unique(D[:,0]);a.axhline(0,c='black',lw=1,ls='--');m=len(groups)
v=D[:,2]-D[:,1]
for j,g in enumerate(groups):
    y=v[D[:,0]==g];mu=y.mean();half=tcrit(len(y))*stats.sem(y)
    dx=r.uniform(-.18,.18,len(y))
    a.scatter(1+j+dx,y,fc=[P[j]],ec='white',s=20,lw=.4,alpha=.65,zorder=2)
    a.errorbar(1.29+j,mu,yerr=half,color=ink,marker='D',mfc=P[j],mec=ink,capsize=5,ms=6,lw=1.65,zorder=3)
a.set(xticks=np.arange(m)+1.12,xticklabels=[f'G{int(g)}' for g in groups],xlim=(.4,m+.7),ylim=withPadding(np.r_[v,0],.1,.1))
axes_label(a,xl,yl,'Paired changes    /    diamond = mean with 95% CI')
%%
groups=unique(D(:,1));v=D(:,3)-D(:,2);m=numel(groups);
yline(a,0,'k--','LineWidth',1);
for j=1:m
    y=v(D(:,1)==groups(j));mu=mean(y);half=tcrit(numel(y))*std(y)/sqrt(numel(y));
    dx=.36*(rand(size(y))-.5);
    scatter(a,j+dx,y,24,P(j,:),'filled','MarkerEdgeColor','w','LineWidth',.4,'MarkerFaceAlpha',.68);
    errorbar(a,j+.29,mu,half,'kd','MarkerFaceColor',P(j,:),'CapSize',10,'MarkerSize',6.5,'LineWidth',1.6);
end
xticks(a,(1:m)+.12);xticklabels(a,compose('G%d',groups));xlim(a,[.4 m+.7]);ylim(a,withPadding([v;0],.1,.1));
labelAxes(a,xl,yl,'Paired changes    /    diamond = mean with 95% CI');
