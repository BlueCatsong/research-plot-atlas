@@ lorenz
n,m=D.shape
if D.min()<0 or (D.sum(0)<=0).any():raise ValueError("Nonnegative observations required")
a.set_position([.089,.161,.366,.664]);b=f.add_axes([.588,.161,.377,.664])
t=np.linspace(0,1,n+1);a.plot(t,t,ls='--',c=grey,lw=1)
handles=[];names=[]
for i,v in enumerate(D.T):
    share=np.r_[0,np.cumsum(np.sort(v))]/v.sum();g=1-np.sum((share[1:]+share[:-1])/n)
    trace(a,t,share,i,None,False)
    handles.append(trace(b,t,t-share,i,None,True,ms=4.7))
    names.append(f'{h[i]}   G = {g:.3f}')
f.legend(handles,names,ncol=m,loc='upper center',bbox_to_anchor=(.528,.977),columnspacing=1.48,handlelength=2.32,fontsize=9.4)
for ax in (a,b):
    ax.set_xlim(-.018,1.018);ax.set_xlabel('Cumulative sample fraction',fontsize=10.1);ax.grid(axis='y',lw=.46)
a.set_ylabel('Cumulative value share',fontsize=10.1);b.set_ylabel('Equality line minus observed share',fontsize=10.1)
%%
[n,m]=size(D);assert(min(D(:))>=0 && all(sum(D,1)>0),'Nonnegative observations required.');
a.Position=[.089 .161 .366 .664];b=axes('Parent',f,'Position',[.588 .161 .377 .664]);hold(b,'on');
t=linspace(0,1,n+1);plot(a,t,t,'--','Color',grey,'LineWidth',1);
handles=gobjects(1,m);names=cell(1,m);
for i=1:m
    v=D(:,i);share=[0;cumsum(sort(v))]'/sum(v);g=1-sum((share(2:end)+share(1:end-1))/n);
    drawLine(a,t,share,i,'',false);handles(i)=drawLine(b,t,t-share,i,'',true,'MarkerSize',4.7);
    names{i}=sprintf('%s   G = %.3f',h{i},g);
end
lg=doubleLegend(a,handles,names,m);lg.FontSize=9.4;lg.Units='normalized';q=lg.Position;lg.Position=[.527-q(3)/2 .877 q(3:4)];
for ax=[a b],xlim(ax,[-.018 1.018]);xlabel(ax,'Cumulative sample fraction','FontSize',10.1);set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
ylabel(a,'Cumulative value share','FontSize',10.1);ylabel(b,'Equality line minus observed share','FontSize',10.1);
@@ simultaneous_rank
n,m=D.shape;B=3000
samples=np.column_stack([v[r.integers(n,size=(B,n))].mean(1) for v in D.T])
ranks=np.argsort(np.argsort(samples,axis=1,kind='stable'),axis=1,kind='stable')
M=np.column_stack([(ranks==k).mean(0) for k in range(m)])
b=rowPair(f,a,m,.073,.465,.054)
a.set_xlim(spanPad(samples,.05));rowFrame(a,h,m)
for i,v in enumerate(samples.T):
    bins,edges=np.histogram(v,bins=32);x=(edges[:-1]+edges[1:])/2
    a.fill_between(x,i+1+.31,i+1+.31-.665*bins/max(bins),color=tint(P[i],.47),edgecolor=P[i],lw=1)
    xx=D[:,i].mean()
    a.plot([xx,xx],[i+1-.334,i+1+.31],color=tint(P[i],-.25),lw=1.7)
chipTable(b,M,np.tile(P[0],(m,1)),['']*m,[str(k+1) for k in range(m)],'%.2f',False,True)
panelName(a,'Bootstrap means and observed means');panelName(b,'Rank frequencies')
a.set_xlabel(yl);b.set_xlabel('Rank   /   1 = lowest mean')
%%
[n,m]=size(D);B=3000;samples=zeros(B,m);
for i=1:m
    v=D(:,i);samples(:,i)=mean(v(randi(n,[B n])),2);
end
[~,idx]=sort(samples,2);[~,ranks]=sort(idx,2);M=zeros(m);
for j=1:m,M(:,j)=mean(ranks==j,1)';end
b=rowPair(f,a,m,.073,.465,.054);xlim(a,spanPad(samples,.05));rowFrame(a,h,m);
for i=1:m
    v=samples(:,i);[bins,edges]=histcounts(v,32);x=(edges(1:end-1)+edges(2:end))/2;
    patch(a,[x fliplr(x)],i+.31-[.665*bins/max(bins) zeros(1,numel(x))],tint(P(i,:),.47),'EdgeColor',P(i,:),'LineWidth',1);
    xv=mean(D(:,i));plot(a,[xv xv],i+[-.334 .31],'Color',tint(P(i,:),-.25),'LineWidth',1.7);
end
chipTable(b,M,repmat(P(1,:),m,1),repmat({''},1,m),cellstr(compose('%d',1:m)),'%.2f',false,true);
panelName(a,'Bootstrap means and observed means');panelName(b,'Rank frequencies');xlabel(a,yl);xlabel(b,'Rank   /   1 = lowest mean');
@@ interval_compare
n,m=D.shape
mu=D.mean(0);sd=D.std(0,ddof=1);se=sd/np.sqrt(n);ci=intervalWidth(D)
b=rowPair(f,a,m,.079,.492,.048)
a.set_xlim(spanPad(np.r_[D.ravel(),mu-sd,mu+sd,mu-ci,mu+ci],.076))
rowFrame(a,h,m)
b.set(xlim=(.5,4.5),xticks=[]);rowFrame(b,None,m)
for i,z in enumerate(D.T):
    c=P[i];mid=mu[i]
    a.scatter(z,i+1+.242+swarm(z,.113),fc=tint(c,.59),ec=tint(c,.02),lw=.4,s=10)
    a.plot([z.min(),z.max()],[i+1-.096]*2,lw=1,color=tint(c,-.02))
    a.plot([mid-sd[i],mid+sd[i]],[i+1-.096]*2,lw=9.8,color=tint(c,.57),solid_capstyle='butt')
    a.plot([mid-ci[i],mid+ci[i]],[i+1-.096]*2,lw=4.6,color=c,solid_capstyle='butt')
    a.plot([mid-se[i],mid+se[i]],[i+1-.096]*2,lw=1.35,color='black')
    a.plot(mid,i+1-.096,'D',mfc='white',mec='black',ms=4.9)
    for j,v in enumerate([sd[i],se[i],ci[i],np.ptp(z)]):centerLabel(b,j+1,i+1,f'{v:.3g}',9.5)
for x0 in [1.5,2.5,3.5]:b.axvline(x0,lw=.64,c='#bdcbd9')
panelName(a,'Range, SD and 95% CI   /   raw trials')
panelName(b,'SD           SE         CI half     Range')
a.set_xlabel(yl);b.set_xlabel(f'n = {n} per group   /   half-width of 95% CI',fontsize=9.65)
%%
[n,m]=size(D);mu=mean(D,1);sd=std(D,0,1);se=sd/sqrt(n);ci=intervalWidth(D);
b=rowPair(f,a,m,.079,.492,.048);
xlim(a,spanPad([D(:)' mu-sd mu+sd mu-ci mu+ci],.076));rowFrame(a,h,m);
xlim(b,[.5 4.5]);xticks(b,[]);rowFrame(b,{},m);
for i=1:m
    z=D(:,i);c=P(i,:);mid=mu(i);
    scatter(a,z,i+.242+swarm(z,.113),10,'MarkerFaceColor',tint(c,.59),'MarkerEdgeColor',tint(c,.02),'LineWidth',.4);
    plot(a,[min(z) max(z)],[i i]-.096,'LineWidth',1,'Color',tint(c,-.02));
    plot(a,mid+[-1 1]*sd(i),[i i]-.096,'LineWidth',9.8,'Color',tint(c,.57));
    plot(a,mid+[-1 1]*ci(i),[i i]-.096,'LineWidth',4.6,'Color',c);
    plot(a,mid+[-1 1]*se(i),[i i]-.096,'k-','LineWidth',1.35);
    plot(a,mid,i-.096,'d','MarkerFaceColor','w','MarkerEdgeColor','k','MarkerSize',4.9);
    items=[sd(i) se(i) ci(i) max(z)-min(z)];
    for j=1:4,centerLabel(b,j,i,sprintf('%.3g',items(j)),9.5);end
end
for v=[1.5 2.5 3.5],plot(b,[v v],[.5 m+.5],'Color',[189 203 217]/255,'LineWidth',.64);end
panelName(a,'Range, SD and 95% CI   /   raw trials');panelName(b,'SD           SE         CI half     Range');
xlabel(a,yl);xlabel(b,sprintf('n = %d per group   /   half-width of 95%% CI',n),'FontSize',9.65);
