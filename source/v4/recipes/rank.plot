@@ metric_matrix
scoreCheck(D)
n,m=D.shape;names=condNames(o['names'],n)
b=rowPair(f,a,n,.085,.624,.037)
a.set(xlim=(.5,m+.5),ylim=(n+.5,.5),xticks=range(1,m+1),xticklabels=h,yticks=range(1,n+1),yticklabels=names)
a.tick_params(axis='both',length=0,labelsize=9.3,pad=6);a.grid(False)
b.set_xlim(-.035,1.035);rowFrame(b,None,n)
for i in range(n):
    for j in range(m):
        v=D[i,j];best=v==D[:,j].max()
        col=tint(P[0],.98-.62*v)
        a.add_patch(Rectangle((j+.515,i+.515),.97,.97,fc=col,ec='white',lw=.8))
        if best:a.add_patch(Rectangle((j+.542,i+.542),.916,.916,fc='none',ec=tint(P[1],-.12),lw=1.65))
        centerLabel(a,j+1,i+1,f'{v:.2f}',9.6,'center',best)
    b.plot([D[i].min(),D[i].max()],[i+1]*2,color=tint(P[0],.21),lw=2)
    b.scatter(D[i],np.full(m,i+1),s=20,ec=P[0],fc='white',lw=1.15,zorder=3)
    b.plot(np.median(D[i]),i+1,'D',ms=6.1,mec=tint(P[1],-.06),mfc=P[1],zorder=4)
panelName(a,'Column leaders outlined');panelName(b,'Range and median')
b.set_xlabel(yl);a.set_xlabel(xl)
%%
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);b=rowPair(f,a,n,.085,.624,.037);
set(a,'XLim',[.5 m+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:m,'XTickLabel',h,'YTick',1:n,'YTickLabel',names,'TickLabelInterpreter','none','TickLength',[0 0],'FontSize',9.3);grid(a,'off');
xlim(b,[-.035 1.035]);rowFrame(b,{},n);
for i=1:n
    for j=1:m
        v=D(i,j);best=v==max(D(:,j));col=tint(P(1,:),.98-.62*v);
        rectangle(a,'Position',[j-.485 i-.485 .97 .97],'FaceColor',col,'EdgeColor','w','LineWidth',.8);
        if best,rectangle(a,'Position',[j-.458 i-.458 .916 .916],'FaceColor','none','EdgeColor',tint(P(2,:),-.12),'LineWidth',1.65);end
        centerLabel(a,j,i,sprintf('%.2f',v),9.6,'center',best);
    end
    plot(b,[min(D(i,:)) max(D(i,:))],[i i],'Color',tint(P(1,:),.21),'LineWidth',2);
    scatter(b,D(i,:),i*ones(1,m),20,'MarkerEdgeColor',P(1,:),'MarkerFaceColor','w','LineWidth',1.15);
    plot(b,median(D(i,:)),i,'d','MarkerSize',6.1,'MarkerEdgeColor',tint(P(2,:),-.06),'MarkerFaceColor',P(2,:));
end
panelName(a,'Column leaders outlined');panelName(b,'Range and median');xlabel(b,yl);xlabel(a,xl);
@@ rank_bump
m,n=D.shape
if any(len(np.unique(v))!=n for v in D):raise ValueError("This rank template needs unambiguous ordering; resolve ties explicitly")
ranks=np.argsort(np.argsort(-D,axis=1),axis=1)+1
steps=condNames(o['groups'],m,'S')
a.set_position([.046,.157,.91,.729])
xx=np.linspace(.201,.799,m)
a.set(xlim=(0,1),ylim=(n+.55,.45),xticks=xx,xticklabels=steps,yticks=[])
a.tick_params(axis='x',length=0,pad=6.7)
for i in range(2,n+1,2):a.axhspan(i-.49,i+.49,fc='#f0f4f8',ec='none')
for k in range(n):
    c=P[k];v=ranks[:,k]
    for j in range(m-1):
        u=np.linspace(0,1,75);q=3*u*u-2*u**3
        a.plot(xx[j]+u*(xx[j+1]-xx[j]),v[j]+q*(v[j+1]-v[j]),color=tint(c,.085),lw=2.4)
    a.plot(xx,v,'o',ms=13.1,mfc=tint(c,.78),mec=tint(c,-.18),mew=1.2,zorder=4)
    for x0,y0 in zip(xx,v):centerLabel(a,x0,y0,str(y0),8.05,'center',True)
    centerLabel(a,.016,v[0],h[k],9.25,'left',True)
    centerLabel(a,.16,v[0],f'{D[0,k]:.1f}',9,'right')
    centerLabel(a,.837,v[-1],f'{D[-1,k]:.1f}',9,'left')
    centerLabel(a,.985,v[-1],h[k],9.25,'right',True)
panelName(a,'Rank by stage   /   endpoint values in '+yl)
a.set_xlabel(xl)
%%
[m,n]=size(D);ranks=zeros(m,n);
for j=1:m
    assert(numel(unique(D(j,:)))==n,'This rank template needs unambiguous ordering; resolve ties explicitly.');
    [~,idx]=sort(D(j,:),'descend');ranks(j,idx)=1:n;
end
steps=condNames(o.groups,m,'S');a.Position=[.046 .157 .91 .729];xx=linspace(.201,.799,m);
set(a,'XLim',[0 1],'YLim',[.45 n+.55],'YDir','reverse','XTick',xx,'XTickLabel',steps,'YTick',[],'TickLabelInterpreter','none','TickLength',[0 0]);
for i=2:2:n,patch(a,[0 1 1 0],i+[-1 -1 1 1]*.49,[240 244 248]/255,'EdgeColor','none');end
for k=1:n
    c=P(k,:);v=ranks(:,k);
    for j=1:m-1
        u=linspace(0,1,75);q=3*u.^2-2*u.^3;
        plot(a,xx(j)+u*(xx(j+1)-xx(j)),v(j)+q*(v(j+1)-v(j)),'Color',tint(c,.085),'LineWidth',2.4);
    end
end
for k=1:n
    c=P(k,:);v=ranks(:,k);
    plot(a,xx,v,'o','MarkerSize',13.1,'MarkerFaceColor',tint(c,.78),'MarkerEdgeColor',tint(c,-.18),'LineWidth',1.2);
    for j=1:m,centerLabel(a,xx(j),v(j),sprintf('%d',v(j)),8.05,'center',true);end
    centerLabel(a,.016,v(1),h{k},9.25,'left',true);centerLabel(a,.16,v(1),sprintf('%.1f',D(1,k)),9,'right');
    centerLabel(a,.837,v(end),sprintf('%.1f',D(end,k)),9,'left');centerLabel(a,.985,v(end),h{k},9.25,'right',true);
end
panelName(a,['Rank by stage   /   endpoint values in ' yl]);xlabel(a,xl);
@@ likert_share
if D.shape[0]!=5 or np.min(D)<0 or not np.all(D==np.floor(D)) or np.min(D.sum(0))<=0:raise ValueError('Use five levels of counts, with at least one response per item')
labels=condNames(o['groups'],5) if o['groups'] else ['Strongly disagree','Disagree','Neutral','Agree','Strongly agree']
tot=D.sum(0);v=D/tot*100;n=len(h)
idx=np.argsort(-v[3:].sum(0),kind='stable')
C=[tint(P[1],.17),tint(P[1],.61),'#dbe1e6',tint(P[0],.61),tint(P[0],.17)]
b=rowPair(f,a,n,.11,.62,.042);a.set_xlim(-100,100)
rowFrame(a,[h[i] for i in idx],n,False)
a.set_xticks(np.arange(-100,101,25),[str(abs(i)) for i in range(-100,101,25)])
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for j,i in enumerate(idx,1):
    base=-v[:2,i].sum()-v[2,i]*.5
    handles=[]
    for k in range(5):
        handles.append(a.barh(j,v[k,i],height=.711,left=base,fc=C[k],ec='white',lw=.68))
        if v[k,i]>=12:centerLabel(a,base+.5*v[k,i],j,f'{v[k,i]:.0f}',8.6)
        base+=v[k,i]
    centerLabel(b,.24,j,f'{tot[i]:.0f}',9.6)
    centerLabel(b,.709,j,f'{v[3:,i].sum():.1f}%',9.55,'center',True)
b.axvline(.457,color='#b9c4ce',lw=.65)
a.axvline(0,ls=':',color='#637281',lw=.76)
a.set_xlabel(yl);b.set_xlabel('Agree or above',fontsize=10)
panelName(b,'n         Positive')
a.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,1.018),columnspacing=.9,handlelength=1.1,handletextpad=.36,borderaxespad=0,fontsize=8.22)
%%
assert(size(D,1)==5 && min(D(:))>=0 && all(D(:)==floor(D(:))) && min(sum(D,1))>0,'Use five levels of counts, with at least one response per item.');
labels={'Strongly disagree','Disagree','Neutral','Agree','Strongly agree'};
if ~isempty(o.groups),labels=condNames(o.groups,5);end
tot=sum(D,1);v=D./tot*100;n=numel(h);[~,idx]=sort(sum(v(4:5,:),1),'descend');
C=[tint(P(2,:),.17);tint(P(2,:),.61);[219 225 230]/255;tint(P(1,:),.61);tint(P(1,:),.17)];
b=rowPair(f,a,n,.11,.62,.042);xlim(a,[-100 100]);rowFrame(a,h(idx),n,false);
xticks(a,-100:25:100);xticklabels(a,compose('%d',abs(-100:25:100)));
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);handles=gobjects(1,5);
for j=1:n
    i=idx(j);base=-sum(v(1:2,i))-.5*v(3,i);
    for k=1:5
        handles(k)=patch(a,base+[0 1 1 0]*v(k,i),j+[-1 -1 1 1]*.3555,C(k,:),'EdgeColor','w','LineWidth',.68);
        if v(k,i)>=12,centerLabel(a,base+.5*v(k,i),j,sprintf('%.0f',v(k,i)),8.6);end
        base=base+v(k,i);
    end
    centerLabel(b,.24,j,sprintf('%.0f',tot(i)),9.6);
    centerLabel(b,.709,j,sprintf('%.1f%%',sum(v(4:5,i))),9.55,'center',true);
end
plot(b,[.457 .457],[.5 n+.5],'Color',[185 196 206]/255,'LineWidth',.65);
plot(a,[0 0],[.5 n+.5],':','Color',[99 114 129]/255,'LineWidth',.76);
xlabel(a,yl);xlabel(b,'Agree or above','FontSize',10);panelName(b,'n         Positive');
lg=doubleLegend(a,handles,labels,5);lg.FontSize=8.22;lg.ItemTokenSize=[10 10];lg.Units='normalized';q=lg.Position;
lg.Position=[a.Position(1)+(a.Position(3)-q(3))/2 .904 q(3:4)];
