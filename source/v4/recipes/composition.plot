@@ stacked_bar marimekko percent_stacked
total=D.sum(0);m,n=D.shape
if np.min(D)<0 or min(total)<=0:raise ValueError('Use nonnegative components with positive totals')
parts=condNames(o["groups"],m,'Part ') if o['groups'] or m!=3 or source is not None else ['Acquisition','Processing','Output']
normed=D/total*100
handles=[]
if KEY=='percent_stacked':
    idx=np.argsort(-total,kind='stable')
    b=rowPair(f,a,n,.11,.51,.04)
    a.set_xlim(0,100);rowFrame(a,[h[j] for j in idx],n,False)
    b.set_xlim(0,max(total)*1.32);rowFrame(b,None,n,False)
    for i,j in enumerate(idx,1):
        base=0
        for k,w in enumerate(normed[:,j]):
            item=a.barh(i,w,left=base,height=.695,color=tint(P[k],.43),ec='white',lw=1)
            if w>=10:centerLabel(a,base+w/2,i,f'{w:.0f}%',9)
            if i==1:handles.append(item)
            base+=w
        b.barh(i,total[j],height=.5,color=tint(P[0],.14),ec=tint(P[0],-.07),lw=.7)
        centerLabel(b,total[j]+max(total)*.03,i,f'{total[j]:.3g}',9.4,'left',True)
    doubleLegend(a,handles,parts,m)
    a.set_xlabel('Share of total (%)');b.set_xlabel(yl);panelName(b,'Total by method')
else:
    mosaic=KEY=='marimekko'
    a.set_position([.098,.167,.862,.694])
    dx=total/total.sum()*n if mosaic else np.full(n,.764)
    xx=np.cumsum(dx)-dx/2 if mosaic else np.arange(n)+.5
    top=100 if mosaic else max(total)
    a.set(xlim=(0,n),ylim=(0,top*1.108))
    for j in range(n):
        base=0
        for k,w in enumerate(normed[:,j] if mosaic else D[:,j]):
            item=a.bar(xx[j],w,width=dx[j],bottom=base,color=tint(P[k],.43),ec='white',lw=1.35)
            if w/top>.066:
                centerLabel(a,xx[j],base+w/2,(f'{w:.0f}%' if mosaic else f'{w:g}'),9.35)
            if j==0:handles.append(item)
            base+=w
        centerLabel(a,xx[j],base+.046*top,f'{total[j]:.4g}',9.55,'center',True)
    a.set_xticks(xx,h,fontsize=9.6)
    a.set_ylabel('Share of total (%)' if mosaic else yl)
    a.set_xlabel('Column width and totals   /   '+yl if mosaic else xl)
    doubleLegend(a,handles,parts,m)
%%
total=sum(D,1);[m,n]=size(D);
assert(min(D(:))>=0 && min(total)>0,'Use nonnegative components with positive totals.');
parts=condNames(o.groups,m,'Part ');
if isempty(o.groups) && m==3 && isempty(source),parts={'Acquisition','Processing','Output'};end
normed=D./total*100;handles=gobjects(1,m);
if strcmp(key,'percent_stacked')
    [~,idx]=sort(total,'descend');b=rowPair(f,a,n,.11,.51,.04);
    xlim(a,[0 100]);rowFrame(a,h(idx),n,false);
    xlim(b,[0 max(total)*1.32]);rowFrame(b,{},n,false);
    for i=1:n
        j=idx(i);base=0;
        for k=1:m
            w=normed(k,j);
            item=patch(a,base+[0 w w 0],i+[-1 -1 1 1]*.3475,tint(P(k,:),.43),'EdgeColor','w','LineWidth',1);
            if w>=10,centerLabel(a,base+w/2,i,sprintf('%.0f%%',w),9);end
            if i==1,handles(k)=item;end
            base=base+w;
        end
        patch(b,[0 1 1 0]*total(j),i+[-1 -1 1 1]*.25,tint(P(1,:),.14),'EdgeColor',tint(P(1,:),-.07),'LineWidth',.7);
        centerLabel(b,total(j)+max(total)*.03,i,sprintf('%.3g',total(j)),9.4,'left',true);
    end
    doubleLegend(a,handles,parts,m);xlabel(a,'Share of total (%)');xlabel(b,yl);panelName(b,'Total by method');
else
    mosaic=strcmp(key,'marimekko');a.Position=[.098 .167 .862 .694];
    dx=.764*ones(1,n);xx=(1:n)-.5;tp=max(total);V=D;
    if mosaic,dx=total/sum(total)*n;xx=cumsum(dx)-dx/2;tp=100;V=normed;end
    xlim(a,[0 n]);ylim(a,[0 tp*1.108]);
    for j=1:n
        base=0;
        for k=1:m
            w=V(k,j);
            item=patch(a,xx(j)+[-1 1 1 -1]*dx(j)*.5,base+[0 0 w w],tint(P(k,:),.43),'EdgeColor','w','LineWidth',1.35);
            if w/tp>.066
                txt=sprintf('%g',w);if mosaic,txt=sprintf('%.0f%%',w);end
                centerLabel(a,xx(j),base+w/2,txt,9.35);
            end
            if j==1,handles(k)=item;end
            base=base+w;
        end
        centerLabel(a,xx(j),base+.046*tp,sprintf('%.4g',total(j)),9.55,'center',true);
    end
    set(a,'XTick',xx,'XTickLabel',h,'TickLabelInterpreter','none','FontSize',9.6);
    if mosaic,ylabel(a,'Share of total (%)');xlabel(a,['Column width and totals   /   ' yl]);else,ylabel(a,yl);xlabel(a,xl);end
    doubleLegend(a,handles,parts,m);
end
@@ waterfall
if D.shape[0]!=1:raise ValueError('Use one row of signed increments')
v=D[0];acc=np.cumsum(v);n=len(v)
a.set_position([.094,.492,.868,.399])
b=f.add_axes([.094,.137,.868,.249])
a.set(xlim=(.5,n+.5),xticks=[],ylim=spanPad(acc,.21))
b.set(xlim=(.5,n+.5),xticks=np.arange(1,n+1),xticklabels=h,ylim=spanPad(np.r_[acc,0],.217))
w=np.ptp(a.get_ylim())
a.plot([.77,1.32],[v[0],v[0]],lw=3.85,color='#3a4955')
centerLabel(a,1,v[0]+.088*w,f'{v[0]:g}',9.4,'center',True)
for j in range(1,n):
    c=P[int(v[j]<0)]
    a.plot([j+.32,j+.68],[acc[j-1]]*2,ls=':',lw=1.2,color='#647785')
    a.bar(j+1,v[j],bottom=acc[j-1],width=.64,fc=tint(c,.23),ec=c,lw=1)
    centerLabel(a,j+1,acc[j]+(.088 if v[j]>=0 else -.088)*w,f'{v[j]:+g}',9.4,'center',True)
b.axhline(0,color='k',lw=.8)
for j,x0 in enumerate(acc,1):
    b.bar(j,x0,width=.64,fc=tint(P[0],.65),ec=tint(P[0],.02),lw=.85)
    centerLabel(b,j,x0+.055*np.ptp(b.get_ylim()),f'{x0:.4g}',9.1)
a.set_ylabel('Running value');b.set_ylabel(yl)
panelName(a,'Step contributions and running totals')
%%
assert(size(D,1)==1,'Use one row of signed increments.');
v=D(1,:);acc=cumsum(v);n=numel(v);
a.Position=[.094 .492 .868 .399];b=axes('Parent',f,'Position',[.094 .137 .868 .249]);hold(b,'on');
set(a,'XLim',[.5 n+.5],'XTick',[],'YLim',spanPad(acc,.21));
set(b,'XLim',[.5 n+.5],'XTick',1:n,'XTickLabel',h,'YLim',spanPad([acc 0],.217),'TickLabelInterpreter','none');
w=diff(ylim(a));
plot(a,[.77 1.32],[v(1) v(1)],'LineWidth',3.85,'Color',[.23 .29 .33]);
centerLabel(a,1,v(1)+.088*w,sprintf('%g',v(1)),9.4,'center',true);
for j=2:n
    c=P(1+(v(j)<0),:);sg=1;if v(j)<0,sg=-1;end
    plot(a,j+[-.68 -.32],[acc(j-1) acc(j-1)],':','LineWidth',1.2,'Color',[.39 .47 .52]);
    patch(a,j+[-1 1 1 -1]*.32,acc(j-1)+[0 0 1 1]*v(j),tint(c,.23),'EdgeColor',c,'LineWidth',1);
    centerLabel(a,j,acc(j)+sg*.088*w,sprintf('%+g',v(j)),9.4,'center',true);
end
plot(b,[.5 n+.5],[0 0],'k-','LineWidth',.8);
for j=1:n
    patch(b,j+[-1 1 1 -1]*.32,[0 0 1 1]*acc(j),tint(P(1,:),.65),'EdgeColor',tint(P(1,:),.02),'LineWidth',.85);
    centerLabel(b,j,acc(j)+.055*diff(ylim(b)),sprintf('%.4g',acc(j)),9.1);
end
ylabel(a,'Running value');ylabel(b,yl);panelName(a,'Step contributions and running totals');
@@ pareto_chart
if D.shape[0]!=1 or np.min(D)<0 or D.sum()<=0:raise ValueError('Use a row of nonnegative counts')
idx=np.argsort(-D[0],kind='stable');V=D[0,idx];n=len(V)
p=100*np.cumsum(V)/V.sum();cut=int(np.argmax(p>=80))+1
a.set_position([.102,.564,.853,.331])
b=f.add_axes([.102,.162,.853,.345])
a.set(xlim=(.5,n+.5),xticks=[],ylim=(0,119),yticks=[0,40,80,100])
b.set(xlim=(.5,n+.5),xticks=np.arange(1,n+1),xticklabels=[h[j] for j in idx],ylim=(0,max(V)*1.245))
a.axhline(80,color='#526477',lw=1,ls='--')
a.plot(np.arange(1,n+1),p,'-o',color=P[0],ms=5.75,mew=1.4,mfc='white',lw=1.95)
a.plot(cut,p[cut-1],'o',ms=7,mfc=P[1],mec=P[1])
for j,v in enumerate(V,1):
    c=P[0] if j<=cut else np.array([.61,.68,.74])
    b.bar(j,v,width=.71,fc=tint(c,.2),ec=tint(c,-.065),lw=.8)
    centerLabel(b,j,v+max(V)*.089,f'{v:g}',9.55,'center',True)
    centerLabel(a,j,p[j-1]+10.8,f'{p[j-1]:.1f}%',9)
a.set_ylabel('Cumulative (%)',fontsize=10);b.set_ylabel(yl)
panelName(a,f'First {cut} of {n} categories account for {p[cut-1]:.1f}%')
%%
assert(size(D,1)==1 && min(D)>=0 && sum(D)>0,'Use a row of nonnegative counts.');
[V,idx]=sort(D,'descend');n=numel(V);p=100*cumsum(V)/sum(V);cut=find(p>=80,1);
a.Position=[.102 .564 .853 .331];b=axes('Parent',f,'Position',[.102 .162 .853 .345]);hold(b,'on');
set(a,'XLim',[.5 n+.5],'XTick',[],'YLim',[0 119],'YTick',[0 40 80 100]);
set(b,'XLim',[.5 n+.5],'XTick',1:n,'XTickLabel',h(idx),'YLim',[0 max(V)*1.245],'TickLabelInterpreter','none');
plot(a,[.5 n+.5],[80 80],'--','Color',[.32 .39 .47],'LineWidth',1);
plot(a,1:n,p,'-o','Color',P(1,:),'MarkerSize',5.75,'MarkerFaceColor','w','LineWidth',1.95);
plot(a,cut,p(cut),'o','MarkerSize',7,'MarkerFaceColor',P(2,:),'MarkerEdgeColor',P(2,:));
for j=1:n
    c=P(1,:);if j>cut,c=[.61 .68 .74];end
    patch(b,j+[-1 1 1 -1]*.355,[0 0 1 1]*V(j),tint(c,.2),'EdgeColor',tint(c,-.065),'LineWidth',.8);
    centerLabel(b,j,V(j)+max(V)*.089,sprintf('%g',V(j)),9.55,'center',true);
    centerLabel(a,j,p(j)+10.8,sprintf('%.1f%%',p(j)),9);
end
ylabel(a,'Cumulative (%)','FontSize',10);ylabel(b,yl);
panelName(a,sprintf('First %d of %d categories account for %.1f%%',cut,n,p(cut)));
