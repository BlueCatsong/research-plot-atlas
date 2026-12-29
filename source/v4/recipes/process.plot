@@ step_plot interval_timeline
step=KEY=='step_plot'
if step:
    x,y=D.T
    if np.min(np.diff(x))<=0:raise ValueError('Use increasing time')
    durations=np.diff(x);n=len(durations);labels=condNames(o['names'],n,'S')
    avg=np.average(y[:-1],weights=durations)
    a.set_position([.095,.16,.485,.70]);b=f.add_axes([.702,.16,.264,.70])
    a.step(x,y,where='post',c=P[0],lw=2)
    a.scatter(x,y,s=32,ec=P[0],fc='white',lw=1.37,zorder=3)
    low,high=spanPad(y,.15);a.set_ylim(low,high)
    for j,v in enumerate(y[:-1]):
        a.fill_between(x[j:j+2],avg,v,color=tint(P[int(v<avg)],.76),lw=0,zorder=0)
        centerLabel(a,x[j]+durations[j]/2,v+.056*(high-low)*(1 if v>=avg else -1),labels[j],8.85)
    a.axhline(avg,c='#3c4a56',ls='--',lw=1.15);axes_label(a,xl,yl)
    panelName(a,f'Time-weighted mean   {avg:.2f}')
else:
    durations=D[:,1]-D[:,0];n=len(D);labels=[]
    b=rowPair(f,a,n,.114,.515,.039)
    names=condNames(o['names'],n,'Task ')
    a.set_xlim(spanPad(D,.12));rowFrame(a,names,n)
    for j,(start,end) in enumerate(D,1):
        c=P[0] if j%2 else P[2]
        a.barh(j,end-start,left=start,height=.477,fc=tint(c,.35),ec=c,lw=.82)
        a.plot([start,end],[j,j],ls='none',marker='|',ms=9.5,color=c,mew=1.3)
        centerLabel(a,start-.022*np.ptp(D),j,f'{start:.2f}',8.8,'right')
        centerLabel(a,end+.022*np.ptp(D),j,f'{end:.2f}',8.8,'left')
    a.set_xlabel(xl);panelName(a,'Start and end times')
if durations.min()<=0:raise ValueError('Use positive durations')
values=durations*y[:-1] if step else durations
span=max(max(abs(values)),1e-10)
b.set_xlim(min(0,values.min()*1.47),max(0,values.max())+.425*span);rowFrame(b,labels,n)
for j,d in enumerate(values,1):
    b.barh(j,d,height=.48,color=tint(P[0],.24),ec=P[0],lw=.75)
    centerLabel(b,d+(.036 if d>=0 else -.036)*span,j,f'{d:.3g}',9.25,'left' if d>=0 else 'right')
b.set_xlabel('Value × duration' if step else xl);panelName(b,'Integrated command' if step else 'Duration')
%%
step=strcmp(key,'step_plot');
if step
    x=D(:,1);y=D(:,2);durations=diff(x);n=numel(durations);labels=condNames(o.names,n,'S');
    assert(min(durations)>0,'Use increasing time.');
    avg=sum(y(1:end-1).*durations)/sum(durations);
    a.Position=[.095 .16 .485 .70];b=axes('Parent',f,'Position',[.702 .16 .264 .70]);hold(b,'on');
    lim=spanPad(y,.15);ylim(a,lim);xlim(a,spanPad(x,.045));
    for j=1:n
        v=y(j);sg=1;if v<avg,sg=-1;end
        patch(a,x([j j+1 j+1 j]),[avg avg v v],tint(P(1+(v<avg),:),.76),'EdgeColor','none');
        centerLabel(a,x(j)+durations(j)/2,v+.056*diff(lim)*sg,labels{j},8.85);
    end
    [xx,yy]=stepCoords(x,y);plot(a,xx,yy,'-','Color',P(1,:),'LineWidth',2);
    scatter(a,x,y,32,'MarkerEdgeColor',P(1,:),'MarkerFaceColor','w','LineWidth',1.37);
    plot(a,xlim(a),[avg avg],'--','Color',[60 74 86]/255,'LineWidth',1.15);
    labelAxes(a,xl,yl);panelName(a,sprintf('Time-weighted mean   %.2f',avg));
else
    durations=D(:,2)-D(:,1);n=size(D,1);labels={};b=rowPair(f,a,n,.114,.515,.039);
    names=condNames(o.names,n,'Task ');xlim(a,spanPad(D,.12));rowFrame(a,names,n);w=max(D(:))-min(D(:));
    for j=1:n
        c=P(1+2*(mod(j,2)==0),:);st=D(j,1);en=D(j,2);
        patch(a,[st en en st],j+[-1 -1 1 1]*.2385,tint(c,.35),'EdgeColor',c,'LineWidth',.82);
        for val=[st en],plot(a,[val val],j+[-.174 .174],'Color',c,'LineWidth',1.3);end
        centerLabel(a,st-.022*w,j,sprintf('%.2f',st),8.8,'right');
        centerLabel(a,en+.022*w,j,sprintf('%.2f',en),8.8,'left');
    end
    xlabel(a,xl);panelName(a,'Start and end times');
end
assert(min(durations)>0,'Use positive durations.');
values=durations;if step,values=durations.*y(1:end-1);end
span=max(max(abs(values)),1e-10);
xlim(b,[min(0,min(values)*1.47) max(0,max(values))+.425*span]);rowFrame(b,labels,n);
for j=1:n
    v=values(j);patch(b,[0 v v 0],j+[-1 -1 1 1]*.24,tint(P(1,:),.24),'EdgeColor',P(1,:),'LineWidth',.75);
    sg=1;ha='left';if v<0,sg=-1;ha='right';end
    centerLabel(b,v+.036*span,j,sprintf('%.3g',v),9.25,ha);
end
if step,xlabel(b,'Value × duration');panelName(b,'Integrated command');else,xlabel(b,xl);panelName(b,'Duration');end
@@ event_raster
G=np.unique(D[:,0]);n=len(G);x=D[:,1];bound=spanPad(x,.035)
a.set_position([.088,.146,.622,.516])
b=f.add_axes([.746,.146,.219,.516])
c=f.add_axes([.088,.708,.622,.214])
a.set_xlim(bound);rowFrame(a,[f'{v:g}' for v in G],n)
tot=[np.sum(D[:,0]==v) for v in G]
b.set_xlim(0,1.33*max(tot));rowFrame(b,None,n)
for i,g in enumerate(G,1):
    z=x[D[:,0]==g];rgb=P[(i-1)%4]
    a.vlines(z,i-.295,i+.295,lw=1.48,color=rgb)
    b.barh(i,len(z),height=.53,ec=rgb,fc=tint(rgb,.23),lw=.8)
    centerLabel(b,len(z)+.053*max(tot),i,str(len(z)),9.25,'left')
c.hist(x,bins=np.linspace(*bound,19),color=tint(P[0],.35),ec='white',lw=.8)
c.set(xlim=bound,xticks=[]);c.set_ylabel('Count',fontsize=9.6)
axes_label(a,xl,yl);b.set_xlabel('Count per trial',fontsize=10)
b.text(.5,1.218,f'{len(x)} events',ha='center',va='center',fontsize=12.1,fontweight='bold',transform=b.transAxes)
b.text(.5,1.107,f'{np.mean(tot):.1f} per trial',ha='center',va='center',fontsize=10.2,transform=b.transAxes)
%%
G=unique(D(:,1));n=numel(G);x=D(:,2);bound=spanPad(x,.035);
a.Position=[.088 .146 .622 .516];b=axes('Parent',f,'Position',[.746 .146 .219 .516]);hold(b,'on');
c=axes('Parent',f,'Position',[.088 .708 .622 .214]);hold(c,'on');
xlim(a,bound);rowFrame(a,cellstr(compose('%g',G)),n);
tot=arrayfun(@(g)sum(D(:,1)==g),G);xlim(b,[0 1.33*max(tot)]);rowFrame(b,{},n);
for i=1:n
    z=x(D(:,1)==G(i));rgb=P(mod(i-1,4)+1,:);
    plot(a,[z z]',repmat(i+[-.295;.295],1,numel(z)),'Color',rgb,'LineWidth',1.48);
    patch(b,[0 1 1 0]*numel(z),i+[-1 -1 1 1]*.265,tint(rgb,.23),'EdgeColor',rgb,'LineWidth',.8);
    centerLabel(b,numel(z)+.053*max(tot),i,sprintf('%d',numel(z)),9.25,'left');
end
histogram(c,x,linspace(bound(1),bound(2),19),'FaceColor',tint(P(1,:),.35),'FaceAlpha',1,'EdgeColor','w','LineWidth',.8);
xlim(c,bound);xticks(c,[]);ylabel(c,'Count','FontSize',9.6);
labelAxes(a,xl,yl);xlabel(b,'Count per trial','FontSize',10);
text(b,.5,1.218,sprintf('%d events',numel(x)),'Units','normalized','HorizontalAlignment','center','VerticalAlignment','middle','FontWeight','bold','FontSize',12.1);
text(b,.5,1.107,sprintf('%.1f per trial',mean(tot)),'Units','normalized','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10.2);
@@ rank_trace stagger_step
x=D[:,0];Y=D[:,1:];m=Y.shape[1];rank=KEY=='rank_trace'
a.set_position([.113,.465,.841,.374]);b=f.add_axes([.113,.137,.841,.279])
if rank:
    Z=1+np.argsort(np.argsort(-Y,axis=1,kind='stable'),axis=1,kind='stable')
    a.set(yticks=range(1,m+1),ylim=(m+.4,.6));a.set_ylabel('Rank (1 = highest)')
    b.set_ylabel(yl);U=Y
    o['marks']=len(x)
else:
    Z=Y;U=np.vstack([np.zeros((1,m)),np.diff(Y,axis=0)])
    b.axhline(0,lw=.91,c='#545f6a');a.set_ylabel(yl);b.set_ylabel('Change')
handles=[]
for i,v in enumerate(Z.T):
    if rank:
        handles.append(trace(a,x,v,i,h[i+1],True,lw=1.65,ms=5.25))
        trace(b,x,U[:,i],i,None,True,lw=1.46,ms=4.1)
    else:
        xx,yy=stepCoords(x,v);handles.append(trace(a,xx,yy,i,h[i+1],False))
        changes=np.flatnonzero(U[:,i])
        a.scatter(x[changes],v[changes],fc='white',ec=P[i],lw=1.45,s=30,zorder=4)
        gap=.55*min(np.diff(x))/m
        pts=x[changes]+(i-(m-1)/2)*gap
        b.bar(pts,U[changes,i],width=gap*.918,ec=P[i],fc=tint(P[i],.22),lw=.88)
for ax in (a,b):
    ax.set_xlim(spanPad(x,.046));ax.grid(axis='y',lw=.51)
a.tick_params(axis='x',labelbottom=False);b.set_xlabel(xl)
doubleLegend(a,handles,h[1:],min(m,5))
%%
x=D(:,1);Y=D(:,2:end);m=size(Y,2);ranking=strcmp(key,'rank_trace');
a.Position=[.113 .465 .841 .374];b=axes('Parent',f,'Position',[.113 .137 .841 .279]);hold(b,'on');
if ranking
    [~,idx]=sort(Y,2,'descend');[~,Z]=sort(idx,2);
    set(a,'YTick',1:m,'YLim',[.6 m+.4],'YDir','reverse');ylabel(a,'Rank (1 = highest)');ylabel(b,yl);U=Y;o.marks=numel(x);
else
    Z=Y;U=[zeros(1,m);diff(Y,1,1)];
    plot(b,spanPad(x,.046),[0 0],'-','LineWidth',.91,'Color',[.33 .37 .42]);ylabel(a,yl);ylabel(b,'Change');
end
handles=gobjects(1,m);
for i=1:m
    v=Z(:,i);
    if ranking
        handles(i)=drawLine(a,x,v,i,h{i+1},true,'LineWidth',1.65,'MarkerSize',5.25);
        drawLine(b,x,U(:,i),i,'',true,'LineWidth',1.46,'MarkerSize',4.1);
    else
        [xx,yy]=stepCoords(x,v);handles(i)=drawLine(a,xx,yy,i,h{i+1},false);
        changes=find(U(:,i)~=0);
        scatter(a,x(changes),v(changes),30,'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'LineWidth',1.45);
        gap=.55*min(diff(x))/m;
        for j=reshape(changes,1,[])
            pt=x(j)+(i-(m+1)/2)*gap;patch(b,pt+[-1 1 1 -1]*gap*.459,[0 0 1 1]*U(j,i),tint(P(i,:),.22),'EdgeColor',P(i,:),'LineWidth',.88);
        end
    end
end
for ax=[a b],xlim(ax,spanPad(x,.046));set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
xticklabels(a,{});xlabel(b,xl);doubleLegend(a,handles,h(2:end),min(m,5));
