@@ triangular_heatmap bubble_corr
n=len(h);bubble=KEY=='bubble_corr'
if np.any(np.ptp(D,axis=0)<=0):raise ValueError("Correlation needs nonconstant columns")
R=np.corrcoef(D.T)
T=(D-D.min(0))/np.ptp(D,axis=0)
a.set_position([.125,.133,.83,.771])
if bubble:a.set_aspect('equal',adjustable='box')
a.set(xlim=(.5,n+.5),ylim=(n+.5,.5),xticks=range(1,n+1),xticklabels=h,yticks=range(1,n+1),yticklabels=h)
a.tick_params(length=0,pad=6,labelsize=9.75);a.grid(False)
for i in range(n):
    for j in range(n):
        v=R[i,j];col=P[int(v<0)]
        gridcolor='#c9d4df'
        x=j+1;y=i+1
        a.add_patch(Rectangle((x-.5,y-.5),1,1,ec=gridcolor,fc=tint(col,.98-.6*abs(v)) if i>j and not bubble else '#ffffff',lw=.72))
        if i==j:
            cnt,edges=np.histogram(T[:,i],bins=12,range=(0,1))
            a.bar(x-.425+np.arange(12)*.85/12,.72*cnt/max(cnt),width=.062,bottom=y+.365-.72*cnt/max(cnt),align='edge',fc=tint(P[0],.37),ec='none')
        elif i>j and bubble:
            ang=np.linspace(0,2*np.pi,100);rad=.42*np.sqrt(abs(v))
            a.fill(x+rad*np.cos(ang),y+rad*np.sin(ang),fc=tint(col,.62-.51*abs(v)),ec=tint(col,-.07),lw=.8)
        elif i<j and not bubble:
            a.scatter(x-.418+.836*T[:,j],y+.418-.836*T[:,i],s=4.4,fc=col,alpha=.53,ec='none',zorder=2)
        else:centerLabel(a,x,y,f'{v:+.2f}',min(12.4,59/n),'center',abs(v)>.7)
panelName(a,'Pearson r   /   area = |r|   /   marginal distributions' if bubble else 'Pearson r   /   marginal distributions and paired observations')
a.set_xlabel(f'{len(D)} observations   /   columns versus rows',fontsize=10.3)
%%
n=numel(h);bubble=strcmp(key,'bubble_corr');
assert(all(max(D,[],1)>min(D,[],1)),'Correlation needs nonconstant columns.');
R=corrcoef(D);T=(D-min(D,[],1))./(max(D,[],1)-min(D,[],1));
a.Position=[.125 .133 .83 .771];set(a,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:n,'XTickLabel',h,'YTick',1:n,'YTickLabel',h,'TickLength',[0 0],'TickLabelInterpreter','none','FontSize',9.75);grid(a,'off');
if bubble,daspect(a,[1 1 1]);end
for i=1:n
    for j=1:n
        v=R(i,j);col=P(1+(v<0),:);fc=[1 1 1];
        if i>j && ~bubble,fc=tint(col,.98-.6*abs(v));end
        rectangle(a,'Position',[j-.5 i-.5 1 1],'EdgeColor',[201 212 223]/255,'FaceColor',fc,'LineWidth',.72);
        if i==j
            cnt=histcounts(T(:,i),linspace(0,1,13));y=.72*cnt/max(cnt);
            for k=1:12
                x=j-.425+(k-1)*.85/12;
                patch(a,x+[0 .062 .062 0],i+.365-[0 0 y(k) y(k)],tint(P(1,:),.37),'EdgeColor','none');
            end
        elseif i>j && bubble
            ang=linspace(0,2*pi,100);rad=.42*sqrt(abs(v));
            patch(a,j+rad*cos(ang),i+rad*sin(ang),tint(col,.62-.51*abs(v)),'EdgeColor',tint(col,-.07),'LineWidth',.8);
        elseif i<j && ~bubble
            scatter(a,j-.418+.836*T(:,j),i+.418-.836*T(:,i),4.4,'MarkerFaceColor',col,'MarkerFaceAlpha',.53,'MarkerEdgeColor','none');
        else
            centerLabel(a,j,i,sprintf('%+.2f',v),min(12.4,59/n),'center',abs(v)>.7);
        end
    end
end
if bubble,panelName(a,'Pearson r   /   area = |r|   /   marginal distributions');
else,panelName(a,'Pearson r   /   marginal distributions and paired observations');end
xlabel(a,sprintf('%d observations   /   columns versus rows',size(D,1)),'FontSize',10.3);
@@ rad_box
if D.min()<0 or D.max()<=0:raise ValueError("Use nonnegative repeated measurements")
b=radarPair(f,a);x,y=webFrame(a,h,1);n=len(h)
q=np.quantile(D,[.25,.5,.75],axis=0);limit=D.max()*1.035
for j in range(n):
    ang=90-360*j/n
    a.add_patch(Wedge((0,0),q[2,j]/limit,ang-140/n,ang+140/n,width=(q[2,j]-q[0,j])/limit,fc=tint(P[0],.32),ec=P[0],lw=1))
webTrace(a,x,y,q[1]/limit,P[1],0,False)
a.set_xlabel(f'Radius   /   0 to {limit:.2f}   /   {yl}',fontsize=9.6)
panelName(a,'Median profile and middle 50%')
b.set_xlim(spanPad(D,.048));rowFrame(b,h,n)
for j,v in enumerate(D.T):
    b.scatter(v,j+1+swarm(v,.204),fc=tint(P[0],.56),ec='none',s=9)
    b.plot(q[[0,2],j],[j+1]*2,c=P[0],lw=3.1)
    b.plot(q[1,j],j+1,'o',ms=4.4,mfc=P[1],mec='white',mew=.6)
b.set_xlabel(yl);panelName(b,'Trials and quartiles')
%%
assert(min(D(:))>=0 && max(D(:))>0,'Use nonnegative repeated measurements.');
b=radarPair(f,a);[x,y]=webFrame(a,h,1);n=numel(h);
q=sampleQuant(D,[.25 .5 .75]);limit=max(D(:))*1.035;
for j=1:n
    ang=90-360*(j-1)/n;t=linspace(ang-140/n,ang+140/n,24);
    patch(a,[q(3,j)*cosd(t) q(1,j)*fliplr(cosd(t))]/limit,[q(3,j)*sind(t) q(1,j)*fliplr(sind(t))]/limit,tint(P(1,:),.32),'EdgeColor',P(1,:),'LineWidth',1);
end
webTrace(a,x,y,q(2,:)/limit,P(2,:),1,false);
xlabel(a,sprintf('Radius   /   0 to %.2f   /   %s',limit,yl),'FontSize',9.6);
panelName(a,'Median profile and middle 50%');xlim(b,spanPad(D,.048));rowFrame(b,h,n);
for j=1:n
    v=D(:,j);scatter(b,v,j+swarm(v,.204),9,'MarkerFaceColor',tint(P(1,:),.56),'MarkerEdgeColor','none');
    plot(b,q([1 3],j),[j j],'Color',P(1,:),'LineWidth',3.1);
    plot(b,q(2,j),j,'o','MarkerSize',4.4,'MarkerFaceColor',P(2,:),'MarkerEdgeColor','w','LineWidth',.6);
end
xlabel(b,yl);panelName(b,'Trials and quartiles');
