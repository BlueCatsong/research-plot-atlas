@@ network chord arc_links
n=len(h)
if D.shape!=(n,n) or D.min()<0 or not np.allclose(D,D.T) or np.any(D.diagonal()!=0):raise ValueError('Use a symmetric nonnegative matrix with zero diagonal')
strength=D.sum(1);mx=max(1e-9,D.max())
edges=np.argwhere(np.triu(D,1)>0)
t=np.linspace(0,1,101)
if KEY=='arc_links':
    a.set_position([.095,.491,.864,.391]);b=f.add_axes([.095,.139,.864,.263])
    a.set(xlim=(.4,n+.6),xticks=[],yticks=[])
    for i,j in edges:
        x=np.linspace(i+1,j+1,120)
        y=np.sqrt(np.maximum(0,(x-i-1)*(j+1-x)))
        a.plot(x,y,c=tint(P[(i+j)%5],.12),lw=.48+2.6*D[i,j]/mx,alpha=.78)
    a.set_ylim(-.28,max([.65,*[(j-i)*.54 for i,j in edges]])+.15)
    a.scatter(np.arange(1,n+1),np.zeros(n),s=70,fc=P[:n],ec='white',lw=1.05,zorder=4)
    b.bar(np.arange(1,n+1),strength,fc=tint(P[0],.42),ec=P[0],width=.625,lw=.9)
    b.set(xlim=(.4,n+.6),xticks=range(1,n+1),xticklabels=h,ylim=(0,max(strength.max(),1e-9)*1.29))
    for i,v in enumerate(strength):centerLabel(b,i+1,v+.095*strength.max(),f'{v:.2f}',9.3)
    b.set_ylabel('Weight sum',fontsize=10)
    panelName(a,f'{n} nodes   /   {len(edges)} undirected links')
else:
    ring=KEY=='chord'
    a.set_position([.022,.133,.455,.757]);b=f.add_axes([.566,.133,.402,.757])
    a.set_aspect('equal',adjustable='box')
    a.set(xlim=(-1.253,1.253),ylim=(-1.253,1.253),xticks=[],yticks=[])
    ang=np.pi/2-np.arange(n)*2*np.pi/n;xy=np.column_stack((np.cos(ang),np.sin(ang)))
    for i,j in edges:
        z=.9*((1-t[:,None])**2*xy[i]+t[:,None]**2*xy[j]) if ring else .94*((1-t[:,None])*xy[i]+t[:,None]*xy[j])
        a.plot(*z.T,color=tint(P[i] if ring else P[0],.64-.44*D[i,j]/mx),lw=.42+2.62*D[i,j]/mx,alpha=.8)
    for i in range(n):
        if ring:
            theta=np.rad2deg(ang[i])
            a.add_patch(Wedge((0,0),1,theta-145/n,theta+145/n,width=.103,fc=P[i],ec='white',lw=.92,zorder=4))
            centerLabel(a,*(1.119*xy[i]),h[i],9.3,'center',True)
        else:
            a.plot(*(.94*xy[i]),'o',mfc=tint(P[0],.94-.49*strength[i]/max(1e-9,max(strength))),mec=tint(P[0],-.25),ms=24,mew=1.15,zorder=5)
            centerLabel(a,*(.94*xy[i]),h[i],8.75,'center',True)
    panelName(a,'Weighted connections')
    a.set_xlabel(f'{n} nodes   /   {len(edges)} undirected links',fontsize=10)
    if ring:
        idx=np.argsort(-strength,kind='stable')
        b.set_xlim(0,max(1e-8,max(strength))*1.32)
        rowFrame(b,[h[j] for j in idx],n,False)
        for i,j in enumerate(idx,1):
            b.barh(i,strength[j],height=.549,fc=tint(P[j],.31),ec=tint(P[j],-.115),lw=.8)
            centerLabel(b,strength[j]+.045*max(strength),i,f'{strength[j]:.2f}',9.4,'left')
        panelName(b,'Node strength');b.set_xlabel('Sum of incident weights',fontsize=10)
    else:
        b.set(xticks=range(1,n+1),yticks=range(1,n+1),xticklabels=h,yticklabels=h,xlim=(.5,n+.5),ylim=(n+.5,.5))
        b.tick_params(length=0,pad=5,labelsize=8.75)
        for i in range(n):
            for j in range(n):
                v=D[i,j];col=tint(P[0],.965-.53*v/mx)
                b.add_patch(Rectangle((j+.5,i+.5),1,1,ec='white',fc=col,lw=.85))
                if v>0:centerLabel(b,j+1,i+1,f'{v:.2f}',min(9.4,84/n))
        panelName(b,'Adjacency weights');b.set_xlabel('Empty cells = no link',fontsize=10)
%%
n=numel(h);assert(isequal(size(D),[n n]) && min(D(:))>=0 && max(abs(D-D'),[],'all')<1e-8 && all(diag(D)==0),'Use a symmetric nonnegative matrix with zero diagonal.');
strength=sum(D,2);mx=max(1e-9,max(D(:)));[left,right]=find(triu(D,1)>0);
t=linspace(0,1,101)';links=numel(left);
if strcmp(key,'arc_links')
    a.Position=[.095 .491 .864 .391];b=axes('Parent',f,'Position',[.095 .139 .864 .263]);hold(b,'on');
    set(a,'XLim',[.4 n+.6],'XTick',[],'YTick',[]);
    for k=1:links
        i=left(k);j=right(k);x=linspace(i,j,120);y=sqrt(max(0,(x-i).*(j-x)));
        plot(a,x,y,'Color',tint(P(mod(i+j-2,5)+1,:),.22),'LineWidth',.48+2.6*D(i,j)/mx);
    end
    ylim(a,[-.28 max([.65;(right-left)*.54])+.15]);
    scatter(a,1:n,zeros(1,n),70,P(1:n,:),'filled','MarkerEdgeColor','w','LineWidth',1.05);
    bar(b,1:n,strength,.625,'FaceColor',tint(P(1,:),.42),'EdgeColor',P(1,:),'LineWidth',.9);
    set(b,'XLim',[.4 n+.6],'XTick',1:n,'XTickLabel',h,'YLim',[0 max(max(strength),1e-9)*1.29],'TickLabelInterpreter','none');
    for i=1:n,centerLabel(b,i,strength(i)+.095*max(strength),sprintf('%.2f',strength(i)),9.3);end
    ylabel(b,'Weight sum','FontSize',10);panelName(a,sprintf('%d nodes   /   %d undirected links',n,links));
else
    ring=strcmp(key,'chord');
    a.Position=[.022 .133 .455 .757];b=axes('Parent',f,'Position',[.566 .133 .402 .757]);hold(b,'on');
    set(a,'DataAspectRatio',[1 1 1],'XLim',[-1.253 1.253],'YLim',[-1.253 1.253],'XTick',[],'YTick',[]);
    ang=pi/2-(0:n-1)'*2*pi/n;xy=[cos(ang) sin(ang)];
    for k=1:links
        i=left(k);j=right(k);c=P(1,:);z=.94*((1-t)*xy(i,:)+t*xy(j,:));
        if ring,z=.9*((1-t).^2*xy(i,:)+t.^2*xy(j,:));c=P(i,:);end
        plot(a,z(:,1),z(:,2),'Color',tint(c,.68-.44*D(i,j)/mx),'LineWidth',.42+2.62*D(i,j)/mx);
    end
    for i=1:n
        if ring
            theta=rad2deg(ang(i));phi=linspace(theta-145/n,theta+145/n,40);
            patch(a,[cosd(phi) .897*fliplr(cosd(phi))],[sind(phi) .897*fliplr(sind(phi))],P(i,:),'EdgeColor','w','LineWidth',.92);
            centerLabel(a,1.119*xy(i,1),1.119*xy(i,2),h{i},9.3,'center',true);
        else
            plot(a,.94*xy(i,1),.94*xy(i,2),'o','MarkerFaceColor',tint(P(1,:),.94-.49*strength(i)/max(1e-9,max(strength))),'MarkerEdgeColor',tint(P(1,:),-.25),'MarkerSize',24,'LineWidth',1.15);
            centerLabel(a,.94*xy(i,1),.94*xy(i,2),h{i},8.75,'center',true);
        end
    end
    panelName(a,'Weighted connections');xlabel(a,sprintf('%d nodes   /   %d undirected links',n,links),'FontSize',10);
    if ring
        [~,idx]=sort(strength,'descend');xlim(b,[0 max(1e-8,max(strength))*1.32]);rowFrame(b,h(idx),n,false);
        for i=1:n
            j=idx(i);patch(b,[0 1 1 0]*strength(j),i+[-1 -1 1 1]*.2745,tint(P(j,:),.31),'EdgeColor',tint(P(j,:),-.115),'LineWidth',.8);
            centerLabel(b,strength(j)+.045*max(strength),i,sprintf('%.2f',strength(j)),9.4,'left');
        end
        panelName(b,'Node strength');xlabel(b,'Sum of incident weights','FontSize',10);
    else
        set(b,'XTick',1:n,'YTick',1:n,'XTickLabel',h,'YTickLabel',h,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','TickLength',[0 0],'FontSize',8.75,'TickLabelInterpreter','none');
        for i=1:n
            for j=1:n
                v=D(i,j);col=tint(P(1,:),.965-.53*v/mx);
                rectangle(b,'Position',[j-.5 i-.5 1 1],'EdgeColor','w','FaceColor',col,'LineWidth',.85);
                if v>0,centerLabel(b,j,i,sprintf('%.2f',v),min(9.4,84/n));end
            end
        end
        panelName(b,'Adjacency weights');xlabel(b,'Empty cells = no link','FontSize',10);
    end
end
