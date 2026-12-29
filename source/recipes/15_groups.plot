@@ pie donut sunburst treemap waffle
z=D[0]/D[0].sum();n=len(z);a.set_aspect('equal');a.grid(False)
if KEY in ('pie','donut'):
    w=.39 if KEY=='donut' else 1.
    lab=[f'{name}   {v*100:.0f}%' for name,v in zip(h,z)]
    a.pie(z,startangle=90,counterclock=False,labels=lab,colors=P[:n],wedgeprops=dict(width=w,lw=1.6,ec='white'),labeldistance=1.09)
    if w<1:a.text(0,0,f'{D.sum():g}',ha='center',va='center',weight='bold',fontsize=18)
elif KEY=='sunburst':
    parent=z.reshape(-1,2).sum(1)
    for values,radius,width,colors,labels in [(parent,.65,.395,P[:4],['A','B','C','D']),(z,1,.35,[tint(P[i//2],.27+.33*(i%2)) for i in range(n)],h)]:
        a.pie(values,radius=radius,colors=colors,wedgeprops=dict(width=width,lw=1.3,ec='white'),startangle=90,counterclock=False)
        mid=np.pi/2-2*np.pi*(np.cumsum(values)-values/2)
        for i,t in enumerate(mid):
            rho=.456 if radius<1 else (1.13+.135*(i%2) if values[i]<.055 else 1.11)
            a.text(rho*np.cos(t),rho*np.sin(t),labels[i],fontsize=10,weight='bold',color='white' if radius<1 else ink,ha='center',va='center')
elif KEY=='treemap':
    start=0
    for i in [0,2]:
        width=z[i]+z[i+1];bottom=0
        for j in (i,i+1):
            height=z[j]/width
            a.add_patch(Rectangle((start,bottom),width*1.62,height,fc=P[j],ec='white',lw=2.1))
            color='white' if P[j]@[.299,.587,.114]<.58 else ink
            a.text(start+width*.81,bottom+height*.5,h[j]+f'\n{100*z[j]:.0f}%',ha='center',va='center',color=color,weight='bold',fontsize=11)
            bottom+=height
        start+=width*1.62
    a.set(xlim=(0,1.62),ylim=(0,1))
else:
    # Largest-remainder rounding preserves exactly 100 tiles.
    counts=np.floor(z*100).astype(int)
    counts[np.argsort(-(100*z-counts))[:100-counts.sum()]]+=1
    for i,j in enumerate(np.repeat(np.arange(n),counts)):
        a.add_patch(Rectangle((i%10,9-i//10),.875,.875,color=P[j],lw=0))
    for i,v in enumerate(counts):
        a.add_patch(Rectangle((11,8-i*2),.79,.79,color=P[i],lw=0))
        a.text(12.3,8.37-i*2,h[i]+f'   {v}%',va='center')
    a.set(xlim=(0,15.8),ylim=(0,10))
if KEY in ('pie','donut'):a.set(xlim=(-1.7,1.7),ylim=(-1.32,1.32))
if KEY=='sunburst':a.set(xlim=(-1.45,1.45),ylim=(-1.4,1.4))
if KEY=='waffle':a.set(xlim=(-.3,16.5),ylim=(-.35,10.25))
a.axis('off')
%%
z=D(1,:)/sum(D(1,:));n=numel(z);axis(a,'equal');axis(a,'off');
if ismember(key,{'pie','donut','sunburst'})
    isSun=strcmp(key,'sunburst');isDonut=strcmp(key,'donut');
    for layer=1:1+isSun
        val=z;rad=1;inner=0;colors=P(1:n,:);labs=h;labelR=1.20;
        if isDonut,inner=.61;end
        if isSun && layer==1
            val=sum(reshape(z,2,[]),1);rad=.65;inner=.255;labs={'A','B','C','D'};labelR=.454;
        elseif isSun
            inner=.65;labelR=1.12;
            for i=1:n,colors(i,:)=tint(P(ceil(i/2),:),.27+.33*mod(i-1,2));end
        end
        edges=pi/2-2*pi*[0 cumsum(val)];
        for i=1:numel(val)
            t=linspace(edges(i),edges(i+1),100);mid=mean(t);
            patch(a,[rad*cos(t) inner*cos(fliplr(t))],[rad*sin(t) inner*sin(fliplr(t))],colors(i,:),'EdgeColor','w','LineWidth',1.5);
            label=labs{i};tc=ink;
            if ~isSun,label=sprintf('%s   %.0f%%',labs{i},val(i)*100);end
            if isSun && layer==1,tc=[1 1 1];end
            rho=labelR;if isSun && layer==2 && val(i)<.055,rho=1.13+.135*mod(i-1,2);end
            text(a,rho*cos(mid),rho*sin(mid),label,'HorizontalAlignment','center','FontWeight','bold','Color',tc,'FontSize',10);
        end
    end
    if isDonut,text(a,0,0,num2str(sum(D,'all')),'HorizontalAlignment','center','FontWeight','bold','FontSize',18);end
    xlim(a,[-1.72 1.72]);ylim(a,[-1.4 1.4]);
elseif strcmp(key,'treemap')
    start=0;
    for i=[1 3]
        width=z(i)+z(i+1);bottom=0;
        for j=[i i+1]
            height=z(j)/width;
            rectangle(a,'Position',[start bottom width*1.62 height],'FaceColor',P(j,:),'EdgeColor','w','LineWidth',2.1);
            tc=[1 1 1];if P(j,:)*[.299;.587;.114]>.58,tc=ink;end
            text(a,start+width*.81,bottom+height*.5,sprintf('%s\n%.0f%%',h{j},100*z(j)),'Color',tc,'HorizontalAlignment','center','FontWeight','bold');
            bottom=bottom+height;
        end
        start=start+width*1.62;
    end
    xlim(a,[0 1.62]);ylim(a,[0 1]);
else
    counts=floor(z*100);[~,ord]=sort(z*100-counts,'descend');ix=ord(1:100-sum(counts));counts(ix)=counts(ix)+1;
    groups=repelem(1:n,counts);
    for i=0:99,rectangle(a,'Position',[mod(i,10) 9-floor(i/10) .875 .875],'FaceColor',P(groups(i+1),:),'EdgeColor','none');end
    for i=1:n
        rectangle(a,'Position',[11 10-i*2 .79 .79],'FaceColor',P(i,:),'EdgeColor','none');
        text(a,12.3,10.37-i*2,sprintf('%s   %d%%',h{i},counts(i)));
    end
    xlim(a,[0 15.8]);ylim(a,[0 10]);
end
@@ network chord arc_links
n=len(D);theta=np.pi/2-2*np.pi*np.arange(n)/n
xy=np.column_stack([np.cos(theta),np.sin(theta)])
if KEY=='network':
    # Deterministic force-directed relaxation with weight-dependent springs.
    for it in range(140):
        delta=xy[:,None,:]-xy[None,:,:]
        dist=np.maximum(np.linalg.norm(delta,axis=2),.08)
        force=(delta*(.40/dist**2-D*dist)[:,:,None]).sum(1)
        xy+=.035*force/(1+np.linalg.norm(force,axis=1)[:,None])
        xy-=xy.mean(0)
    xy-=.5*(xy.min(0)+xy.max(0))
    xy/=np.maximum(np.max(abs(xy),axis=0),1.e-8)
elif KEY=='arc_links':xy=np.column_stack([np.arange(n),np.zeros(n)])
t=np.linspace(0,1,90)[:,None]
for i,j in zip(*np.where(np.triu(D,1)>0)):
    if KEY=='arc_links':
        q=np.pi*(1-t.ravel());u=(i+j)/2+(j-i)*np.cos(q)/2;v=(j-i)*np.sin(q)/2;color=P[i]
    else:
        uv=(1-t)*xy[i]+t*xy[j] if KEY=='network' else (1-t)**2*xy[i]+t**2*xy[j]
        u,v=uv.T;color=grey if KEY=='network' else P[i]
    a.plot(u,v,c=color,lw=.54+3.5*D[i,j],alpha=.52,solid_capstyle='round')
for i,(u,v) in enumerate(xy):
    if KEY=='chord':
        ang=np.linspace(theta[i]-.8*np.pi/n,theta[i]+.8*np.pi/n,40)
        a.plot(np.cos(ang),np.sin(ang),lw=10,c=P[i],solid_capstyle='butt')
        a.text(1.16*u,1.16*v,h[i],ha='center',va='center',weight='bold')
    elif KEY=='arc_links':
        a.scatter(u,v,s=122,fc=[P[i]],ec='white',lw=1.2,zorder=4)
        a.text(u,v-.34,h[i],ha='center',va='center')
    else:
        a.scatter(u,v,s=425+74*D[i].sum(),fc=[P[i]],ec='white',lw=1.25,zorder=4)
        a.text(u,v,h[i],ha='center',va='center',weight='bold',color='white' if P[i]@[.299,.587,.114]<.58 else ink,fontsize=9,zorder=5)
a.set_aspect('equal');a.margins(.17)
if KEY=='arc_links':a.set_ylim(-.65,n*.53)
if KEY=='chord':a.set(xlim=(-1.34,1.34),ylim=(-1.32,1.32))
a.axis('off')
%%
n=size(D,1);theta=pi/2-2*pi*(0:n-1)'/n;xy=[cos(theta) sin(theta)];
if strcmp(key,'network')
    for it=1:140
        dx=xy(:,1)-xy(:,1)';dy=xy(:,2)-xy(:,2)';dist=max(hypot(dx,dy),.08);
        scale=.40./dist.^2-D.*dist;force=[sum(dx.*scale,2) sum(dy.*scale,2)];
        xy=xy+.035*force./(1+sqrt(sum(force.^2,2)));xy=xy-mean(xy,1);
    end
    xy=xy-.5*(max(xy,[],1)+min(xy,[],1));
    xy=xy./max(max(abs(xy),[],1),1e-8);
elseif strcmp(key,'arc_links')
    xy=[(0:n-1)' zeros(n,1)];
end
t=linspace(0,1,90)';
for i=1:n
    for j=i+1:n
        if D(i,j)<=0,continue;end
        if strcmp(key,'arc_links')
            q=pi*(1-t);u=(i+j-2)/2+(j-i)*cos(q)/2;v=(j-i)*sin(q)/2;col=P(i,:);
        else
            if strcmp(key,'network'),uv=(1-t)*xy(i,:)+t*xy(j,:);col=grey;
            else,uv=(1-t).^2*xy(i,:)+t.^2*xy(j,:);col=P(i,:);end
            u=uv(:,1);v=uv(:,2);
        end
        plot(a,u,v,'Color',tint(col,.45),'LineWidth',.54+3.5*D(i,j));
    end
end
for i=1:n
    u=xy(i,1);v=xy(i,2);
    if strcmp(key,'chord')
        ang=linspace(theta(i)-.8*pi/n,theta(i)+.8*pi/n,40);
        plot(a,cos(ang),sin(ang),'LineWidth',10,'Color',P(i,:));
        text(a,1.16*u,1.16*v,h{i},'HorizontalAlignment','center','FontWeight','bold');
    elseif strcmp(key,'arc_links')
        scatter(a,u,v,125,P(i,:),'filled','MarkerEdgeColor','w','LineWidth',1.2);
        text(a,u,v-.34,h{i},'HorizontalAlignment','center');
    else
        scatter(a,u,v,425+74*sum(D(i,:)),P(i,:),'filled','MarkerEdgeColor','w','LineWidth',1.25);
        tc=[1 1 1];if P(i,:)*[.299;.587;.114]>.58,tc=ink;end
        text(a,u,v,h{i},'HorizontalAlignment','center','FontWeight','bold','Color',tc,'FontSize',9);
    end
end
axis(a,'equal');axis(a,'off');
if strcmp(key,'arc_links'),xlim(a,[-.5 n-.5]);ylim(a,[-.65 n*.53]);
else,xlim(a,[-1.34 1.34]);ylim(a,[-1.28 1.28]);end
@@ upset interval_timeline
if KEY=='interval_timeline':
    for i,(start,end) in enumerate(D):
        a.barh(i+1,end-start,left=start,color=tint(P[i],.2),height=.46)
        a.scatter([start,end],[i+1]*2,c=[P[i]],ec='white',s=36,zorder=4)
    tickText(a,[f'Task {i+1}' for i in range(len(D))],True);a.invert_yaxis();a.grid(False,axis='y');axes_label(a,xl)
else:
    a,b=panel(f,2,1,sharex=True,gridspec_kw={'height_ratios':[3,1]})
    f.subplots_adjust(hspace=.08,top=.945,bottom=.107)
    M=D[np.argsort(-D[:,-1])];m=M.shape[1]-1
    for j,row in enumerate(M,1):
        a.bar(j,row[-1],color=P[0],width=.6)
        a.text(j,row[-1]+.65,str(int(row[-1])),ha='center',weight='bold',fontsize=9.4)
        idx=np.where(row[:-1]>0)[0]+1
        b.scatter([j]*m,np.arange(1,m+1),c=[tint(grey,.74)],s=32)
        b.plot([j]*len(idx),idx,c=P[0],marker='o',lw=2,ms=7)
    b.set_yticks(range(1,m+1),h[:-1]);b.set_xticks([]);b.set_ylim(m+.5,.5)
    a.set_ylim(0,M[:,-1].max()*1.18);b.grid(False);axes_label(a,None,'Intersection count')
%%
if strcmp(key,'interval_timeline')
    for i=1:size(D,1)
        v=D(i,:);
        rectangle(a,'Position',[v(1) i-.23 diff(v) .46],'FaceColor',tint(P(i,:),.2),'EdgeColor','none');
        scatter(a,v,[i i],38,P(i,:),'filled','MarkerEdgeColor','w');
    end
    tickText(a,compose('Task %d',1:size(D,1)),true);a.YDir='reverse';a.YGrid='off';labelAxes(a,xl,'');
else
    a.Position=[.127 .36 .80 .54];b=axes('Parent',f,'Position',[.127 .112 .8 .22]);hold(b,'on');
    M=sortrows(D,-size(D,2));m=size(M,2)-1;
    bar(a,1:size(M,1),M(:,end),.6,'FaceColor',P(1,:),'EdgeColor','none');
    for j=1:size(M,1)
        text(a,j,M(j,end)+.65,num2str(M(j,end)),'HorizontalAlignment','center','VerticalAlignment','bottom','FontWeight','bold','FontSize',9.4);
        ix=find(M(j,1:end-1)>0);scatter(b,repmat(j,1,m),1:m,34,tint(grey,.74),'filled');
        plot(b,repmat(j,size(ix)),ix,'o-','Color',P(1,:),'MarkerFaceColor',P(1,:),'LineWidth',2,'MarkerSize',7);
    end
    tickText(b,h(1:end-1),true);ylim(b,[.5 m+.5]);b.YDir='reverse';grid(b,'off');
    for ax=[a b],xlim(ax,[.5 size(M,1)+.5]);xticks(ax,[]);end
    ylim(a,[0 max(M(:,end))*1.18]);labelAxes(a,'','Intersection count');
end
@@ sankey alluvial
m=2 if KEY=='sankey' else 3;w=D[:,-1].copy();w=w/w.sum()
pos=np.zeros((len(w),m));t=np.linspace(.031,.969,130);q=(t-.031)/.938;ease=q*q*(3-2*q)
nodes=[]
for k in range(m):
    offset=0
    for g in np.unique(D[:,k]):
        ix=np.where(D[:,k]==g)[0];ix=ix[np.argsort(D[ix,(k+1)%m],kind='stable')]
        pos[ix,k]=offset+np.cumsum(w[ix])-w[ix]
        nodes.append((k,g,offset,w[ix].sum()))
        offset+=w[ix].sum()+.046
for k in range(m-1):
    for j,v in enumerate(w):
        z=pos[j,k]*(1-ease)+pos[j,k+1]*ease
        band(a,k+t,z,z+v,P[int(D[j,0])-1],.38)
for k,g,bottom,height in nodes:
    a.add_patch(Rectangle((k-.031,bottom),.062,height,fc=P[int(g)-1],lw=.4,ec='white'))
    a.text(k+(-.062 if k!=m-1 else .062),bottom+.5*height,chr(65+k)+str(int(g)),ha='right' if k!=m-1 else 'left',va='center',weight='bold',bbox=dict(fc='white',alpha=.8,ec='none',pad=1.2))
for k in range(m):a.text(k,1.164,h[k],ha='center',weight='bold',fontsize=11)
a.set(xlim=(-.24,m-1+.24),ylim=(-.025,1.24));a.axis('off')
%%
m=2;if strcmp(key,'alluvial'),m=3;end
w=D(:,end);w=w/sum(w);pos=zeros(numel(w),m);t=linspace(.031,.969,130)';q=(t-.031)/.938;ease=q.^2.*(3-2*q);nodes=[];
for k=1:m
    offset=0;
    for g=unique(D(:,k))'
        ix=find(D(:,k)==g);[~,ix2]=sort(D(ix,mod(k,m)+1));ix=ix(ix2);
        pos(ix,k)=offset+cumsum(w(ix))-w(ix);
        nodes(end+1,:)=[k g offset sum(w(ix))];
        offset=offset+sum(w(ix))+.046;
    end
end
for k=1:m-1
    for j=1:numel(w)
        z=pos(j,k)*(1-ease)+pos(j,k+1)*ease;
        pp=band(a,k+t,z,z+w(j),P(D(j,1),:),.38);pp.HandleVisibility='on';
    end
end
for i=1:size(nodes,1)
    k=nodes(i,1);g=nodes(i,2);bottom=nodes(i,3);height=nodes(i,4);
    rectangle(a,'Position',[k-.031 bottom .062 height],'FaceColor',P(g,:),'EdgeColor','w','LineWidth',.4);
    align0='right';dx=-.062;if k==m,align0='left';dx=.062;end
    text(a,k+dx,bottom+.5*height,[char(64+k) num2str(g)],'HorizontalAlignment',align0,'FontWeight','bold','BackgroundColor','w','Margin',1);
end
for k=1:m,text(a,k,1.164,h{k},'HorizontalAlignment','center','FontWeight','bold','FontSize',11);end
xlim(a,[.76 m+.24]);ylim(a,[-.025 1.24]);axis(a,'off');
