@@ bar error_bar horizontal_bar lollipop range_bar bullet diverging_bar deviation_table
mu=D.mean(0);w=D.std(0,ddof=1);m=len(h)
order=np.argsort(-mu);target=85.
if KEY in ('bar','error_bar'):
    for j,z in enumerate(mu):
        err=w[j] if KEY=='error_bar' else None
        a.bar(j+1,z,color=P[j],width=.62,yerr=err,capsize=4,ec=P[j],lw=.6)
        a.text(j+1,z+(w[j] if err is not None else 0)+1.75,f'{z:.1f}',ha='center',color=ink,weight='bold')
    tickText(a,h);a.set_ylim(0,max(103,(mu+w).max()*1.13));a.grid(False,axis='x')
    axes_label(a,None,yl+'  /  mean ± SD' if KEY=='error_bar' else yl)
elif KEY=='deviation_table':
    M=D[:,order].T-target;lim=max(abs(M.min()),abs(M.max()))
    displayHeat(f,a,M,div,'Deviation (pp)',[-lim,lim])
    tickText(a,[h[j] for j in order],True)
    pos=np.arange(1,len(D)+1,2);a.set_xticks(pos)
    for i,j in enumerate(order):
        a.text(len(D)+1.36,i+1,f'{mu[j]-target:+.1f}',ha='center',va='center',weight='bold',color=ink)
    a.set_xlim(.5,len(D)+2.3)
    axes_label(a,'Repeat',None,'Deviation from 85%   /   row mean at right')
else:
    for i,j in enumerate(order,1):
        z=mu[j]
        if KEY=='horizontal_bar':
            a.barh(i,z,height=.57,color=P[j]);a.text(z+1,i,f'{z:.1f}',va='center')
        elif KEY=='lollipop':
            a.hlines(i,0,z,lw=2.3,color=P[j]);a.scatter(z,i,color=P[j],s=94,marker=o['markers'][j],zorder=4)
        elif KEY=='range_bar':
            a.plot([D[:,j].min(),D[:,j].max()],[i,i],color=tint(P[j],.42),lw=10,solid_capstyle='round')
            a.scatter(np.median(D[:,j]),i,color=P[j],ec='white',s=90,zorder=3,lw=1.4)
        elif KEY=='bullet':
            a.barh(i,100,height=.6,color=tint(grey,.86))
            a.barh(i,70,height=.6,color=tint(grey,.71))
            a.barh(i,z,height=.245,color=P[j])
            a.vlines(target,i-.34,i+.34,lw=2.5,color=ink)
        else:a.barh(i,z-target,color=P[int(z<target)],height=.56)
    if KEY in ('horizontal_bar','bullet','lollipop'):a.set_xlim(0,105)
    if KEY=='diverging_bar':a.axvline(0,color=ink,lw=.85);yl='Change from 85% (percentage points)'
    if KEY=='range_bar':yl+='   /   min, median, max'
    if KEY=='bullet':yl+='   /   target 85%'
    tickText(a,[h[j] for j in order],True);a.set_ylim(m+.58,.42);a.grid(False,axis='y');axes_label(a,yl)
%%
mu=mean(D,1);w=std(D,0,1);m=numel(h);[~,order]=sort(mu,'descend');target=85;
if ismember(key,{'bar','error_bar'})
    b=bar(a,1:m,mu,.62,'FaceColor','flat','EdgeColor','none');b.CData=P(1:m,:);
    pos=mu;
    if strcmp(key,'error_bar')
        errorbar(a,1:m,mu,w,'LineStyle','none','Color',ink,'CapSize',8,'LineWidth',1.1);
        pos=mu+w;yl=[yl '  /  mean ± SD'];
    end
    for j=1:m
        text(a,j,pos(j)+1.75,sprintf('%.1f',mu(j)),'HorizontalAlignment','center','VerticalAlignment','bottom','FontWeight','bold');
    end
    tickText(a,h);ylim(a,[0 max(103,max(mu+w)*1.13)]);a.XGrid='off';labelAxes(a,'',yl);
elseif strcmp(key,'deviation_table')
    M=D(:,order)'-target;lim=max(abs(M),[],'all');
    displayHeat(a,M,div,'Deviation (pp)',[-lim lim]);tickText(a,h(order),true);
    xticks(a,1:2:size(D,1));xlim(a,[.5 size(D,1)+2.3]);
    for i=1:m
        text(a,size(D,1)+1.36,i,sprintf('%+.1f',mu(order(i))-target),'HorizontalAlignment','center','FontWeight','bold');
    end
    labelAxes(a,'Repeat','','Deviation from 85%   /   row mean at right');
else
    for i=1:m
        j=order(i);z=mu(j);
        switch key
            case 'horizontal_bar'
                barh(a,i,z,.57,'FaceColor',P(j,:),'EdgeColor','none');text(a,z+1,i,sprintf('%.1f',z));
            case 'lollipop'
                plot(a,[0 z],[i i],'Color',P(j,:),'LineWidth',2.3);
                plot(a,z,i,o.markers{j},'MarkerFaceColor',P(j,:),'Color',P(j,:),'MarkerSize',9);
            case 'range_bar'
                plot(a,[min(D(:,j)) max(D(:,j))],[i i],'Color',tint(P(j,:),.42),'LineWidth',10);
                scatter(a,median(D(:,j)),i,96,P(j,:),'filled','MarkerEdgeColor','w','LineWidth',1.4);
            case 'bullet'
                barh(a,i,100,.6,'FaceColor',tint(grey,.86),'EdgeColor','none');
                barh(a,i,70,.6,'FaceColor',tint(grey,.71),'EdgeColor','none');
                barh(a,i,z,.245,'FaceColor',P(j,:),'EdgeColor','none');
                plot(a,[target target],i+[-.34 .34],'Color',ink,'LineWidth',2.5);
            otherwise
                barh(a,i,z-target,.56,'FaceColor',P(1+(z<target),:),'EdgeColor','none');
        end
    end
    if ismember(key,{'horizontal_bar','bullet','lollipop'}),xlim(a,[0 105]);end
    if strcmp(key,'diverging_bar'),xline(a,0,'Color',ink);yl='Change from 85% (percentage points)';end
    if strcmp(key,'range_bar'),yl=[yl '   /   min, median, max'];end
    if strcmp(key,'bullet'),yl=[yl '   /   target 85%'];end
    tickText(a,h(order),true);ylim(a,[.42 m+.58]);a.YDir='reverse';a.YGrid='off';labelAxes(a,yl,'');
end
@@ grouped_bar group_interval
idx=np.unique(D[:,0]);m=D.shape[1]-1
M=np.array([D[D[:,0]==i,1:].mean(0) for i in idx]);E=np.array([stats.sem(D[D[:,0]==i,1:]) for i in idx])
for j in range(m):
    loc=np.arange(1,len(idx)+1)+(j-(m-1)/2)*.19
    if KEY=='grouped_bar':a.bar(loc,M[:,j],width=.174,color=P[j],label=h[j+1])
    else:a.errorbar(loc,M[:,j],yerr=E[:,j],color=P[j],fmt=o['markers'][j],ms=6.1,lw=1.65,capsize=4,label=h[j+1])
if KEY=='grouped_bar':a.set_ylim(0,104)
else:yl+='   /   mean ± SE'
tickText(a,['Low','Medium','High']);legend(a,4);a.grid(False,axis='x');axes_label(a,xl,yl)
%%
idx=unique(D(:,1));m=size(D,2)-1;M=zeros(numel(idx),m);E=M;
for i=1:numel(idx)
    V=D(D(:,1)==idx(i),2:end);M(i,:)=mean(V,1);E(i,:)=std(V,0,1)/sqrt(size(V,1));
end
L=gobjects(1,m);
if strcmp(key,'grouped_bar')
    L=bar(a,M,'grouped','EdgeColor','none','BarWidth',.89);
    for j=1:m,L(j).FaceColor=P(j,:);end
    ylim(a,[0 104]);
else
    for j=1:m
        loc=(1:numel(idx))+(j-(m+1)/2)*.19;
        L(j)=errorbar(a,loc,M(:,j),E(:,j),o.markers{j},'Color',P(j,:),'MarkerFaceColor',P(j,:),'MarkerSize',6.1,'LineWidth',1.65,'CapSize',8);
    end
    yl=[yl '   /   mean ± SE'];
end
tickText(a,{'Low','Medium','High'});topLegend(a,L,h(2:end),4);a.XGrid='off';labelAxes(a,xl,yl);
@@ stacked_bar percent_stacked marimekko
total=D.sum(0);m=len(total)
z=D if KEY=='stacked_bar' else D/total*100
names=['Acquisition','Processing','Output']
w=total/total.sum()*m if KEY=='marimekko' else np.ones(m)
x=np.cumsum(w)-w/2;floor=np.zeros(m)
for i,row in enumerate(z):
    a.bar(x,row,width=w*(.995 if KEY=='marimekko' else .65),bottom=floor,ec='white',lw=1,color=P[i],label=names[i])
    floor+=row
a.set_xticks(x,h);a.set_xlim(0,m);a.grid(False,axis='x');legend(a,3)
if KEY!='stacked_bar':yl='Composition (%)';a.set_ylim(0,100)
axes_label(a,'Width = total use' if KEY=='marimekko' else None,yl)
%%
total=sum(D,1);m=numel(total);Z=D;names={'Acquisition','Processing','Output'};
if ~strcmp(key,'stacked_bar'),Z=100*D./total;yl='Composition (%)';end
w=ones(1,m);ratio=.65;xlab='';
if strcmp(key,'marimekko'),w=total/sum(total)*m;ratio=.995;xlab='Width = total use';end
x=cumsum(w)-w/2;baseY=zeros(1,m);L=gobjects(1,3);
for i=1:3
    for j=1:m
        px=x(j)+[-1 1 1 -1]*w(j)*ratio/2;py=baseY(j)+[0 0 1 1]*Z(i,j);
        L(i)=patch(a,px,py,P(i,:),'EdgeColor','w','LineWidth',1);
    end
    baseY=baseY+Z(i,:);
end
xticks(a,x);xticklabels(a,h);xlim(a,[0 m]);a.XGrid='off';topLegend(a,L,names,3);
if ~strcmp(key,'stacked_bar'),ylim(a,[0 100]);end
labelAxes(a,xlab,yl);
@@ waterfall pareto_chart
z=D[0]
if KEY=='waterfall':
    levels=np.r_[0,z.cumsum()];x=np.arange(1,len(z)+2)
    for j,v in enumerate(z):
        a.bar(j+1,abs(v),bottom=min(levels[j:j+2]),width=.66,color=P[0 if j==0 else 2 if v>0 else 1])
        a.hlines(levels[j+1],j+1.33,j+1.67,lw=.98,color=grey,ls='--')
        a.text(j+1,max(levels[j:j+2])+1.2,f'{v:+g}' if j else f'{v:g}',ha='center',va='bottom')
    a.bar(x[-1],levels[-1],width=.66,color=P[0])
    a.text(x[-1],levels[-1]+1.2,f'{levels[-1]:g}',ha='center',weight='bold')
    tickText(a,h+['Total']);a.set_ylim(withPadding(levels,0,.19))
else:
    q=np.argsort(-z);z=z[q];x=np.arange(len(z))+1
    a.bar(x,z,color=P[0],width=.64)
    b=a.twinx()
    trace(b,x,100*z.cumsum()/z.sum(),1,None,True,ls='-',lw=1.95)
    b.set_ylim(0,109);b.set_ylabel('Cumulative (%)');b.grid(False)
    b.spines.right.set_visible(True);tickText(a,[h[i] for i in q])
a.grid(False,axis='x');axes_label(a,None,yl)
%%
z=D(1,:);m=numel(z);
if strcmp(key,'waterfall')
    levels=[0 cumsum(z)];
    for j=1:m
        idx=1;if j>1,idx=2+(z(j)>0);end
        q=levels(j:j+1);
        patch(a,j+[-.33 .33 .33 -.33],q([1 1 2 2]),P(idx,:),'EdgeColor','none');
        plot(a,[j+.33 j+.67],[1 1]*q(2),'--','Color',grey,'LineWidth',.98);
        fmt='%+g';if j==1,fmt='%g';end
        text(a,j,max(q)+1.2,sprintf(fmt,z(j)),'HorizontalAlignment','center','VerticalAlignment','bottom');
    end
    bar(a,m+1,levels(end),.66,'FaceColor',P(1,:),'EdgeColor','none');
    text(a,m+1,levels(end)+1.2,num2str(levels(end)),'HorizontalAlignment','center','VerticalAlignment','bottom','FontWeight','bold');
    tickText(a,[h {'Total'}]);ylim(a,withPadding(levels,0,.19));xlim(a,[.45 m+1.55]);
else
    [z,ix]=sort(z,'descend');yyaxis(a,'left');bar(a,1:m,z,.64,'FaceColor',P(1,:),'EdgeColor','none');
    yyaxis(a,'right');drawLine(a,1:m,100*cumsum(z)/sum(z),2,'',true,'LineStyle','-','LineWidth',1.95);
    ylim(a,[0 109]);ylabel(a,'Cumulative (%)');yyaxis(a,'left');tickText(a,h(ix));
end
a.XGrid='off';labelAxes(a,'',yl);
@@ dumbbell slope butterfly
m=len(h)
if KEY=='dumbbell':
    for i,z in enumerate(D.T,1):
        a.plot(z,[i,i],color=tint(grey,.45),lw=3.4)
    for j,z in enumerate(D):a.scatter(z,range(1,m+1),s=70,fc=[P[j]],marker=o['markers'][j],ec='white',label=['Before','After'][j],zorder=3)
    tickText(a,h,True);a.set_ylim(m+.48,.52);axes_label(a,yl)
elif KEY=='butterfly':
    for j,z in enumerate(D):a.barh(np.arange(1,m+1),z*(2*j-1),height=.58,color=P[j],label=['Before','After'][j])
    tickText(a,h,True);a.axvline(0,lw=.9,c=ink);a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{abs(x):g}'))
    a.set_xlim(-103,103);axes_label(a,yl)
else:
    for i,z in enumerate(D.T):trace(a,[1,2],z,i,h[i],True,lw=2)
    a.set_xlim(.8,2.2);tickText(a,['Before','After']);axes_label(a,None,yl)
legend(a)
%%
m=numel(h);labs={'Before','After'};L=gobjects(1,2);
if strcmp(key,'dumbbell')
    for i=1:m,plot(a,D(:,i),[i i],'Color',tint(grey,.45),'LineWidth',3.4);end
    for j=1:2,L(j)=scatter(a,D(j,:),1:m,74,P(j,:),o.markers{j},'filled','MarkerEdgeColor','w');end
    tickText(a,h,true);ylim(a,[.52 m+.48]);a.YDir='reverse';labelAxes(a,yl,'');
elseif strcmp(key,'butterfly')
    for j=1:2,L(j)=barh(a,1:m,D(j,:)*(2*j-3),.58,'FaceColor',P(j,:),'EdgeColor','none');end
    tickText(a,h,true);xline(a,0,'Color',ink);xlim(a,[-103 103]);xticks(a,-100:25:100);xticklabels(a,string(abs(-100:25:100)));labelAxes(a,yl,'');
else
    labs=h;L=gobjects(1,m);
    for i=1:m,L(i)=drawLine(a,[1 2],D(:,i),i,h{i},true,'LineWidth',2);end
    xlim(a,[.8 2.2]);tickText(a,{'Before','After'});labelAxes(a,'',yl);
end
topLegend(a,L,labs);
