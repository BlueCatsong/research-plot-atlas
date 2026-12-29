@@ box box_jitter significance grouped_box mean_sd mean_ci_raw beeswarm
n,m=D.shape
if KEY=='grouped_box':
    for i in range(m):
        boxGlyph(a,1+i//2+(-.17 if i%2==0 else .17),D[:,i],P[i%2],.285)
    for i in range(2):a.plot([],[],marker='s',ms=8,ls='none',color=P[i],label='Condition '+str(i+1))
    legend(a,2);tickText(a,[v.rsplit('_',1)[0] for v in h[::2]]);m=m//2
else:
    for i,z in enumerate(D.T):
        pos=i+1
        if KEY in ('box','significance','box_jitter'):boxGlyph(a,pos,z,P[i],.47,False,KEY!='box_jitter')
        if KEY in ('box_jitter','mean_sd','beeswarm','mean_ci_raw'):
            if KEY=='beeswarm':
                z=np.sort(z);dx=swarm(z,np.ptp(D))
            else:dx=r.uniform(-.195,.195,len(z))
            a.scatter(pos+dx,z,c=[P[i]],s=22 if KEY!='beeswarm' else 26,ec='white',lw=.48,alpha=.68 if KEY!='beeswarm' else .89,zorder=5)
        if KEY in ('mean_sd','mean_ci_raw'):
            w=z.std(ddof=1)*(1 if KEY=='mean_sd' else tcrit(n)/np.sqrt(n))
            a.errorbar(pos,z.mean(),yerr=w,fmt='D',color=ink,mfc='white',mew=1.6,ms=6.4,lw=2.2,capsize=7,zorder=6)
    tickText(a,h)
if KEY=='significance':
    d,ci,p=welchCI(D[:,0],D[:,-1])
    span=np.ptp(D);q=D.max()+.112*span
    a.plot([1,1,m,m],q+np.array([-.045,0,0,-.045])*span,c=ink,lw=1.2)
    a.text((1+m)/2,q+.017*span,f'Welch test   /   p = {p:.3g}',ha='center')
    a.set_ylim(withPadding(D,.07,.295))
if KEY in ('mean_sd','mean_ci_raw'):yl+=('  /  mean ± SD' if KEY=='mean_sd' else '  /  mean and 95% CI')
a.set_xlim(.4,m+.6);a.grid(False,axis='x');axes_label(a,xl,yl)
%%
[n,m]=size(D);
if strcmp(key,'grouped_box')
    L=gobjects(1,2);
    for i=1:m
        j=1+mod(i-1,2);
        L(j)=boxGlyph(a,ceil(i/2)+.17*(2*j-3),D(:,i),P(j,:),.285);
    end
    topLegend(a,L,{'Condition 1','Condition 2'},2);
    tickText(a,regexprep(h(1:2:end),'_1$',''));m=m/2;
else
    for i=1:m
        z=D(:,i);
        if ismember(key,{'box','significance','box_jitter'})
            boxGlyph(a,i,z,P(i,:),.47,false,~strcmp(key,'box_jitter'));
        end
        if ismember(key,{'box_jitter','mean_sd','beeswarm','mean_ci_raw'})
            if strcmp(key,'beeswarm')
                z=sort(z);dx=swarm(z,max(D,[],'all')-min(D,[],'all'));op=.89;
            else
                dx=(rand(n,1)-.5)*.39;op=.68;
            end
            scatter(a,i+dx,z,24,P(i,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',op,'LineWidth',.5);
        end
        if ismember(key,{'mean_sd','mean_ci_raw'})
            w=std(z);if strcmp(key,'mean_ci_raw'),w=w*tcrit(n)/sqrt(n);end
            errorbar(a,i,mean(z),w,'d','Color',ink,'MarkerFaceColor','w','LineWidth',2,'CapSize',13,'MarkerSize',7);
        end
    end
    tickText(a,h);
end
if strcmp(key,'significance')
    [~,~,p]=welchCI(D(:,1),D(:,end));span=max(D,[],'all')-min(D,[],'all');q=max(D,[],'all')+.112*span;
    plot(a,[1 1 m m],q+[-.045 0 0 -.045]*span,'Color',ink,'LineWidth',1.2);
    text(a,(1+m)/2,q+.017*span,sprintf('Welch test   /   p = %.3g',p),'HorizontalAlignment','center','VerticalAlignment','bottom');
    ylim(a,withPadding(D,.07,.295));
end
if strcmp(key,'mean_sd'),yl=[yl '  /  mean ± SD'];end
if strcmp(key,'mean_ci_raw'),yl=[yl '  /  mean and 95% CI'];end
xlim(a,[.4 m+.6]);a.XGrid='off';labelAxes(a,xl,yl);
@@ violin half_violin raincloud split_cloud violin_horizontal
horizontal=KEY=='violin_horizontal';split=KEY=='split_cloud'
m=D.shape[1]//(2 if split else 1)
for i,z in enumerate(D.T):
    pos=(i//2 if split else i)+1
    if split:
        side=2*(i%2)-1;c=P[i%2]
        kdeShape(a,pos,z,c,side,.33)
        a.scatter(pos+side*r.uniform(.08,.275,len(z)),z,fc=[c],ec='white',lw=.35,s=11,alpha=.74,zorder=3)
        a.plot([pos,pos+side*.19],[np.median(z)]*2,c=ink,lw=1.9,zorder=4)
    elif KEY=='raincloud':
        kdeShape(a,pos+.055,z,P[i],1,.315)
        boxGlyph(a,pos-.04,z,P[i],.112,False,False)
        a.scatter(pos+r.uniform(-.345,-.145,len(z)),z,s=18,ec='white',fc=[P[i]],lw=.32,alpha=.8)
    else:
        side=1 if KEY=='half_violin' else 0
        kdeShape(a,pos,z,P[i],side,.35,horizontal)
        q=np.percentile(z,[25,50,75])
        loc=pos+.042*side
        u,v=([loc]*3,q) if not horizontal else (q,[loc]*3)
        a.plot(u,v,c=tint(P[i],-.37),lw=3.4,solid_capstyle='round')
        a.scatter(u[1],v[1],s=30,ec=ink,fc='white',lw=.85,zorder=4)
labs=[v.rsplit('_',1)[0] for v in h[::2]] if split else h
if split:
    for i in range(2):a.plot([],[],c=P[i],marker='s',ls='none',ms=8,label='Condition '+str(i+1))
    legend(a,2)
tickText(a,labs,horizontal)
if horizontal:a.set_ylim(m+.55,.45);axes_label(a,yl,xl)
else:a.set_xlim(.45,m+.55);axes_label(a,xl,yl)
a.grid(False,axis='y' if horizontal else 'x')
%%
horizontal=strcmp(key,'violin_horizontal');split0=strcmp(key,'split_cloud');m=size(D,2)/(1+split0);
L=gobjects(1,2);
for i=1:size(D,2)
    z=D(:,i);pos=ceil(i/(1+split0));
    if split0
        j=1+mod(i-1,2);side=2*j-3;c=P(j,:);
        L(j)=kdeShape(a,pos,z,c,side,.33);
        scatter(a,pos+side*(.08+.195*rand(size(z))),z,14,c,'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.75);
        plot(a,[pos pos+side*.19],median(z)*[1 1],'Color',ink,'LineWidth',1.9);
    elseif strcmp(key,'raincloud')
        kdeShape(a,pos+.055,z,P(i,:),1,.315);
        boxGlyph(a,pos-.04,z,P(i,:),.112,false,false);
        scatter(a,pos-.345+.2*rand(size(z)),z,20,P(i,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.8);
    else
        side=strcmp(key,'half_violin');
        kdeShape(a,pos,z,P(i,:),side,.35,horizontal);
        q=sampleQuant(z,[.25 .50 .75]);loc=pos+.042*side;
        u=loc*ones(3,1);v=q;if horizontal,u=q;v=loc*ones(3,1);end
        plot(a,u,v,'Color',tint(P(i,:),-.37),'LineWidth',3.4);
        scatter(a,u(2),v(2),32,'w','filled','MarkerEdgeColor',ink,'LineWidth',.85);
    end
end
labs=h;
if split0
    labs=regexprep(h(1:2:end),'_1$','');topLegend(a,L,{'Condition 1','Condition 2'},2);
end
tickText(a,labs,horizontal);
pad=.19*std(D,0,1);
limits=withPadding([min(D,[],1)-pad max(D,[],1)+pad],.052,.052);
if horizontal
    xlim(a,limits);
    ylim(a,[.45 m+.55]);a.YDir='reverse';labelAxes(a,yl,xl);a.YGrid='off';
else
    xlim(a,[.45 m+.55]);ylim(a,limits);labelAxes(a,xl,yl);a.XGrid='off';
end
@@ boxen letter_value nested_intervals
m=D.shape[1];horiz=KEY=='nested_intervals'
for i,z in enumerate(D.T):
    p=i+1
    if horiz:
        b,q1,mu,q3,e=np.quantile(z,[.05,.25,.50,.75,.95])
        a.plot([b,e],[p,p],lw=2.2,color=tint(P[i],.38),solid_capstyle='round')
        a.plot([q1,q3],[p,p],lw=9,color=P[i],solid_capstyle='round')
        a.scatter(mu,p,s=64,c='white',ec=P[i],lw=1.8,zorder=4)
    else:
        for j,alpha in enumerate([.03125,.0625,.125,.25]):
            lo,hi=np.quantile(z,[alpha,1-alpha])
            w=.185+.145*j
            if KEY=='boxen':
                a.add_patch(Rectangle((p-w/2,lo),w,hi-lo,fc=tint(P[i],.81-.17*j),ec=P[i],lw=.85))
            else:
                xx=p-.23+j*.155
                a.plot([xx]*2,[lo,hi],lw=4.8,c=tint(P[i],.58-.17*j))
                a.scatter([xx,xx],[lo,hi],s=16,fc=[P[i]],zorder=4)
        a.plot([p-.335,p+.335],[np.median(z)]*2,c=ink,lw=1.7)
        low,high=np.quantile(z,[.03125,.96875]);v=z[(z<low)|(z>high)]
        a.scatter(p+r.uniform(-.046,.046,len(v)),v,fc='white',ec=P[i],s=10,lw=.65)
tickText(a,h,horiz)
if horiz:
    a.set_ylim(m+.6,.4);axes_label(a,yl,xl,'Median   /   central 50% and 90%')
else:
    a.set_xlim(.4,m+.6);axes_label(a,xl,yl,'Central intervals   /   93.75%, 87.5%, 75%, 50%')
%%
m=size(D,2);horiz=strcmp(key,'nested_intervals');
for i=1:m
    z=D(:,i);
    if horiz
        q=sampleQuant(z,[.05 .25 .50 .75 .95]);
        plot(a,q([1 5]),[i i],'LineWidth',2.2,'Color',tint(P(i,:),.38));
        plot(a,q([2 4]),[i i],'LineWidth',9,'Color',P(i,:));
        scatter(a,q(3),i,70,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',1.8);
    else
        cuts=[.03125 .0625 .125 .25];
        for j=1:4
            q=sampleQuant(z,[cuts(j) 1-cuts(j)]);w=.185+.145*(j-1);
            if strcmp(key,'boxen')
                rectangle(a,'Position',[i-w/2 q(1) w diff(q)],'FaceColor',tint(P(i,:),.81-.17*(j-1)),'EdgeColor',P(i,:),'LineWidth',.85);
            else
                xx=i-.23+(j-1)*.155;
                plot(a,[xx xx],q,'Color',tint(P(i,:),.58-.17*(j-1)),'LineWidth',4.8);
                scatter(a,[xx xx],q,16,P(i,:),'filled');
            end
        end
        plot(a,[i-.335 i+.335],[1 1]*median(z),'Color',ink,'LineWidth',1.7);
        q=sampleQuant(z,[.03125 .96875]);v=z(z<q(1) | z>q(2));
        scatter(a,i+.092*(rand(size(v))-.5),v,12,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',.65);
    end
end
tickText(a,h,horiz);
if horiz
    ylim(a,[.4 m+.6]);a.YDir='reverse'; labelAxes(a,yl,xl,'Median   /   central 50% and 90%');
else
    xlim(a,[.4 m+.6]);labelAxes(a,xl,yl,'Central intervals   /   93.75%, 87.5%, 75%, 50%');
end
