@@ slope
if D.shape[0]!=2:raise ValueError('Two rows required')
groups=twoNames(o['groups']);n=len(h);d=D[1]-D[0]
if n<6:f.set_figheight(f.get_figheight()*.8)
a.set_position([.045,.157,.91,.719])
lo,hi=spanPad(D,.13);w=hi-lo
a.set(xlim=(0,1),ylim=(lo,hi),xticks=[],yticks=[])
a.axvspan(0,.238,color='#f2f5f8',lw=0)
a.axvspan(.683,1,color='#f2f5f8',lw=0)
for x0 in (.29,.627):a.axvline(x0,color='#99a4ae',lw=.85)
for k,x0 in enumerate((.29,.627)):
    loc=spreadLabels(D[k],lo+.056*w,hi-.056*w,w*.093)
    for i in range(n):
        c=P[int(d[i]<0)]
        a.plot([x0,.236 if not k else .685],[D[k,i],loc[i]],color=tint(c,.3),lw=1)
        if not k:
            rank=1+int(np.sum(D[k]>D[k,i]))
            centerLabel(a,.025,loc[i],f'{rank:02d}',9)
            centerLabel(a,.055,loc[i],h[i],9.45,'left',True)
            centerLabel(a,.222,loc[i],f'{D[k,i]:.1f}',9.5,'right')
        else:
            centerLabel(a,.697,loc[i],f'{D[k,i]:.1f}',9.5,'left')
            centerLabel(a,.78,loc[i],h[i],9.45,'left',True)
            centerLabel(a,.976,loc[i],f'{d[i]:+.1f}',9.6,'right',True)
    centerLabel(a,.121 if not k else .788,hi+.068*w,groups[k],10.8,'center',True)
centerLabel(a,.945,hi+.068*w,'Change',10.8,'center',True)
for i in range(n):
    c=P[int(d[i]<0)]
    a.plot([.29,.627],D[:,i],color=c,ls='-' if d[i]>=0 else '--',lw=2.15,zorder=3)
    a.plot(.29,D[0,i],'o',ms=6.6,mew=1.6,mfc='white',mec=c,zorder=5)
    a.plot(.627,D[1,i],'D',ms=6,mew=.75,mfc=c,mec='white',zorder=5)
a.set_xlabel(yl+'     /     '+deltaUnit(yl))
%%
assert(size(D,1)==2,'Two rows required.');groups=twoNames(o.groups);
n=numel(h);d=D(2,:)-D(1,:);
if n<6,f.Position(4)=round(.8*f.Position(4));end
a.Position=[.045 .157 .91 .719];lim=spanPad(D,.13);lo=lim(1);hi=lim(2);w=hi-lo;
set(a,'XLim',[0 1],'YLim',lim,'XTick',[],'YTick',[]);
patch(a,[0 .238 .238 0],lim([1 1 2 2]),[.95 .96 .975],'EdgeColor','none');
patch(a,[.683 1 1 .683],lim([1 1 2 2]),[.95 .96 .975],'EdgeColor','none');
xx=[.29 .627];xx2=[.236 .685];tt=[.121 .788];
for k=1:2
    x0=xx(k);plot(a,[x0 x0],lim,'Color',[.60 .64 .68],'LineWidth',.85);
    loc=spreadLabels(D(k,:),lo+.056*w,hi-.056*w,w*.093);
    for i=1:n
        c=P(1+(d(i)<0),:);
        plot(a,[x0 xx2(k)],[D(k,i) loc(i)],'Color',tint(c,.3),'LineWidth',1);
        if k==1
            rank0=1+sum(D(k,:)>D(k,i));
            centerLabel(a,.025,loc(i),sprintf('%02d',rank0),9);
            centerLabel(a,.055,loc(i),h{i},9.45,'left',true);
            centerLabel(a,.222,loc(i),sprintf('%.1f',D(k,i)),9.5,'right');
        else
            centerLabel(a,.697,loc(i),sprintf('%.1f',D(k,i)),9.5,'left');
            centerLabel(a,.78,loc(i),h{i},9.45,'left',true);
            centerLabel(a,.976,loc(i),sprintf('%+.1f',d(i)),9.6,'right',true);
        end
    end
    centerLabel(a,tt(k),hi+.068*w,groups{k},10.8,'center',true);
end
centerLabel(a,.945,hi+.068*w,'Change',10.8,'center',true);
for i=1:n
    c=P(1+(d(i)<0),:);ls='-';if d(i)<0,ls='--';end
    plot(a,xx,D(:,i),'Color',c,'LineStyle',ls,'LineWidth',2.15);
    plot(a,xx(1),D(1,i),'o','MarkerSize',6.6,'LineWidth',1.6,'MarkerFaceColor','w','MarkerEdgeColor',c);
    plot(a,xx(2),D(2,i),'d','MarkerSize',6.5,'LineWidth',.75,'MarkerFaceColor',c,'MarkerEdgeColor','w');
end
xlabel(a,[yl '     /     ' deltaUnit(yl)]);
@@ group_interval
G=np.unique(D[:,0]);n=len(G);m=len(h)-1
if min(sum(D[:,0]==x) for x in G)<2:raise ValueError('Every condition needs at least two observations')
names=condNames(o['groups'],n) if o['groups'] else [xl+f' {z:g}' for z in G]
lim=spanPad(D[:,1:],.079)
f.clear()
for j,g in enumerate(G):
    a=f.add_axes([.082+.901*j/n,.162,.901/n-.015,.689])
    a.set(ylim=lim,xlim=(.5,m+.5),xticks=[])
    a.grid(axis='y',lw=.6,alpha=.86)
    if j:a.tick_params(axis='y',labelleft=False)
    else:a.set_ylabel(yl)
    a.set_xlabel(names[j],labelpad=9,fontweight='bold',fontsize=10)
    handles=[]
    for i in range(m):
        c=P[i];edge=tint(c,-.24)
        vals=D[D[:,0]==g,i+1]
        a.scatter(i+.9+swarm(vals,.215),vals,ec=tint(c,.1),fc=tint(c,.65),s=14,lw=.55,zorder=2)
        mu=vals.mean();se=vals.std(ddof=1)/np.sqrt(len(vals))
        a.plot([i+.76,i+1.21],[mu,mu],lw=1.1,color=edge,zorder=3)
        handles.append(a.errorbar(i+1.21,mu,yerr=se,fmt='os^Dv<>p'[i%8],ms=6.5,capsize=4.3,color=edge,lw=1.75,mfc=c,mec=edge,mew=1.2,zorder=5))
f.legend(handles,h[1:],loc='upper center',bbox_to_anchor=(.521,.982),ncol=m,handlelength=1.45,columnspacing=2.3,fontsize=10.3)
f.text(.52,.038,'Individual trials and mean ± SE',ha='center',va='center',fontsize=10.2)
%%
G=unique(D(:,1));n=numel(G);m=numel(h)-1;
names=arrayfun(@(v)sprintf('%s %g',xl,v),G,'UniformOutput',false);
if ~isempty(o.groups),names=condNames(o.groups,n);end
lim=spanPad(D(:,2:end),.079);delete(a);mk={'o','s','^','d','v','<','>','p'};
for j=1:n
    a=axes('Parent',f,'Position',[.082+.901*(j-1)/n .162 .901/n-.015 .689]);hold(a,'on');
    set(a,'YLim',lim,'XLim',[.5 m+.5],'XTick',[],'YGrid','on','TickLabelInterpreter','none');
    if j>1,yticklabels(a,{});else,ylabel(a,yl);end
    xlabel(a,names{j},'FontWeight','bold','FontSize',10);
    handles=gobjects(1,m);
    for i=1:m
        c=P(i,:);edge=tint(c,-.24);
        vals=D(D(:,1)==G(j),i+1);assert(numel(vals)>=2,'Every condition needs at least two observations.');
        scatter(a,i-.1+swarm(vals,.215),vals,14,'MarkerEdgeColor',tint(c,.1),'MarkerFaceColor',tint(c,.65),'LineWidth',.55);
        mu=mean(vals);se=std(vals)/sqrt(numel(vals));
        plot(a,[i-.24 i+.21],[mu mu],'-','LineWidth',1.1,'Color',edge);
        handles(i)=errorbar(a,i+.21,mu,se,mk{mod(i-1,8)+1},'MarkerSize',6.5,'CapSize',8.6,'Color',edge,'LineWidth',1.55,'MarkerFaceColor',c,'MarkerEdgeColor',edge);
    end
end
lg=doubleLegend(a,handles,h(2:end),m);lg.FontSize=10.3;lg.Units='normalized';q=lg.Position;
lg.Position=[.522-q(3)/2 .88 q(3:4)];
annotation(f,'textbox',[.12 .006 .8 .065],'String','Individual trials and mean ± SE','EdgeColor','none','Color','k','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10.2,'Interpreter','none');
