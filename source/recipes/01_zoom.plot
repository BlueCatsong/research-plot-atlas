@@ zoom_dual zoom_stack inset_zoom dropout_zoom log_tail
x=D[:,0];Y=D[:,1:]
double=KEY in ('zoom_dual','zoom_stack')
below=KEY=='zoom_stack'
tail=KEY=='log_tail'
# 自动计算纵向范围。也可给 zoom 传入 [xmin,xmax] 或 [xmin,xmax,ymin,ymax]。
ratios=[(.245,.395),(.66,.801)]
if KEY=='dropout_zoom':ratios[0]=(.691,.765)
if tail:ratios[0]=(.78,.99)
if below:a.set_position([.11,.535,.85,.35])
else:a.set_position([.113,.145,.84,.73])
lineSet(a,x,Y,h,trace,not tail,False)
legend(a,4 if Y.shape[1]>6 else 6)
axes_label(a,None if below else xl,yl)
if tail:
    a.set_yscale('log');a.set_ylim(np.min(Y)*.6,np.max(Y)*1.55)
else:a.set_ylim(withPadding(Y,.08,.15 if below else 1.14))
for i in range(2 if double else 1):
    reg=windowRange(x,Y,o['zoom2' if i else 'zoom'],ratios[i])
    if tail:
        reg=(*reg[:2],max(np.min(Y)*.65,reg[2]),reg[3])
        if o["zoom"] is None or len(o["zoom"])==2:
            reg=(*reg[:3],reg[3]*(reg[3]/reg[2])**.155)
    if below:pos=[.11+i*.453,.126,.395,.24]
    elif double:pos=[.145+i*.425,.597,.355,.236]
    elif tail:pos=[.56,.616,.354,.229]
    else:pos=[.501,.588,.408,.238]
    ins=f.add_axes(pos)
    if tail:ins.set_yscale('log')
    zoomDraw(ins,x,Y,reg,trace,KEY=='dropout_zoom')
    if below:axes_label(ins,xl)
    if tail:
        ins.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.1g}'))
        ins.minorticks_off()
    zoomLink(f,a,ins,reg,tint(P[i],-.18),not below)
    ins.text(.915 if tail else .035,.93,chr(65+i),ha='left',va='top',transform=ins.transAxes,color=ink,fontsize=9,weight='bold',bbox=dict(fc='white',ec='none',alpha=.84,pad=1))
%%
x=D(:,1);Y=D(:,2:end);
two=ismember(key,{'zoom_dual','zoom_stack'});
below=strcmp(key,'zoom_stack');tail=strcmp(key,'log_tail');
% o.zoom / o.zoom2 可设为 [xmin xmax] 或 [xmin xmax ymin ymax]。
ratios=[.245 .395;.66 .801];
if strcmp(key,'dropout_zoom'),ratios(1,:)=[.691 .765];end
if tail,ratios(1,:)=[.78 .99];end
if below,a.Position=[.108 .54 .85 .33];else,a.Position=[.109 .14 .84 .73];end
lines0=lineSet(a,x,Y,h,~tail,false);
cols=6; if size(Y,2)>6,cols=4;end
lg=topLegend(a,lines0,h(2:end),cols);
if below
    labelAxes(a,'',yl); a.Position=[.108 .54 .85 .33];
else
    labelAxes(a,xl,yl); a.Position=[.109 .14 .84 .73];
end
if tail
    set(a,'YScale','log','YMinorGrid','off'); ylim(a,[min(Y,[],'all')*.6 max(Y,[],'all')*1.55]);
elseif below
    ylim(a,withPadding(Y,.08,.15));
else
    ylim(a,withPadding(Y,.08,1.14));
end
for i=1:1+two
    rq=o.zoom;if i==2,rq=o.zoom2;end
    reg=windowRange(x,Y,rq,ratios(i,:));
    if tail
        reg(3)=max(min(Y,[],'all')*.65,reg(3));
        if numel(rq)<4,reg(4)=reg(4)*(reg(4)/reg(3))^.155;end
    end
    if below,pos=[.108+(i-1)*.455 .13 .395 .24];
    elseif two,pos=[.154+(i-1)*.42 .599 .346 .235];
    elseif tail,pos=[.56 .616 .354 .229];
    else,pos=[.50 .59 .408 .24];end
    ins=axes('Parent',f,'Position',pos);hold(ins,'on');
    if tail,set(ins,'YScale','log');end
    zoomDraw(ins,x,Y,reg,strcmp(key,'dropout_zoom'));
    if below,xlabel(ins,xl);end
    zoomLink(f,a,ins,reg,tint(P(i,:),-.18),~below);
    labelX=.035; if tail,labelX=.915;end
    text(ins,labelX,.93,char(64+i),'Units','normalized','FontSize',9,'FontWeight','bold','BackgroundColor','w','Margin',.65,'VerticalAlignment','top');
end
@@ multi_style multiline marker_line end_label
x=D[:,0];Y=D[:,1:]
if KEY=='end_label':
    a.set_position([.11,.15,.85,.79])
    z=avoidOverlap(Y[-1],.064*max(np.ptp(Y),1e-9))
    span=x[-1]-x[0]
    for i,row in enumerate(Y.T):
        trace(a,x,row,i,h[i+1],True)
        a.plot([x[-1],x[-1]+.046*span],[row[-1],z[i]],lw=.9,c=P[i])
        a.text(x[-1]+.057*span,z[i],h[i+1],color=P[i],va='center',fontsize=10.2,weight='bold')
    a.set_xlim(x[0],x[-1]+.14*span)
    a.set_ylim(withPadding(np.r_[Y.ravel(),z]))
else:
    if KEY=='marker_line':o['marks']=len(x)
    if KEY=='multi_style' and Y.shape[1]>8:f.subplots_adjust(top=.777)
    lineSet(a,x,Y,h,trace,True)
    a.set_ylim(withPadding(Y,.08,.09))
axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'end_label')
    z=avoidOverlap(Y(end,:),.064*max(max(Y,[],'all')-min(Y,[],'all'),1e-9));span=x(end)-x(1);
    for i=1:size(Y,2)
        drawLine(a,x,Y(:,i),i,h{i+1},true);
        plot(a,[x(end) x(end)+.046*span],[Y(end,i) z(i)],'LineWidth',.9,'Color',P(i,:));
        text(a,x(end)+.057*span,z(i),h{i+1},'Color',P(i,:),'FontWeight','bold','FontSize',10);
    end
    xlim(a,[x(1) x(end)+.14*span]);ylim(a,withPadding([Y(:);z(:)]));
else
    if strcmp(key,'marker_line'),o.marks=numel(x);end
    lineSet(a,x,Y,h,true,true);
    ylim(a,withPadding(Y,.08,.09));
end
labelAxes(a,xl,yl);
@@ multipeak
x=D[:,0];Y=D[:,1:]
lineSet(a,x,Y,h,trace,False,False)
ix=Y.argmax(0);v=Y.max(0);y1=v.max();span=max(np.ptp(Y),1e-9)
order=np.argsort(ix)
for i,j in enumerate(order):
    a.scatter(x[ix[j]],v[j],s=56,c=[P[j]],edgecolors='white',zorder=6,linewidth=1.1)
    loc=x[0]+(x[-1]-x[0])*(i+.5)/len(ix)
    a.annotate(f'{h[j+1]}   {v[j]:.2f}',xy=(x[ix[j]],v[j]),xytext=(loc,y1+span*.236),arrowprops=dict(arrowstyle='-',lw=1,color=P[j]),color=P[j],weight='bold',fontsize=10,ha='center',va='bottom')
a.set_ylim(withPadding(Y,.07,.40));axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
lineSet(a,x,Y,h,false,false);
[v,ix]=max(Y,[],1);y1=max(v);span=max(y1-min(Y,[],'all'),1e-9);
[~,order]=sort(ix);
for i=1:numel(ix)
    j=order(i);loc=x(1)+(x(end)-x(1))*(i-.5)/numel(ix);
    plot(a,[x(ix(j)) loc],[v(j) y1+.224*span],'-','Color',P(j,:),'LineWidth',.95);
    scatter(a,x(ix(j)),v(j),66,P(j,:),'filled','MarkerEdgeColor','w');
    text(a,loc,y1+.236*span,sprintf('%s   %.2f',h{j+1},v(j)),'HorizontalAlignment','center','VerticalAlignment','bottom','Color',P(j,:),'FontWeight','bold');
end
ylim(a,withPadding(Y,.07,.40));labelAxes(a,xl,yl);
@@ relative_base slope_track align_peak
x=D[:,0];Y=D[:,1:]
a,b=panel(f,2,1)
f.subplots_adjust(hspace=.33,top=.87,bottom=.115)
lineSet(a,x,Y,h,trace,False)
axes_label(a,None,yl)
if KEY=='align_peak':
    for i,y in enumerate(Y.T):
        t=x[y.argmax()];trace(b,x-t,y,i,None,False)
        a.scatter(t,y.max(),s=35,color=P[i],ec='white',zorder=4)
    b.axvline(0,color=grey,lw=1,ls=':')
    axes_label(b,'Time from peak (s)',yl)
else:
    for i,y in enumerate(Y.T):
        if KEY=='relative_base' and i==0:continue
        z=y-Y[:,0] if KEY=='relative_base' else np.gradient(y,x)
        trace(b,x,z,i,None,False)
    b.axhline(0,color=grey,lw=.9)
    b.set_xlim(x[0],x[-1])
    axes_label(b,xl,'Difference vs '+h[1] if KEY=='relative_base' else 'Rate per second')
%%
x=D(:,1);Y=D(:,2:end);
aa=panels(f,2,1);a=aa(1);b=aa(2);
lineSet(a,x,Y,h,false,true);labelAxes(a,'',yl);
if strcmp(key,'align_peak')
    for i=1:size(Y,2)
        [v,idx]=max(Y(:,i));
        drawLine(b,x-x(idx),Y(:,i),i,'',false);
        scatter(a,x(idx),v,40,P(i,:),'filled','MarkerEdgeColor','w');
    end
    xline(b,0,':','Color',grey);
    labelAxes(b,'Time from peak (s)',yl);
else
    for i=1:size(Y,2)
        if strcmp(key,'relative_base')
            if i==1,continue;end
            z=Y(:,i)-Y(:,1); yLabel=['Difference vs ' h{2}];
        else
            z=gradient(Y(:,i),x);yLabel='Rate per second';
        end
        drawLine(b,x,z,i,'',false);
    end
    yline(b,0,'-','Color',grey,'LineWidth',.9);xlim(b,[x(1) x(end)]);
    labelAxes(b,xl,yLabel);
end
@@ line_gaps async_lines
if KEY=='line_gaps':
    x=D[:,0]
    for i,y in enumerate(D[:,1:].T):
        trace(a,x,y,i,h[i+1],False)
        start=np.flatnonzero(np.isfinite(y[:-1])&np.isnan(y[1:]))
        end=np.flatnonzero(np.isnan(y[:-1])&np.isfinite(y[1:]))+1
        pick=np.r_[start,end];a.scatter(x[pick],y[pick],s=31,fc='white',ec=P[i],lw=1.3,zorder=4)
else:
    for i in range(D.shape[1]//2):
        t,y=D[:,2*i:2*i+2].T;mask=np.isfinite(t+y)
        trace(a,t[mask],y[mask],i,h[2*i+1]+' / '+str(mask.sum()),True,ms=4.4,markevery=1,lw=1.35)
legend(a,4);axes_label(a,xl,yl)
%%
if strcmp(key,'line_gaps')
    x=D(:,1);labels=h(2:end);L=gobjects(1,numel(labels));
    for i=1:numel(labels)
        y=D(:,i+1);L(i)=drawLine(a,x,y,i,labels{i},false);
        pick=[find(isfinite(y(1:end-1)) & isnan(y(2:end)));find(isnan(y(1:end-1)) & isfinite(y(2:end)))+1];
        scatter(a,x(pick),y(pick),36,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',1.3);
    end
else
    labels=h(2:2:end);L=gobjects(1,numel(labels));
    for i=1:numel(labels)
        t=D(:,2*i-1);y=D(:,2*i);sel=isfinite(t+y);
        labels{i}=sprintf('%s / %d',labels{i},sum(sel));
        L(i)=drawLine(a,t(sel),y(sel),i,labels{i},true,'MarkerIndices',1:sum(sel),'MarkerSize',4.3,'LineWidth',1.3);
    end
end
topLegend(a,L,labels,4);labelAxes(a,xl,yl);
