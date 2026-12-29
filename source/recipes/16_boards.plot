@@ impact_board tracking_board
x=D[:,0];Y=D[:,1:]
tracking=KEY=='tracking_board';rows=Y.shape[1]
a=f.add_axes([.098,.584,.464,.266]);b=f.add_axes([.674,.584,.269,.266])
c=f.add_axes([.098,.117,.464,.268]);d=f.add_axes([.674,.117,.269,.268])
f.delaxes(f.axes[0])
lineSet(a,x,Y,h,trace,False,False)
idx=np.argmax(np.max(abs(Y[:,1:]-Y[:,[0]]),axis=1)) if tracking else Y[:,0].argmax()
span=(x[-1]-x[0])*.065;loc=x[idx]
box=windowRange(x,Y,o['zoom'] if o['zoom'] is not None else [max(x[0],loc-span),min(x[-1],loc+span)],[.24,.39])
zoomDraw(b,x,Y,box,trace,True)
u,v,lo,hi=box
a.add_patch(Rectangle((u,lo),v-u,hi-lo,fc='none',ec=ink,ls='--',lw=1))
a.set_ylim(withPadding(np.r_[Y.ravel(),lo,hi]))
for side,top in enumerate([lo,hi]):
    f.add_artist(ConnectionPatch((v,top),(0,side),'data','axes fraction',axesA=a,axesB=b,color=grey,lw=.8,ls='--',alpha=.62))
b.yaxis.tick_right();b.xaxis.set_major_locator(MaxNLocator(4))
for sp in b.spines.values():sp.set_visible(True)
axes_label(a,xl,yl,'a)  Full response');axes_label(b,xl,None,'b)  Detail')
if tracking:
    R=Y[:,1:]-Y[:,[0]]
    for i,z in enumerate(R.T): trace(c,x,z,i+1,None,False,lw=1.15)
    c.axhline(0,color=grey,lw=.75);c.set_xlim(x[0],x[-1]);axes_label(c,xl,'Error','c)  Relative to '+h[1])
    histSeries(d,R.ravel(),22,P[0]);axes_label(d,'Error','Count','d)  Pooled residuals')
else:
    from scipy.integrate import cumulative_trapezoid
    for i,z in enumerate(Y.T):
        trace(c,x,cumulative_trapezoid(z,x,initial=0),i,None,False)
        a.scatter(x[z.argmax()],z.max(),ec='white',fc=[P[i]],s=24,lw=.4,zorder=5)
    c.set_xlim(x[0],x[-1]);axes_label(c,xl,'Impulse (N s)','c)  Accumulated impulse')
    peaks=Y.max(0)
    d.bar(np.arange(1,rows+1),peaks,color=P[:rows],width=.63)
    for j,t in enumerate(peaks):d.text(j+1,t+peaks.max()*.02,f'{t:.1f}',ha='center',fontsize=8.3)
    tickText(d,h[1:]);d.set_ylim(0,peaks.max()*1.23);axes_label(d,'Channel','Force (N)','d)  Peak force')
f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.002),ncol=6)
%%
x=D(:,1);Y=D(:,2:end);tracking=strcmp(key,'tracking_board');cols=size(Y,2);
a.Position=[.099 .584 .464 .266];
b=axes('Parent',f,'Position',[.674 .584 .269 .266]);hold(b,'on');
c=axes('Parent',f,'Position',[.099 .117 .464 .268]);hold(c,'on');
d=axes('Parent',f,'Position',[.674 .117 .269 .268]);hold(d,'on');
L=lineSet(a,x,Y,h,false,false);
if tracking
    [~,idx]=max(max(abs(Y(:,2:end)-Y(:,1)),[],2));
else
    [~,idx]=max(Y(:,1));
end
span=(x(end)-x(1))*.065;loc=x(idx);
reg=o.zoom;if isempty(reg),reg=[max(x(1),loc-span) min(x(end),loc+span)];end
reg=windowRange(x,Y,reg,[.24 .39]);zoomDraw(b,x,Y,reg,true);
rectangle(a,'Position',[reg(1) reg(3) diff(reg(1:2)) diff(reg(3:4))],'EdgeColor',ink,'LineStyle','--');
ylim(a,withPadding([Y(:);reg(3:4)']));b.YAxisLocation='right';box(b,'on');
labelAxes(a,xl,yl,'a)  Full response');labelAxes(b,xl,'','b)  Detail');
if tracking
    R=Y(:,2:end)-Y(:,1);
    for i=1:size(R,2),drawLine(c,x,R(:,i),i+1,'',false,'LineWidth',1.15);end
    yline(c,0,'Color',grey);xlim(c,[x(1) x(end)]);labelAxes(c,xl,'Error',['c)  Relative to ' h{2}]);
    histSeries(d,R(:),22,P(1,:));labelAxes(d,'Error','Count','d)  Pooled residuals');
else
    for i=1:cols
        z=Y(:,i);drawLine(c,x,cumtrapz(x,z),i,'',false);
        [val,ix]=max(z);scatter(a,x(ix),val,26,P(i,:),'filled','MarkerEdgeColor','w');
    end
    xlim(c,[x(1) x(end)]);labelAxes(c,xl,'Impulse (N s)','c)  Accumulated impulse');
    peaks=max(Y,[],1);bars=bar(d,1:cols,peaks,.63,'FaceColor','flat','EdgeColor','none');bars.CData=P(1:cols,:);
    for j=1:cols,text(d,j,peaks(j)+max(peaks)*.05,sprintf('%.1f',peaks(j)),'HorizontalAlignment','center','FontSize',8.3);end
    tickText(d,h(2:end));ylim(d,[0 max(peaks)*1.23]);labelAxes(d,'Channel','Force (N)','d)  Peak force');
end
lg=topLegend(a,L,h(2:end),6);lg.Position=[.18 .934 .67 .054];a.Position=[.099 .584 .464 .266];
drawnow;mp=a.Position;dp=b.Position;xr=xlim(a);yr=ylim(a);
for side=0:1
    xx=[mp(1)+mp(3)*(reg(2)-xr(1))/diff(xr) dp(1)];
    yy=[mp(2)+mp(4)*(reg(3+side)-yr(1))/diff(yr) dp(2)+side*dp(4)];
    annotation(f,'line',xx,yy,'Color',grey,'LineWidth',.8,'LineStyle','--');
end
@@ event_board time_dist drift_board motion_board
x=D[:,0];Y=D[:,1:]
if KEY=='event_board':
    a,b=panel(f,2,1,sharex=True,gridspec_kw={'height_ratios':[1.5,1]})
    f.subplots_adjust(left=.12,top=.925,right=.843,bottom=.123,hspace=.39)
    im=a.imshow(Y.T,extent=[x.min(),x.max(),Y.shape[1]+.5,.5],aspect='auto',cmap=cm,interpolation='nearest');a.grid(False)
    f.colorbar(im,cax=f.add_axes([.865,.557,.017,.343]),label='Response')
    mu=Y.mean(1);err=stats.sem(Y,axis=1)
    band(b,x,mu-err,mu+err,P[0],.23);trace(b,x,mu,0,None,False)
    for ax in (a,b):ax.axvline(0,color=ink,ls='--',lw=1)
    axes_label(a,None,'Trial','a)  Event-locked trials');axes_label(b,xl,yl,'b)  Mean ± SE')
elif KEY=='time_dist':
    a,b=panel(f,1,2,gridspec_kw={'width_ratios':[1.6,1]})
    f.subplots_adjust(top=.776,wspace=.29,left=.113,right=.97,bottom=.157)
    lineSet(a,x,Y,h,trace,False,False)
    ix=np.array_split(np.arange(len(x)),3)
    for i,j in enumerate(ix):
        vspan(a,x[j[0]],x[j[-1]],P[i],.1)
        z=Y[j].ravel();kdeShape(b,i+1,z,P[i]);boxGlyph(b,i+1,z,P[i],.13,False,False)
    tickText(b,['I','II','III']);b.set_xlim(.5,3.5)
    bounds=withPadding(Y,.125,.125);a.set_ylim(bounds);b.set_ylim(bounds)
    axes_label(a,xl,yl,'a)  Three operating phases');axes_label(b,'Phase',None,'b)  Pooled samples')
    f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.973),ncol=6)
elif KEY=='drift_board':
    a,b=panel(f,2,1,sharex=True);f.subplots_adjust(hspace=.386,bottom=.122,top=.906)
    z=Y[:,0];win=21;q=x[win//2:-win//2+1]
    mu=rolling(z,win);sd=np.std(np.lib.stride_tricks.sliding_window_view(z,win),axis=1,ddof=1)
    a.plot(x,z,lw=.95,c=tint(P[0],.37))
    a.plot(q,mu,lw=2.1,c=P[1])
    band(b,q,np.zeros(len(q)),sd,P[2],.23);b.plot(q,sd,c=P[2],lw=1.6)
    axes_label(a,None,yl,'a)  Raw signal and moving mean');axes_label(b,xl,'Local SD','b)  Variation over 21 samples')
else:
    f.clear();a=f.add_axes([.108,.175,.39,.642]);b=f.add_axes([.642,.595,.32,.264]);c=f.add_axes([.642,.155,.32,.264])
    u,v=D[:,1:3].T;velocity=np.gradient(D[:,1:3],x,axis=0);accel=np.gradient(velocity,x,axis=0)
    color=a.scatter(u,v,c=x,cmap=cm,ec=grey,lw=.22,s=17);a.set_aspect('equal')
    a.scatter(u[0],v[0],marker='*',s=116,color=P[1],zorder=5);axes_label(a,xl,yl,'a)  Path and start point')
    for ax,z,i,lab,cap in [(b,velocity,1,'m/s','b)  Speed'),(c,accel,2,'m/s²','c)  Acceleration')]:
        trace(ax,x,np.linalg.norm(z,axis=1),i,None,False,ls='-')
        axes_label(ax,'Time (s)',lab,cap)
%%
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'event_board')
    a.Position=[.12 .557 .723 .343];b=axes('Parent',f,'Position',[.12 .127 .723 .274]);hold(b,'on');
    imagesc(a,x,1:size(Y,2),Y');a.YDir='reverse';grid(a,'off');axis(a,'tight');cb=colorbar(a);
    cb.Label.String='Response';cb.Position=[.865 .557 .017 .343];a.Position=[.12 .557 .723 .343];
    mu=mean(Y,2);err=std(Y,0,2)/sqrt(size(Y,2));
    band(b,x,mu-err,mu+err,P(1,:),.23);drawLine(b,x,mu,1,'',false);xlim(b,[x(1) x(end)]);
    for ax=[a b],xline(ax,0,'--','Color',ink,'LineWidth',1);end
    labelAxes(a,'','Trial','a)  Event-locked trials');labelAxes(b,xl,yl,'b)  Mean ± SE');
elseif strcmp(key,'time_dist')
    a.Position=[.106 .155 .469 .626];b=axes('Parent',f,'Position',[.663 .155 .303 .626]);hold(b,'on');
    L=lineSet(a,x,Y,h,false,false);lim=withPadding(Y,.125,.125);ylim(a,lim);ylim(b,lim);
    n=numel(x);bounds=[0 cumsum(floor(n/3)+(1:3<=mod(n,3)))];
    for i=1:3
        j=bounds(i)+1:bounds(i+1);vspan(a,x(j(1)),x(j(end)),P(i,:),.1);
        z=Y(j,:);kdeShape(b,i,z(:),P(i,:));boxGlyph(b,i,z(:),P(i,:),.13,false,false);
    end
    tickText(b,{'I','II','III'});xlim(b,[.5 3.5]);
    labelAxes(a,xl,yl,'a)  Three operating phases');labelAxes(b,'Phase','','b)  Pooled samples');
    lg=topLegend(a,L,h(2:end),6);lg.Position=[.18 .9 .67 .054];a.Position=[.106 .155 .469 .626];
elseif strcmp(key,'drift_board')
    aa=panels(f,2,1);a=aa(1);b=aa(2);
    z=Y(:,1);win=21;q=x(11:end-10);mu=rolling(z,win);sd=movstd(z,win,0,'Endpoints','discard');
    plot(a,x,z,'Color',tint(P(1,:),.37),'LineWidth',.95);plot(a,q,mu,'Color',P(2,:),'LineWidth',2.1);
    band(b,q,zeros(size(q)),sd,P(3,:),.23);plot(b,q,sd,'Color',P(3,:),'LineWidth',1.6);xlim(b,[x(1) x(end)]);
    labelAxes(a,'',yl,'a)  Raw signal and moving mean');labelAxes(b,xl,'Local SD','b)  Variation over 21 samples');
else
    a.Position=[.108 .175 .39 .642];b=axes('Parent',f,'Position',[.642 .595 .32 .264]);hold(b,'on');
    c=axes('Parent',f,'Position',[.642 .155 .32 .264]);hold(c,'on');u=D(:,2);v=D(:,3);
    vel=[gradient(u,x) gradient(v,x)];acc=[gradient(vel(:,1),x) gradient(vel(:,2),x)];
    scatter(a,u,v,17,x,'filled','MarkerEdgeColor',grey,'LineWidth',.22);
    scatter(a,u(1),v(1),118,P(2,:),'p','filled');axis(a,'equal');labelAxes(a,xl,yl,'a)  Path and start point');
    drawLine(b,x,sqrt(sum(vel.^2,2)),2,'',false,'LineStyle','-');
    drawLine(c,x,sqrt(sum(acc.^2,2)),3,'',false,'LineStyle','-');
    labelAxes(b,'Time (s)','m/s','b)  Speed');labelAxes(c,'Time (s)','m/s²','c)  Acceleration');
end
@@ error_rose
x,y=D[:,:2].T;rho=np.hypot(x,y);theta=np.arctan2(y,x)%(2*np.pi)
f.clear();a=f.add_axes([.098,.212,.369,.602]);b=f.add_axes([.603,.541,.28,.338],projection='polar');c=f.add_axes([.603,.126,.31,.245])
a.quiver(np.zeros_like(x),np.zeros_like(y),x,y,angles='xy',scale_units='xy',scale=1,alpha=.33,color=P[0],width=.0037)
a.quiver(0,0,x.mean(),y.mean(),angles='xy',scale_units='xy',scale=1,color=P[1],width=.017,zorder=5)
lim=1.06*abs(D[:,:2]).max();a.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal')
axes_label(a,'X error','Y error','a)  Errors and mean vector')
bins=np.linspace(0,2*np.pi,17);freq=np.histogram(theta,bins)[0]
b.bar(bins[:-1]+np.pi/16,freq,width=.365,color=P[1],alpha=.8,edgecolor='white')
b.yaxis.set_major_locator(MaxNLocator(3,integer=True));b.tick_params(labelsize=7);b.set_title('b)  Direction',pad=42)
histSeries(c,rho,17,P[2]);axes_label(c,'Error magnitude','Count','c)  Magnitude')
%%
x=D(:,1);y=D(:,2);rho=hypot(x,y);theta=mod(atan2(y,x),2*pi);
a.Position=[.098 .212 .369 .602];b=polaraxes('Parent',f,'Position',[.603 .541 .28 .338]);hold(b,'on');
c=axes('Parent',f,'Position',[.603 .126 .31 .245]);hold(c,'on');
quiver(a,zeros(size(x)),zeros(size(y)),x,y,0,'Color',tint(P(1,:),.64),'LineWidth',.55);
quiver(a,0,0,mean(x),mean(y),0,'Color',P(2,:),'LineWidth',3.1,'MaxHeadSize',1.6);
lim=1.06*max(abs(D(:,1:2)),[],'all');axis(a,'equal');xlim(a,[-lim lim]);ylim(a,[-lim lim]);
labelAxes(a,'X error','Y error','a)  Errors and mean vector');
polarhistogram(b,theta,linspace(0,2*pi,17),'FaceColor',P(2,:),'FaceAlpha',.8,'EdgeColor','w');b.FontSize=8.5;title(b,'b)  Direction');
histSeries(c,rho,17,P(3,:));labelAxes(c,'Error magnitude','Count','c)  Magnitude');
