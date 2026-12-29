@@ residual_map
x=D[:,0];Y=D[:,1:];R=(Y-np.median(Y,axis=1,keepdims=True)).T
a,b=panel(f,2,1)
a.set_position([.11,.555,.755,.318]);b.set_position([.11,.134,.755,.292])
lineSet(a,x,Y,h,trace,False)
axes_label(a,None,yl)
m=np.max(np.abs(R))
im=b.imshow(R,extent=(x[0],x[-1],len(R)+.5,.5),aspect='auto',vmin=-m,vmax=m,cmap=div,interpolation='nearest')
cax=f.add_axes([.891,.134,.016,.292])
f.colorbar(im,cax=cax);b.grid(False);tickText(b,h[1:],True);axes_label(b,xl,'Channel','Deviation from channel median')
%%
x=D(:,1);Y=D(:,2:end);R=(Y-median(Y,2))';
a.Position=[.112 .55 .77 .31];lineSet(a,x,Y,h,false,true);
a.Position=[.112 .55 .77 .31];labelAxes(a,'',yl);
b=axes('Parent',f,'Position',[.112 .136 .77 .293]);hold(b,'on');
m=max(abs(R),[],'all');imagesc(b,x,1:size(R,1),R);b.YDir='reverse';
colormap(b,div);clim(b,[-m m]);grid(b,'off');colorbar(b);
xlim(b,[x(1) x(end)]);ylim(b,[.5 size(R,1)+.5]);b.Position=[.112 .136 .77 .293];
tickText(b,h(2:end),true);labelAxes(b,xl,'Channel','Deviation from channel median');
@@ paired_sources
x=D[:,0]
for i in range((D.shape[1]-1)//2):
    trace(a,x,D[:,1+2*i],i,'M'+str(i+1)+'  observed',True,ls='-',lw=1.27,ms=4.3)
    trace(a,x,D[:,2+2*i],i,'M'+str(i+1)+'  fitted',False,ls='--',lw=2)
legend(a,3);axes_label(a,xl,yl)
a.set_xlim(x[0],x[-1])
%%
x=D(:,1);L=gobjects(1,size(D,2)-1);names=cell(size(L));
for i=1:(size(D,2)-1)/2
    names{2*i-1}=sprintf('M%d  observed',i);names{2*i}=sprintf('M%d  fitted',i);
    L(2*i-1)=drawLine(a,x,D(:,2*i),i,'',true,'LineStyle','-','LineWidth',1.27,'MarkerSize',4.3);
    L(2*i)=drawLine(a,x,D(:,2*i+1),i,'',false,'LineStyle','--','LineWidth',2);
end
topLegend(a,L,names,3);labelAxes(a,xl,yl);xlim(a,[x(1) x(end)]);
@@ stagger_step step_plot
x=D[:,0];Y=D[:,1:]
if KEY=='step_plot':Y=Y[:,:1]
for i,y in enumerate(Y.T):
    xx,yy=stepCoords(x,y)
    trace(a,xx,yy,i,h[i+1],False)
    ind=np.arange(len(x)) if KEY=='step_plot' else np.array([np.argmax(np.diff(y))+1])
    a.scatter(x[ind],y[ind],c='white',s=38,edgecolors=P[i],lw=1.4,zorder=4)
    if KEY=='stagger_step':a.vlines(x[ind],np.min(Y),y[ind],ls=':',color=P[i],lw=1.0)
if KEY=='stagger_step':legend(a)
axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'step_plot'),Y=Y(:,1);end
L=gobjects(1,size(Y,2));
for i=1:size(Y,2)
    y=Y(:,i);[xx,yy]=stepCoords(x,y);
    L(i)=drawLine(a,xx,yy,i,h{i+1},false);
    if strcmp(key,'step_plot'),ind=1:numel(x);
    else
        [~,ind]=max(diff(y));ind=ind+1;
        plot(a,[x(ind) x(ind)],[min(Y,[],'all') y(ind)],':','Color',P(i,:),'LineWidth',1);
    end
    scatter(a,x(ind),y(ind),44,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',1.4);
end
if strcmp(key,'stagger_step'),topLegend(a,L,h(2:end));end
labelAxes(a,xl,yl);
@@ ribbon_forecast
x=D[:,0];y=D[:,1];cut=x[np.where(np.isfinite(y))[0][-1]]
a.plot(x,y,c=ink,lw=1.9,label='Observed')
for i in range((D.shape[1]-2)//3):
    pred,lo,hi=D[:,2+3*i:5+3*i].T
    band(a,x,lo,hi,P[i],.2);trace(a,x,pred,i,f'Model {i+1}',False)
a.axvline(cut,ls=':',c=grey,lw=1.35)
a.set_xlim(x[0],x[-1]);legend(a);axes_label(a,xl,yl)
%%
x=D(:,1);y=D(:,2);cut=x(find(isfinite(y),1,'last'));
L=gobjects(1,1+(size(D,2)-2)/3);names=cell(size(L));
L(1)=plot(a,x,y,'Color',ink,'LineWidth',1.9);names{1}='Observed';
for i=1:numel(L)-1
    j=3+(i-1)*3;
    band(a,x,D(:,j+1),D(:,j+2),P(i,:),.2);
    names{i+1}=sprintf('Model %d',i);L(i+1)=drawLine(a,x,D(:,j),i,names{i+1},false);
end
xline(a,cut,':','Color',grey,'LineWidth',1.35);xlim(a,[x(1) x(end)]);
topLegend(a,L,names);labelAxes(a,xl,yl);
@@ semilog loglog function_curve
x=D[:,0];Y=D[:,1:]
lineSet(a,x,Y,h,trace,False)
if KEY!='function_curve':a.set_yscale('log')
if KEY=='loglog':a.set_xscale('log')
axes_label(a,xl,yl)
%%
x=D(:,1);Y=D(:,2:end);
lineSet(a,x,Y,h,false,true);
if ~strcmp(key,'function_curve'),a.YScale='log';a.YMinorGrid='off';end
if strcmp(key,'loglog'),a.XScale='log';a.XMinorGrid='off';end
labelAxes(a,xl,yl);
@@ area
x=D[:,0]
a.stackplot(x,D[:,1:].T,colors=P[:len(h)-1],labels=h[1:],alpha=.82,edgecolor='white',linewidth=.5)
a.set_xlim(x[0],x[-1]);a.set_ylim(bottom=0)
legend(a);axes_label(a,xl,'Total '+yl)
%%
x=D(:,1);G=area(a,x,D(:,2:end),'EdgeColor','w','LineWidth',.5);
for i=1:numel(G),G(i).FaceColor=tint(P(i,:),.18);end
xlim(a,[x(1) x(end)]);topLegend(a,G,h(2:end));labelAxes(a,xl,['Total ' yl]);
@@ dual_axis
x=D[:,0];b=a.twinx()
trace(a,x,D[:,1],0,'Current',False);trace(b,x,D[:,2],1,'Force',False)
a.set_ylabel(yl);b.set_ylabel('Force (N)');a.set_xlabel(xl)
b.grid(False);a.legend([a.lines[0],b.lines[0]],['Current','Force'],loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
a.set_xlim(x[0],x[-1])
%%
x=D(:,1);
yyaxis(a,'left');drawLine(a,x,D(:,2),1,'Current',false);ylabel(a,yl);a.YAxis(1).Color='k';
yyaxis(a,'right');drawLine(a,x,D(:,3),2,'Force',false);ylabel(a,'Force (N)');a.YAxis(2).Color='k';legend(a,'show','Location','northoutside','Orientation','horizontal','Box','off');
xlabel(a,xl);xlim(a,[x(1) x(end)]);
@@ residual_curve rolling_trend autocorrelation
x=D[:,0];y=D[:,1]
if KEY=='residual_curve':
    y=y-D[:,2];q=np.std(y,ddof=1)
    a.axhspan(-q,q,color=P[0],alpha=.11,label='±1 SD');a.axhline(0,c=grey,lw=.9)
    trace(a,x,y,0,'Residual',False,lw=1.18);yl='Residual'
elif KEY=='rolling_trend':
    a.plot(x,y,c=tint(P[0],.46),lw=1,label='Raw')
    trace(a,x[7:-7],rolling(y,15),1,'Moving mean (15)',False,ls='-',lw=2.12)
else:
    z=y-y.mean();ac=np.correlate(z,z,'full')[len(z)-1:]/(z@z)
    v=ac[:60];lag=np.arange(len(v))
    a.axhline(0,c=grey,lw=.8);a.vlines(lag,0,v,color=P[0],lw=1.4);a.scatter(lag,v,c=[P[0]],s=16)
    xl,yl='Lag (samples)','Autocorrelation'
legend(a);axes_label(a,xl,yl)
%%
x=D(:,1);y=D(:,2);
if strcmp(key,'residual_curve')
    y=y-D(:,3);q=std(y);
    L=gobjects(1,2);
    L(1)=band(a,x,-q*ones(size(y)),q*ones(size(y)),P(1,:),.11);L(1).HandleVisibility='on';yline(a,0,'Color',grey);
    L(2)=drawLine(a,x,y,1,'Residual',false,'LineWidth',1.18);yl='Residual';
    topLegend(a,L,{'±1 SD','Residual'});
elseif strcmp(key,'rolling_trend')
    L(1)=plot(a,x,y,'Color',tint(P(1,:),.46),'LineWidth',1);
    L(2)=drawLine(a,x(8:end-7),rolling(y,15),2,'Moving mean',false,'LineStyle','-','LineWidth',2.12);
    topLegend(a,L,{'Raw','Moving mean (15)'});
else
    z=y-mean(y);ac=conv(z,flipud(z))/(z'*z);v=ac(numel(z):min(numel(ac),numel(z)+59));
    stem(a,0:numel(v)-1,v,'Color',P(1,:),'LineWidth',1.2,'MarkerFaceColor',P(1,:),'MarkerSize',4);
    xl='Lag (samples)';yl='Autocorrelation';
end
labelAxes(a,xl,yl);
@@ event_raster
for i in np.unique(D[:,0]).astype(int):
    x=D[D[:,0]==i,1]
    a.vlines(x,i-.34,i+.34,lw=1.55,color=P[i-1])
a.set_yticks(np.unique(D[:,0]));a.grid(False,axis='y')
axes_label(a,xl,yl)
%%
for i=unique(D(:,1))'
    x=D(D(:,1)==i,2)';
    plot(a,[x;x],repmat([i-.34;i+.34],1,numel(x)),'Color',P(i,:),'LineWidth',1.55);
end
yticks(a,unique(D(:,1)));a.YGrid='off';labelAxes(a,xl,yl);
@@ broken_axis
x=D[:,0];a,b=panel(f,2,1,sharex=True)
f.subplots_adjust(hspace=.095,top=.94,bottom=.145)
for ax,i in [(a,2),(b,1)]:
    trace(ax,x,D[:,i],i-1,None,False)
    ax.set(xlim=(x[0],x[-1]),ylim=withPadding(D[:,i]))
    y=0 if i==2 else 1
    ax.plot([-.01,.01],[y-.04,y+.04],transform=ax.transAxes,color=ink,lw=1.25,clip_on=False)
a.tick_params(bottom=False)
b.set_xlabel(xl);f.supylabel(yl,x=.015,fontsize=11)
%%
x=D(:,1);
a.Position=[.14 .565 .80 .38];b=axes('Parent',f,'Position',[.14 .14 .80 .38]);hold(b,'on');
drawLine(a,x,D(:,3),2,'',false);drawLine(b,x,D(:,2),1,'',false);
xlim(a,[x(1) x(end)]);xlim(b,xlim(a));ylim(a,withPadding(D(:,3)));ylim(b,withPadding(D(:,2)));
a.XColor='k';a.XTickLabel=[];xlabel(b,xl);ylabel(a,yl);
for q=[.52 .565],annotation(f,'line',[.132 .148],[q-.013 q+.013],'Color',ink,'LineWidth',1.3);end
@@ trajectory2d lissajous
t,x,y=D[:,:3].T
if KEY=='trajectory2d':
    trace(a,x,y,0,'Reference',False)
    trace(a,D[:,4],D[:,5],1,'Measured',False);legend(a,2)
else:
    im=a.scatter(x,y,c=t,s=20,cmap=cm,edgecolors='none');f.colorbar(im,ax=a,label='Time (s)')
a.set_aspect('equal',adjustable='box')
axes_label(a,xl,yl)
%%
t=D(:,1);x=D(:,2);y=D(:,3);
if strcmp(key,'trajectory2d')
    L(1)=drawLine(a,x,y,1,'Reference',false);
    L(2)=drawLine(a,D(:,5),D(:,6),2,'Measured',false);topLegend(a,L,{'Reference','Measured'});
else
    scatter(a,x,y,20,t,'filled');cb=colorbar(a);cb.Label.String='Time (s)';
end
axis(a,'equal');labelAxes(a,xl,yl);
@@ lead_lag
x=D[:,0];y=D[:,1];z=D[:,2]
half=23;lags=np.arange(-14,15);centers=np.arange(half+14,len(x)-half-14,2)
R=np.array([[np.corrcoef(y[c-half:c+half+1],z[c-half+d:c+half+1+d])[0,1] for c in centers] for d in lags])
im=a.imshow(R,cmap=div,aspect='auto',extent=(x[centers[0]],x[centers[-1]],lags[0]-.5,lags[-1]+.5),vmin=-1,vmax=1,origin='lower',interpolation='nearest')
a.plot(x[centers],lags[R.argmax(0)],lw=1.4,c=ink);a.grid(False)
f.colorbar(im,ax=a,label='Correlation')
axes_label(a,xl,'Lag (samples)','Peak correlation in a 47-sample window')
%%
x=D(:,1);y=D(:,2);z=D(:,3);half=23;lags=-14:14;centers=half+15:2:numel(x)-half-14;
R=zeros(numel(lags),numel(centers));
for i=1:numel(lags)
    for j=1:numel(centers)
        ind=centers(j)+(-half:half);corr0=corrcoef(y(ind),z(ind+lags(i)));R(i,j)=corr0(1,2);
    end
end
imagesc(a,x(centers),lags,R);clim(a,[-1 1]);colormap(a,div);a.YDir='normal';axis(a,'tight');grid(a,'off');
[~,i0]=max(R,[],1);plot(a,x(centers),lags(i0),'Color',ink,'LineWidth',1.4);
cb=colorbar(a);cb.Label.String='Correlation';labelAxes(a,xl,'Lag (samples)','Peak correlation in a 47-sample window');
