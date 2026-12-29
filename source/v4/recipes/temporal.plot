@@ hazard_steps
times,ev,g=D.T;groups=np.unique(g);m=len(groups)
if times.min()<0 or not np.isin(ev,[0,1]).all() or times.max()<=0:raise ValueError('Nonnegative follow-up and 0/1 event indicators required')
stop=times.max()*1.02
ticks=np.linspace(0,np.floor(times.max()) if times.max()>=1 else times.max(),6)
a.set_position([.123,.423,.802,.439]);b=f.add_axes([.056,.123,.936,.195])
a.set(xlim=(0,stop),xticks=ticks)
a.grid(axis='x',color='#ced8e2',lw=.58)
b.set(xlim=(-stop/12,stop*13/12),xticks=[]);rowFrame(b,[f'G{v:g}' for v in groups],m)
for j,k in enumerate(groups):
    v=times[g==k];events=ev[g==k];t=np.unique(v)
    risk=np.array([np.sum(v>=x) for x in t])
    count=np.array([np.sum(events[v==x]) for x in t])
    H=np.r_[0,np.cumsum(count/risk)]
    xx,yy=stepCoords(np.r_[0,t],H)
    trace(a,xx,yy,j,f'G{k:g}    {int(events.sum())}/{len(v)} events',False)
    cens=v[events==0]
    a.plot(cens,H[np.searchsorted(t,cens,side='right')],ls='none',marker='+',ms=5.45,mew=1,c=P[j])
    for z in ticks:centerLabel(b,z,j+1,str(np.sum(v>=z)),10.05,'center',j==0)
a.set_ylim(bottom=0);a.set_ylabel('Cumulative hazard')
legend(a,min(3,m));b.set_xlabel('Number at risk just before each time   /   '+xl,fontsize=10.15)
%%
times=D(:,1);ev=D(:,2);g=D(:,3);groups=unique(g);m=numel(groups);
assert(min(times)>=0 && max(times)>0 && all(ismember(ev,[0 1])),'Nonnegative follow-up and 0/1 event indicators required.');
stop=max(times)*1.02;last=max(times);if last>=1,last=floor(last);end;ticks=linspace(0,last,6);
a.Position=[.123 .423 .802 .439];b=axes('Parent',f,'Position',[.056 .123 .936 .195]);hold(b,'on');
xlim(a,[0 stop]);xticks(a,ticks);set(a,'XGrid','on','GridAlpha',.25);
xlim(b,[-stop/12 stop*13/12]);xticks(b,[]);rowFrame(b,cellstr(compose('G%g',groups)),m);
handles=gobjects(1,m);names=cell(1,m);
for j=1:m
    k=groups(j);v=times(g==k);events=ev(g==k);t=unique(v);
    risk=arrayfun(@(u)sum(v>=u),t);cnt=arrayfun(@(u)sum(events(v==u)),t);
    H=[0;cumsum(cnt./risk)];[xx,yy]=stepCoords([0;t],H);
    names{j}=sprintf('G%g    %d/%d events',k,sum(events),numel(v));
    handles(j)=drawLine(a,xx,yy,j,names{j},false);
    cens=v(events==0);[~,ii]=ismember(cens,t);plot(a,cens,H(ii+1),'+','MarkerSize',5.45,'LineWidth',1,'Color',P(j,:));
    for z=ticks,centerLabel(b,z,j,sprintf('%d',sum(v>=z)),10.05,'center',j==1);end
end
limits=ylim(a);ylim(a,[0 limits(2)]);ylabel(a,'Cumulative hazard');
doubleLegend(a,handles,names,min(3,m));xlabel(b,['Number at risk just before each time   /   ' xl],'FontSize',10.15);
@@ dual_axis
x,y,z=D.T
if np.any(np.diff(x)<=0):raise ValueError('Time must increase')
right=a.twinx();a.set_position([.087,.165,.385,.678]);b=f.add_axes([.669,.165,.296,.678])
u=a.plot(x,y,c=P[0],lw=1.4,label=h[1])[0]
v=right.plot(x,z,c=P[1],lw=1.55,ls='--',label=h[2])[0]
a.set_xlim(x[0],x[-1]);a.set_ylim(spanPad(y,.08));right.set_ylim(spanPad(z,.08));right.grid(False)
a.set_ylabel(yl);right.set_ylabel('Force (N)');a.set_xlabel(xl)
doubleLegend(a,[u,v],h[1:3],2)
b.plot(y,z,c=tint(P[0],.76),lw=.78,zorder=1)
for i,idx in enumerate(np.array_split(np.arange(len(x)),3)):
    b.scatter(y[idx],z[idx],s=20,c=[tint(P[i],.32)],edgecolors=[P[i]],lw=.5,marker=['o','s','^'][i],label=['Early','Mid','Late'][i],zorder=2)
axes_label(b,yl,'Force (N)')
b.legend(loc='lower center',bbox_to_anchor=(.5,1.015),borderaxespad=0,ncol=3,columnspacing=.79,handletextpad=.2,handlelength=1.2,fontsize=9.15)
%%
x=D(:,1);y=D(:,2);z=D(:,3);assert(all(diff(x)>0),'Time must increase.');
a.Position=[.087 .165 .385 .678];b=axes('Parent',f,'Position',[.669 .165 .296 .678]);hold(b,'on');
yyaxis(a,'left');u=plot(a,x,y,'Color',P(1,:),'LineWidth',1.4);ylabel(a,yl);a.YAxis(1).Color='k';ylim(a,spanPad(y,.08));
yyaxis(a,'right');v=plot(a,x,z,'--','Color',P(2,:),'LineWidth',1.55);ylabel(a,'Force (N)');a.YAxis(2).Color='k';ylim(a,spanPad(z,.08));
xlabel(a,xl);xlim(a,[x(1) x(end)]);doubleLegend(a,[u v],h(2:3),2);
plot(b,y,z,'Color',tint(P(1,:),.76),'LineWidth',.78);
n=numel(y);ix=[0 cumsum(floor(n/3)+((1:3)<=mod(n,3)))];handles=gobjects(1,3);mk={'o','s','^'};
for j=1:3
    I=ix(j)+1:ix(j+1);
    handles(j)=scatter(b,y(I),z(I),20,'MarkerFaceColor',tint(P(j,:),.32),'MarkerEdgeColor',P(j,:),'LineWidth',.5,'Marker',mk{j});
end
xlim(b,spanPad(y,.09));ylim(b,spanPad(z,.09));labelAxes(b,yl,'Force (N)');
lg=doubleLegend(b,handles,{'Early','Mid','Late'},3);lg.FontSize=9.15;lg.ItemTokenSize=[12 11];
@@ rolling_trend
x,y=D.T
if len(x)<16 or (np.diff(x)<=0).any():raise ValueError('Use at least 16 ordered observations')
mu=rolling(y,15);sd=np.std(np.lib.stride_tricks.sliding_window_view(y,15),axis=1,ddof=1)
t=x[7:-7];e=y[7:-7]-mu
a.set_position([.113,.476,.846,.369]);b=f.add_axes([.113,.149,.846,.242])
a.fill_between(t,mu-sd,mu+sd,color=tint(P[0],.74),lw=0,label='±1 window SD')
a.plot(x,y,color=tint(P[0],.26),lw=.98,label='Raw')
a.plot(t,mu,color=P[1],lw=1.87,label='Moving mean (15)')
a.set(xlim=(x[0],x[-1]),xticks=[],ylabel=yl)
legend(a,3)
b.vlines(t,0,e,colors=np.array([P[0],P[1]])[(e<0).astype(int)],lw=1.37)
b.axhline(0,c='#464d56',lw=.9)
axes_label(b,xl,'Raw − mean');b.set_xlim(x[0],x[-1])
%%
x=D(:,1);y=D(:,2);assert(numel(x)>=16 && all(diff(x)>0),'Use at least 16 ordered observations.');
mu=rolling(y,15);sig=movstd(y,15,0,'Endpoints','discard');t=x(8:end-7);e=y(8:end-7)-mu;
a.Position=[.113 .476 .846 .369];b=axes('Parent',f,'Position',[.113 .149 .846 .242]);hold(b,'on');
p=patch(a,[t;flipud(t)],[mu-sig;flipud(mu+sig)],tint(P(1,:),.74),'EdgeColor','none');
u=plot(a,x,y,'Color',tint(P(1,:),.26),'LineWidth',.98);
v=plot(a,t,mu,'Color',P(2,:),'LineWidth',1.87);xticks(a,[]);ylabel(a,yl);xlim(a,[x(1) x(end)]);
ylim(a,spanPad([y;mu-sig;mu+sig],.08));doubleLegend(a,[p u v],{'±1 window SD','Raw','Moving mean (15)'},3);
for j=1:2
    m=(e<0)==(j==2);
    plot(b,[t(m) t(m)]',[zeros(sum(m),1) e(m)]','Color',P(j,:),'LineWidth',1.37);
end
plot(b,x([1 end]),[0 0],'Color',[.27 .3 .34],'LineWidth',.9);
xlim(b,[x(1) x(end)]);ylim(b,spanPad([e;0],.08));labelAxes(b,xl,'Raw − mean');
