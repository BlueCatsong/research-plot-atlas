@@ gradient_profiles frequency_fan
x=D[:,0];Y=D[:,1:];m=Y.shape[1]
if not np.all(np.diff(x)>0): raise ValueError('Use an increasing X column')
C=div(np.linspace(0,1,m))[:,:3]
fan=KEY=='frequency_fan'
a.set_position([.119,.155,.716,.744])
idx=Y.argmax(axis=0);peaks=Y[idx,np.arange(m)]
for j,y in enumerate(Y.T):
    trace(a,x,y,j,None,not fan and j in [0,m-1],color=C[j],ls='-',lw=o['width'] if j in (0,m-1) else o['width']*.81)
if fan:
    a.plot(x[idx],peaks,'o--',mfc='white',mec='black',color=ink,lw=1.01,ms=4.6,zorder=4)
    for j in [0,m-1]:
        a.annotate(f'{x[idx[j]]:.1f} Hz',(x[idx[j]],peaks[j]),
                   xytext=(0,13 if j else -30),textcoords='offset points',
                   ha='center',fontsize=9,weight='bold',bbox=dict(fc='white',ec='none',pad=1.4),
                   arrowprops=dict(arrowstyle='-',color=ink,lw=.95))
    a.set_ylim(*withPadding(Y,.05,.19))
else:
    a.set_ylim(*withPadding(Y,.06,.11))
a.set_xlim(x[0],x[-1])
cax=f.add_axes([.864,.19,.018,.658])
sm=mpl.cm.ScalarMappable(norm=Normalize(0,m-1),cmap=div)
cb=f.colorbar(sm,cax=cax,ticks=np.arange(m))
cb.ax.set_yticklabels(h[1:]);cb.set_label('Speed (rpm)' if fan else 'Level')
axes_label(a,xl,yl,'Peak migration' if fan else 'Response by ordered level')
%%
x=D(:,1);Y=D(:,2:end);m=size(Y,2);fan=strcmp(key,'frequency_fan');
assert(all(diff(x)>0),'Use an increasing X column.');
C=interp1(linspace(0,1,256),div,linspace(0,1,m));[peaks,idx]=max(Y,[],1);
for j=1:m
    wid=o.width*.81;if j==1 || j==m,wid=o.width;end
    drawLine(a,x,Y(:,j),j,'',~fan && (j==1 || j==m),'LineStyle','-','Color',C(j,:),'LineWidth',wid);
end
if fan
    plot(a,x(idx),peaks,'o--','MarkerFaceColor','w','Color',ink,'LineWidth',1,'MarkerSize',5);
    for j=[1 m]
        dy=.065;if j==1,dy=-.12;end
        ypos=peaks(j)+dy*(max(Y,[],'all')-min(Y,[],'all'));
        plot(a,[x(idx(j)) x(idx(j))],[peaks(j) ypos],'-','LineWidth',.85,'Color',ink);
        text(a,x(idx(j)),ypos,sprintf('%.1f Hz',x(idx(j))),'FontSize',10,'FontWeight','bold','BackgroundColor','w','HorizontalAlignment','center');
    end
    ylim(a,withPadding(Y,.05,.19));cap='Peak migration';lab='Speed (rpm)';
else
    ylim(a,withPadding(Y,.06,.11));cap='Response by ordered level';lab='Level';
end
xlim(a,[x(1) x(end)]);colormap(a,div);clim(a,[1 m]);
cb=colorbar(a);cb.Ticks=1:m;cb.TickLabels=h(2:end);cb.Label.String=lab;
a.Position=[.108 .14 .714 .768];cb.Position=[.857 .18 .019 .683];labelAxes(a,xl,yl,cap);
@@ profile_ribbons dose_response
x=D[:,0];islog=KEY=='dose_response'
if D.shape[1]!=33 or np.any(np.diff(x)<=0) or (islog and x.min()<=0):raise ValueError('Expected ascending x and 4 groups of 8 replicates')
if islog:a.set_xscale('log')
a.axhline(50,c=ink,lw=.94,ls=(0,(4,3)),zorder=1)
a.text(.014,50,'50%',transform=a.get_yaxis_transform(),va='bottom',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=1))
for j in range(4):
    R=D[:,1+8*j:9+8*j]
    mu=R.mean(1);delta=tcrit(8)*stats.sem(R,axis=1)
    band(a,x,mu-delta,mu+delta,P[j],.22)
    trace(a,x,mu,j,f'Group {j+1}',True,lw=o['width'])
a.set_xlim(x[0],x[-1]);a.set_ylim(*withPadding(np.r_[0,100,D[:,1:].ravel()],.025,.04))
axes_label(a,xl,yl+'  /  pointwise 95% CI');legend(a,4)
%%
x=D(:,1);islog=strcmp(key,'dose_response');
assert(size(D,2)==33 && all(diff(x)>0) && (~islog || all(x>0)),'Expected ascending x and 4 groups of 8 replicates.');
if islog,a.XScale='log';end
yline(a,50,'--','50%','Color',ink,'LineWidth',.94,'LabelHorizontalAlignment','left');
L=gobjects(1,4);
for j=1:4
    R=D(:,2+(j-1)*8:1+j*8);mu=mean(R,2);half=tcrit(8)*std(R,0,2)/sqrt(8);
    band(a,x,mu-half,mu+half,P(j,:),.22);
    L(j)=drawLine(a,x,mu,j,'',true);
end
xlim(a,[x(1) x(end)]);a0=D(:,2:end);ylim(a,withPadding([0;100;a0(:)],.025,.04));
labelAxes(a,xl,[yl '  /  pointwise 95% CI']);topLegend(a,L,compose('Group %d',1:4),4);
@@ event_cycle
x=D[:,0];Y=D[:,1:];i,j=np.unravel_index(np.argmax(Y),Y.shape)
dx=(x[-1]-x[0])*.1
q=o['zoom'] if o['zoom'] is not None else [max(x[0],x[i]-dx),min(x[-1],x[i]+dx)]
reg=windowRange(x,Y,q,[.3,.6]);a.set_position([.113,.157,.487,.66]);b=f.add_axes([.702,.157,.238,.66])
lineSet(a,x,Y,h,trace,True,False);a.set_ylim(*withPadding(np.r_[Y.ravel(),reg[2:]],.06,.20))
zoomDraw(b,x,Y,reg,trace,True)
a.add_patch(Rectangle((reg[0],reg[2]),reg[1]-reg[0],reg[3]-reg[2],facecolor=(*P[j],.046),ec='black',ls='--',lw=1))
for v,rel in zip(reg[2:],[0,1]):
    f.add_artist(ConnectionPatch((reg[1],v),(0,rel),'data','axes fraction',axesA=a,axesB=b,lw=.82,color=grey,ls=':'))
a.scatter(x[i],Y[i,j],s=45,ec='black',fc=P[j],zorder=4)
a.annotate(f'{h[j+1]}   {Y[i,j]:.1f}',(x[i],Y[i,j]),xytext=(0,12),textcoords='offset points',ha='center',weight='bold',fontsize=9)
b.yaxis.tick_right();b.xaxis.set_major_locator(MaxNLocator(3))
axes_label(a,xl,yl,'a)  Full cycle');axes_label(b,xl,None,'b)  Phase detail')
f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.981),ncol=min(5,Y.shape[1]))
%%
x=D(:,1);Y=D(:,2:end);[val,idx]=max(Y,[],'all');[ii,jj]=ind2sub(size(Y),idx);
dx=(x(end)-x(1))*.1;q=o.zoom;if isempty(q),q=[max(x(1),x(ii)-dx) min(x(end),x(ii)+dx)];end
reg=windowRange(x,Y,q,[.3 .6]);a.Position=[.11 .157 .49 .66];b=axes('Parent',f,'Position',[.702 .157 .228 .66]);hold(b,'on');
L=lineSet(a,x,Y,h,true,false);ylim(a,withPadding([Y(:);reg(3:4)'],.06,.20));
zoomDraw(b,x,Y,reg,true);b.YAxisLocation='right';
rectangle(a,'Position',[reg(1) reg(3) diff(reg(1:2)) diff(reg(3:4))],'LineStyle','--','EdgeColor','k','LineWidth',1);
scatter(a,x(ii),val,51,P(jj,:),'filled','MarkerEdgeColor','k');
yl0=ylim(a);text(a,x(ii),val+.046*diff(yl0),sprintf('%s   %.1f',h{jj+1},val),'HorizontalAlignment','center','FontWeight','bold','FontSize',10);
labelAxes(a,xl,yl,'a)  Full cycle');labelAxes(b,xl,'','b)  Phase detail');
lg=topLegend(a,L,h(2:end),size(Y,2));lg.Position=[.19 .921 .61 .051];a.Position=[.11 .157 .49 .66];
drawnow;pa=a.Position;pb=b.Position;
for j=0:1
    u=pa(1)+pa(3)*(reg(2)-x(1))/(x(end)-x(1));v=pa(2)+pa(4)*(reg(j+3)-yl0(1))/diff(yl0);
    annotation(f,'line',[u pb(1)],[v pb(2)+j*pb(4)],'Color',grey,'LineStyle',':','LineWidth',.83);
end
