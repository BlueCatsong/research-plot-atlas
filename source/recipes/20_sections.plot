@@ field_comparison
X,Y,A,B=rectGrid(D);x=X[0,:];y=Y[:,0];delta=B-A
i,k=np.unravel_index(np.argmax(abs(delta)),delta.shape)
L=max(np.max(abs(delta)),1e-12)
lim=withPadding(np.r_[A.ravel(),B.ravel()],0,0)
f.clear()
for j,Z in enumerate([A,B,delta]):
    l=.085+.484*(j%2);b=.582-.479*(j//2)
    ax=f.add_axes([l,b,.324,.34])
    lo,hi=(-L,L) if j==2 else lim
    im=ax.pcolormesh(X,Y,Z,cmap=div if j==2 else cm,vmin=lo,vmax=hi,shading='nearest',rasterized=True)
    ax.set(xlim=(x[0],x[-1]),ylim=(y[0],y[-1]))
    ax.axhline(y[i],color='k',lw=1.02,ls='--')
    ax.plot(x[k],y[i],marker='o',mfc='white',mec='black',mew=1.2,ms=5.6)
    cb=f.colorbar(im,cax=f.add_axes([l+.338,b,.012,.34]))
    cb.locator=MaxNLocator(5);cb.update_ticks()
    axes_label(ax,xl,yl,['a)  Field A','b)  Field B','c)  B − A'][j])
ax=f.add_axes([.569,.103,.356,.34])
trace(ax,x,A[i],0,'A');trace(ax,x,B[i],1,'B')
ax.axvline(x[k],color=ink,ls=':',lw=.96);ax.set_xlim(x[0],x[-1])
ax.set_ylim(*withPadding(np.r_[A[i],B[i]],.10,.31))
ax.legend(loc='upper right',ncol=2)
axes_label(ax,xl,'Field (a.u.)',f'd)  Section at y = {y[i]:.2f} mm')
%%
[X,Y,A,B]=rectGrid(D);x=X(1,:);y=Y(:,1);delta=B-A;
[L,loc]=max(abs(delta),[],'all');L=max(L,1e-12);[ii,kk]=ind2sub(size(delta),loc);
lim=withPadding([A(:);B(:)],0,0);
delete(a);Z={A,B,delta};caps={'a)  Field A','b)  Field B','c)  B − A'};
for j=1:3
    l=.085+.484*mod(j-1,2);b=.582-.479*floor((j-1)/2);pos=[l b .317 .338];
    ax=axes('Parent',f,'Position',pos);hold(ax,'on');
    % Sample-centred cells also work with irregularly spaced grids.
    xe=[x(1) (x(2:end)+x(1:end-1))/2 x(end)];
    ye=[y(1);(y(2:end)+y(1:end-1))/2;y(end)];
    pcolor(ax,xe,ye,Z{j}([1:end end],[1:end end]));shading(ax,'flat');
    ax.YDir='normal';xlim(ax,[x(1) x(end)]);ylim(ax,[y(1) y(end)]);
    if j==3,colormap(ax,div);clim(ax,[-L L]);else,colormap(ax,cm);clim(ax,lim);end
    yline(ax,y(ii),'k--','LineWidth',1.02);
    plot(ax,x(kk),y(ii),'ko','MarkerFaceColor','w','MarkerSize',5.7,'LineWidth',1.1);
    cb=colorbar(ax);cb.Position=[l+.333 b .012 .338];ax.Position=pos;
    labelAxes(ax,xl,yl,caps{j});
end
ax=axes('Parent',f,'Position',[.569 .103 .357 .338]);hold(ax,'on');
L1=drawLine(ax,x,A(ii,:),1,'A',true);L2=drawLine(ax,x,B(ii,:),2,'B',true);
xline(ax,x(kk),'k:','LineWidth',.96);xlim(ax,[x(1) x(end)]);ylim(ax,withPadding([A(ii,:) B(ii,:)],.10,.31));
legend(ax,[L1 L2],{'A','B'},'NumColumns',2,'Box','off','Location','northeast');
labelAxes(ax,xl,'Field (a.u.)',sprintf('d)  Section at y = %.2f mm',y(ii)));
@@ anomaly_band profile_events
t=D[:,0];z=np.array([float(k[1:]) for k in h[1:]]);Z=D[:,1:].T
if any(len(s)<2 or not np.isfinite(s).all() or np.any(np.diff(s)<=0) for s in [t,z]):raise ValueError('Increasing time and depth columns Z0, Z5, ... required')
events=KEY=='profile_events'
if events:
    a.set_position([.101,.108,.740,.475]);top=f.add_axes([.101,.700,.740,.215],sharex=a)
    v=Z[0];ref=.6
    edges=np.r_[t[0],(t[1:]+t[:-1])/2,t[-1]]
    for side,c in [(1,div(1.0)),(-1,div(0.0))]:
        mask=side*v>=ref
        starts=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])==1)
        ends=np.flatnonzero(np.diff(np.r_[0,mask.astype(int),0])==-1)
        for j,k in zip(starts,ends):
            top.axvspan(edges[j],edges[k],facecolor=c,alpha=.19,ec='none')
        top.axhline(side*ref,lw=1.0,ls='--',color=c)
    top.plot(t,v,c=ink,lw=1.24)
    top.set_ylim(*withPadding(np.r_[v,-ref,ref],.08,.10));top.tick_params(labelbottom=False)
    axes_label(top,None,'ΔT (°C)','a)  Surface anomaly   /   shading at ±0.6 °C')
else:a.set_position([.12,.155,.695,.73])
L=max(abs(Z).max(),1e-12);i,k=np.unravel_index(abs(Z).argmax(),Z.shape)
im=a.pcolormesh(t,z,Z,cmap=div,vmin=-L,vmax=L,shading='nearest',rasterized=True)
for val,ls in [(-1,'--'),(1,'-')]:
    if Z.min()<val<Z.max():
        a.contour(t,z,Z,levels=[val],colors=['black'],linestyles=[ls],linewidths=.94)
a.set(xlim=(t[0],t[-1]),ylim=(z[-1],z[0]))
a.plot(t[k],z[i],marker='o',ms=6,mfc='white',mec=ink,mew=1.33)
sign=1 if t[k]<(t[0]+t[-1])/2 else -1
a.annotate(f'{Z[i,k]:+.2f} °C',(t[k],z[i]),xytext=(sign*52,29 if i>len(z)//2 else -29),
           fontsize=10,weight='bold',ha='center',va='center',textcoords='offset points',
           bbox=dict(fc='white',ec='black',lw=.66,pad=3),arrowprops=dict(arrowstyle='-',lw=1.12,color='black'))
pos=a.get_position()
f.colorbar(im,cax=f.add_axes([pos.x1+.026,pos.y0,.018,pos.height]),label='Temperature anomaly (°C)')
axes_label(a,xl,yl,('b)  ' if events else '')+'Depth section   /   solid +1 °C, dashed −1 °C')
%%
t=D(:,1);z=str2double(erase(string(h(2:end)),'Z'));z=z(:);Z=D(:,2:end)';
assert(numel(t)>1 && numel(z)>1 && all(isfinite(z)) && all(diff(t)>0) && all(diff(z)>0),'Increasing time and depth columns Z0, Z5, ... required.');
events=strcmp(key,'profile_events');cap='Depth section   /   solid +1 °C, dashed −1 °C';
edges=[t(1);(t(1:end-1)+t(2:end))/2;t(end)];
if events
    pos=[.101 .108 .740 .475];top=axes('Parent',f,'Position',[.101 .700 .740 .215]);hold(top,'on');
    v=Z(1,:);ref=.6;yl0=withPadding([v -ref ref],.08,.1);
    for side=[1 -1]
        cc=div(1,:);if side==1,cc=div(end,:);end
        changes=diff([0 side*v>=ref 0]);starts=find(changes==1);ends=find(changes==-1);
        for j=1:numel(starts)
            xx=edges([starts(j) ends(j) ends(j) starts(j)]);
            patch(top,xx,yl0([1 1 2 2])',cc,'EdgeColor','none','FaceAlpha',.19);
        end
        yline(top,side*ref,'--','Color',cc,'LineWidth',1);
    end
    plot(top,t,v,'Color',ink,'LineWidth',1.24);ylim(top,yl0);xlim(top,[t(1) t(end)]);top.XTickLabel=[];
    labelAxes(top,'','ΔT (°C)','a)  Surface anomaly   /   shading at ±0.6 °C');cap=['b)  ' cap];
else
    pos=[.109 .148 .701 .744];
end
[L,loc]=max(abs(Z),[],'all');L=max(L,1e-12);[ii,kk]=ind2sub(size(Z),loc);
ze=[z(1);(z(1:end-1)+z(2:end))/2;z(end)];
pcolor(a,edges,ze,Z([1:end end],[1:end end]));shading(a,'flat');colormap(a,div);clim(a,[-L L]);
for val=[-1 1]
    ls='-';if val<0,ls='--';end
    if min(Z,[],'all')<val && val<max(Z,[],'all')
        contour(a,t,z,Z,[val val],'LineColor','k','LineStyle',ls,'LineWidth',.94);
    end
end
xlim(a,[t(1) t(end)]);ylim(a,[z(1) z(end)]);a.YDir='reverse';
dx=.16*(t(end)-t(1));if t(kk)>mean(t([1 end])),dx=-dx;end
dz=.17*(z(end)-z(1));if ii>numel(z)/2,dz=-dz;end
plot(a,[t(kk) t(kk)+dx],[z(ii) z(ii)+dz],'k-','LineWidth',1.12);
plot(a,t(kk),z(ii),'ko','MarkerSize',6,'MarkerFaceColor','w','LineWidth',1.33);
text(a,t(kk)+dx,z(ii)+dz,sprintf('%+.2f °C',Z(ii,kk)),'HorizontalAlignment','center','FontWeight','bold','FontSize',10.5,'BackgroundColor','w','EdgeColor','k','Margin',3);
cb=colorbar(a);cb.Position=[pos(1)+pos(3)+.026 pos(2) .018 pos(4)];cb.Label.String='Temperature anomaly (°C)';a.Position=pos;
labelAxes(a,xl,yl,cap);
if events,linkaxes([a top],'x');end
