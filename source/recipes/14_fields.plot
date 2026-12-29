@@ surface surface_mesh contour_surface scatter3d trajectory3d waterfall_spectrum
f.clear();a=f.add_subplot(projection='3d');f.subplots_adjust(top=.98,bottom=.14,left=.06,right=.9)
if KEY in ('surface','surface_mesh','contour_surface'):
    X,Y,Z=rectGrid(D)
    if KEY=='surface_mesh':
        a.plot_wireframe(X,Y,Z,rstride=2,cstride=2,lw=.76,color=P[0])
    else:
        im=a.plot_surface(X,Y,Z,cmap=cm,edgecolor='none',antialiased=True,rcount=90,ccount=90)
        if KEY=='contour_surface':
            base=Z.min()-.45*np.ptp(Z)
            a.contourf(X,Y,Z,zdir='z',offset=base,levels=16,cmap=cm)
            a.set_zlim(base,Z.max())
        f.colorbar(im,ax=a,shrink=.59,pad=.17)
    a.set_zlabel('Response',labelpad=6)
elif KEY=='scatter3d':
    a.scatter(*D.T,s=20,c=D[:,2],cmap=cm,edgecolor=grey,lw=.35,depthshade=True);a.set_zlabel('Z (m)')
elif KEY=='trajectory3d':
    a.plot(*D[:,1:4].T,c=P[0],lw=1.75,label='Reference')
    a.plot(*D[:,4:7].T,c=P[1],lw=1.75,ls='--',label='Measured')
    a.set_zlabel('Z (m)');a.legend(loc='upper center',bbox_to_anchor=(.5,1.09),ncol=2)
else:
    for i,z in enumerate(D.T[1:]):
        a.plot(D[:,0],np.full(len(z),i+1),z,c=P[i],lw=1.6)
    a.set_zlabel('Amplitude');a.set_yticks(np.arange(1,len(h)))
axes_label(a,xl,yl);a.view_init(27,-128)
a.set_box_aspect([1.15,1,.82]);a.tick_params(labelsize=8,pad=1)
for axis in [a.xaxis,a.yaxis,a.zaxis]:
    axis.pane.fill=False;axis.pane.set_edgecolor(grid);axis._axinfo['grid'].update(color=grid,linewidth=.6)
%%
if ismember(key,{'surface','surface_mesh','contour_surface'})
    [X,Y,Z]=rectGrid(D);
    if strcmp(key,'surface_mesh')
        mesh(a,X(1:2:end,1:2:end),Y(1:2:end,1:2:end),Z(1:2:end,1:2:end),'FaceColor','none','EdgeColor',P(1,:),'LineWidth',.7);
    else
        surf(a,X,Y,Z,'EdgeColor','none','FaceColor','interp');colorbar(a);
        if strcmp(key,'contour_surface')
            base=min(Z,[],'all')-.45*(max(Z,[],'all')-min(Z,[],'all'));
            surface(a,X,Y,ones(size(Z))*base,Z,'EdgeColor','none','FaceColor','flat');
            [~,C]=contour3(a,X,Y,Z,12,'LineColor','w','LineWidth',.5);
            C.ContourZLevel=base;
            zlim(a,[base max(Z,[],'all')]);
        end
    end
    zlabel(a,'Response');
elseif strcmp(key,'scatter3d')
    scatter3(a,D(:,1),D(:,2),D(:,3),22,D(:,3),'filled','MarkerEdgeColor',grey,'LineWidth',.35);zlabel(a,'Z (m)');
elseif strcmp(key,'trajectory3d')
    L(1)=plot3(a,D(:,2),D(:,3),D(:,4),'Color',P(1,:),'LineWidth',1.75);
    L(2)=plot3(a,D(:,5),D(:,6),D(:,7),'--','Color',P(2,:),'LineWidth',1.75);
    zlabel(a,'Z (m)');topLegend(a,L,{'Reference','Measured'},2);
else
    for i=1:size(D,2)-1
        plot3(a,D(:,1),i*ones(size(D,1),1),D(:,i+1),'Color',P(i,:),'LineWidth',1.6);
    end
    zlabel(a,'Amplitude');yticks(a,1:size(D,2)-1);
end
labelAxes(a,xl,yl);view(a,[-38 27]);pbaspect(a,[1.15 1 .82]);grid(a,'on');a.FontSize=10;
@@ phase quiver streamline vect_stream
X,Y,U,V=rectGrid(D)
speed=np.hypot(U,V);sl=(slice(1,None,3),slice(1,None,3))
if KEY=='quiver':
    obj=a.quiver(X[sl],Y[sl],U[sl],V[sl],speed[sl],cmap=cm,pivot='mid',width=.0043,scale=48,clim=(-.25,speed.max()))
    f.colorbar(obj,ax=a,label='Magnitude')
elif KEY=='vect_stream':
    obj=a.contourf(X,Y,speed,levels=18,cmap=cm)
    a.quiver(X[sl],Y[sl],U[sl],V[sl],color=ink,scale=48,pivot='mid',width=.004,edgecolors='white',lw=.22)
    f.colorbar(obj,ax=a,label='Speed')
else:
    obj=a.streamplot(X,Y,U,V,density=1.01,color=speed,cmap=cm,linewidth=1.3,arrowsize=1.1,norm=Normalize(-.45,speed.max()))
    if KEY=='phase':
        for idx in (5,-6):
            a.streamplot(X,Y,U,V,start_points=np.array([[X[0,idx],Y[-4,0]]]),color=tuple(P[1]),linewidth=1.65,integration_direction='forward',maxlength=6.5,density=1.5,broken_streamlines=False)
    f.colorbar(obj.lines,ax=a,label='Speed')
a.set(xlim=(X.min(),X.max()),ylim=(Y.min(),Y.max()),aspect='equal');a.grid(False);axes_label(a,xl,yl)
%%
[X,Y,U,V]=rectGrid(D);speed=hypot(U,V);
ii=2:3:size(X,1);jj=2:3:size(X,2);
if strcmp(key,'quiver')
    clim(a,[0 max(speed,[],'all')]);Cmap=cm(50:end,:);colormap(a,Cmap);
    for i=ii
        for j=jj
            idx=max(1,round((size(Cmap,1)-1)*speed(i,j)/max(speed,[],'all'))+1);
            quiver(a,X(i,j),Y(i,j),.087*U(i,j),.087*V(i,j),0,'Color',Cmap(idx,:),'MaxHeadSize',1.15,'LineWidth',1.35);
        end
    end
    cb=colorbar(a);cb.Label.String='Magnitude';
elseif strcmp(key,'vect_stream')
    contourf(a,X,Y,speed,18,'LineStyle','none');
    quiver(a,X(ii,jj),Y(ii,jj),U(ii,jj),V(ii,jj),.80,'Color',ink,'LineWidth',1.13);
    cb=colorbar(a);cb.Label.String='Speed';
else
    contourf(a,X,Y,speed,16,'LineStyle','none');colormap(a,tint(cm,.68));cb=colorbar(a);cb.Label.String='Speed';
    if strcmp(key,'phase')
        p=streamslice(a,X,Y,U,V,1.25);set(p,'Color',P(1,:),'LineWidth',.9);
        curves=stream2(X,Y,U,V,[X(1,6) X(1,end-5)],[Y(end-3,1) Y(end-3,1)]);
        for i=1:numel(curves),path=curves{i};plot(a,path(:,1),path(:,2),'Color',P(2,:),'LineWidth',1.55);end
    else
        p=streamslice(a,X,Y,U,V,1.08);set(p,'Color',P(1,:),'LineWidth',1.05);
    end
end
axis(a,'equal');xlim(a,[min(X,[],'all') max(X,[],'all')]);ylim(a,[min(Y,[],'all') max(Y,[],'all')]);grid(a,'off');labelAxes(a,xl,yl);
@@ contour error_field map_slices profile_band
X,Y,Z=rectGrid(D)
if KEY=='profile_band':
    k=Z.shape[1]//2;v=Z[:,k];y=Y[:,0];w=.065+.034*np.cos(y)
    a.fill_betweenx(y,v-w,v+w,color=P[0],alpha=.2,label='Given band')
    trace(a,v,y,0,'Center profile',False)
    a.scatter(v[::4],y[::4],s=35,fc='white',ec=P[1],lw=1.2,label='Sampled points',zorder=4)
    axes_label(a,'Profile (a.u.)',yl);legend(a,3)
else:
    if KEY=='map_slices':
        a.set_position([.12,.246,.396,.57])
        b=f.add_axes([.657,.611,.305,.25]);c=f.add_axes([.657,.158,.305,.25])
    err=KEY=='error_field';lim=np.max(abs(Z))
    obj=a.contourf(X,Y,Z,levels=np.linspace(-lim,lim,19) if err else 18,cmap=div if err else cm)
    a.contour(X,Y,Z,levels=8,colors='white',linewidths=.52,alpha=.65)
    a.grid(False);axes_label(a,xl,yl);a.set_aspect('equal')
    if KEY=='map_slices':
        i,j=np.unravel_index(Z.argmax(),Z.shape)
        a.axvline(X[i,j],c=ink,ls='--',lw=1.2);a.axhline(Y[i,j],c=ink,ls='--',lw=1.2)
        a.scatter(X[i,j],Y[i,j],s=52,ec=ink,fc='white',zorder=4)
        a.set_title('a)  Field at peak',loc='left')
        trace(b,X[i],Z[i],1,None,False,ls='-');trace(c,Y[:,j],Z[:,j],2,None,False,ls='-')
        b.axvline(X[i,j],ls=':',lw=1.1,c=grey);c.axvline(Y[i,j],ls=':',lw=1.1,c=grey)
        axes_label(b,xl,'Value',f'b)  Y = {Y[i,j]:.2f} mm');axes_label(c,yl,'Value',f'c)  X = {X[i,j]:.2f} mm')
        f.colorbar(obj,cax=f.add_axes([.14,.137,.36,.019]),orientation='horizontal')
    else:f.colorbar(obj,ax=a,label='Signed error' if err else 'Response')
%%
[X,Y,Z]=rectGrid(D);
if strcmp(key,'profile_band')
    k=ceil(size(Z,2)/2);v=Z(:,k);y=Y(:,1);w=.065+.034*cos(y);
    L=gobjects(1,3);L(1)=patch(a,[v-w;flipud(v+w)],[y;flipud(y)],P(1,:),'FaceAlpha',.20,'EdgeColor','none');
    L(2)=drawLine(a,v,y,1,'',false);
    L(3)=scatter(a,v(1:4:end),y(1:4:end),36,'w','filled','MarkerEdgeColor',P(2,:),'LineWidth',1.2);
    labelAxes(a,'Profile (a.u.)',yl);topLegend(a,L,{'Given band','Center profile','Sampled points'},3);
else
    if strcmp(key,'map_slices')
        a.Position=[.113 .246 .398 .57];
        b=axes('Parent',f,'Position',[.657 .611 .305 .25]);hold(b,'on');
        c=axes('Parent',f,'Position',[.657 .158 .305 .25]);hold(c,'on');
    end
    lim=max(abs(Z),[],'all');lab='Response';
    if strcmp(key,'error_field')
        contourf(a,X,Y,Z,linspace(-lim,lim,19),'LineStyle','none');colormap(a,div);clim(a,[-lim lim]);lab='Signed error';
    else
        contourf(a,X,Y,Z,18,'LineStyle','none');
    end
    contour(a,X,Y,Z,8,'LineColor','w','LineWidth',.52);
    grid(a,'off');axis(a,'equal');axis(a,'tight');labelAxes(a,xl,yl);
    if strcmp(key,'map_slices')
        [~,idx]=max(Z,[],'all');[i,j]=ind2sub(size(Z),idx);
        xline(a,X(i,j),'--','Color',ink,'LineWidth',1.2);yline(a,Y(i,j),'--','Color',ink,'LineWidth',1.2);
        scatter(a,X(i,j),Y(i,j),53,'w','filled','MarkerEdgeColor',ink);title(a,'a)  Field at peak');
        drawLine(b,X(i,:),Z(i,:),2,'',false,'LineStyle','-');drawLine(c,Y(:,j),Z(:,j),3,'',false,'LineStyle','-');
        xline(b,X(i,j),':','Color',grey);xline(c,Y(i,j),':','Color',grey);
        labelAxes(b,xl,'Value',sprintf('b)  Y = %.2f mm',Y(i,j)));labelAxes(c,yl,'Value',sprintf('c)  X = %.2f mm',X(i,j)));
        cb=colorbar(a,'southoutside');a.Position=[.113 .246 .398 .57];cb.Position=[.135 .124 .36 .019];
    else,cb=colorbar(a);cb.Label.String=lab;end
end
@@ contour_paths
a,b=panel(f,1,2);f.subplots_adjust(top=.813,left=.098,right=.954,bottom=.18,wspace=.35)
X,Y=np.meshgrid(np.linspace(-2.6,2.6,92),np.linspace(-2.25,2.25,85))
obj=a.contour(X,Y,X**2+1.7*Y**2,levels=12,colors=[tint(grey,.53)],linewidths=.89)
for i in range(D.shape[1]//2):
    u,v=D[:,i*2:i*2+2].T
    trace(a,u,v,i,'Path '+str(i+1),True,ms=3.5);trace(b,np.arange(len(u)),u*u+1.7*v*v,i,None,True,ms=4)
a.scatter(0,0,s=80,c=ink,marker='*',zorder=7)
axes_label(a,xl,yl,'a)  Cost contours');axes_label(b,'Iteration','Cost','b)  Objective value')
f.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3)
%%
aa=panels(f,1,2);a=aa(1);b=aa(2);
[X,Y]=meshgrid(linspace(-2.6,2.6,92),linspace(-2.25,2.25,85));
contour(a,X,Y,X.^2+1.7*Y.^2,12,'LineColor',tint(grey,.53),'LineWidth',.89);
L=gobjects(1,size(D,2)/2);
for i=1:numel(L)
    u=D(:,i*2-1);v=D(:,i*2);
    L(i)=drawLine(a,u,v,i,'',true,'MarkerSize',3.8);drawLine(b,0:numel(u)-1,u.^2+1.7*v.^2,i,'',true,'MarkerSize',4);
end
scatter(a,0,0,81,ink,'p','filled');labelAxes(a,xl,yl,'a)  Cost contours');labelAxes(b,'Iteration','Cost','b)  Objective value');
lg=topLegend(a,L,compose('Path %d',1:numel(L)));lg.Layout.Tile='north';
