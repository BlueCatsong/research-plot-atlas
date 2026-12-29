@@ scatter scatter_ellipse scatter_zoom
zoom=KEY=='scatter_zoom'
if zoom:
    a.set_position([.10,.15,.50,.70]);b=f.add_axes([.694,.30,.27,.418])
groupedCloud(a,D,P,o['markers'],KEY=='scatter_ellipse',22)
legend(a,3);axes_label(a,xl,yl)
if zoom:
    from matplotlib.patches import ConnectionPatch
    u,v=np.median(D[:,:2],axis=0)
    sx,sy=D[:,:2].std(0)*.44
    box=o['zoom'] if o['zoom'] is not None else [u-sx,u+sx,v-sy,v+sy]
    l,r0,lo,hi=box
    a.add_patch(Rectangle((l,lo),r0-l,hi-lo,ec=ink,fc='none',ls='--',lw=1.35))
    groupedCloud(b,D,P,o['markers'],False,45);b.set(xlim=(l,r0),ylim=(lo,hi))
    for p,z in enumerate([lo,hi]):
        f.add_artist(ConnectionPatch((r0,z),(0,p),'data','axes fraction',axesA=a,axesB=b,color=grey,lw=.97,ls='--'))
    for sp in b.spines.values():sp.set_visible(True)
    b.xaxis.set_major_locator(MaxNLocator(3));b.yaxis.tick_right();b.set_title('Detail')
%%
zoom0=strcmp(key,'scatter_zoom');
[L,names]=groupedCloud(a,D,P,o.markers,strcmp(key,'scatter_ellipse'),24);
topLegend(a,L,names,3);labelAxes(a,xl,yl);
if zoom0
    a.Position=[.10 .15 .50 .70];b=axes('Parent',f,'Position',[.69 .30 .26 .418]);hold(b,'on');
    u=median(D(:,1:2),1);w=std(D(:,1:2),1,1)*.44;
    reg=[u(1)-w(1) u(1)+w(1) u(2)-w(2) u(2)+w(2)];if ~isempty(o.zoom),reg=o.zoom;end
    rectangle(a,'Position',[reg(1) reg(3) diff(reg(1:2)) diff(reg(3:4))],'EdgeColor',ink,'LineStyle','--','LineWidth',1.35);
    groupedCloud(b,D,P,o.markers,false,45);
    xlim(b,reg(1:2));ylim(b,reg(3:4));b.YAxisLocation='right';box(b,'on');title(b,'Detail');
    drawnow;mp=a.Position;dp=b.Position;xr=xlim(a);yr=ylim(a);
    for side=0:1
        xy=[mp(1)+mp(3)*(reg(2)-xr(1))/diff(xr) dp(1)];
        yz=[mp(2)+mp(4)*(reg(3+side)-yr(1))/diff(yr) dp(2)+side*dp(4)];
        annotation(f,'line',xy,yz,'Color',grey,'LineWidth',.97,'LineStyle','--');
    end
end
@@ regression pi_ci parity residual_model residual_board qq_residual
x,y=D[:,:2].T
fit,e,lev,sd,q,mu,se=regressFit(x,y)
if KEY in ('regression','pi_ci'):
    t=tcrit(len(x)-1)
    a.scatter(x,y,c=[P[0]],alpha=.48,s=20,ec='white',lw=.3)
    if KEY=='pi_ci':
        delta=t*sd*np.sqrt(1+se**2)
        band(a,q,mu-delta,mu+delta,P[0],.115).set_label('95% prediction')
    delta=t*sd*se
    band(a,q,mu-delta,mu+delta,P[1],.30).set_label('95% mean CI')
    a.plot(q,mu,c=P[1],lw=2,label='OLS fit')
    legend(a,3);axes_label(a,xl,yl)
elif KEY=='parity':
    pred=y
    a.scatter(x,pred,c=[P[0]],alpha=.66,s=22,ec='white',lw=.3)
    limits=withPadding(np.r_[x,pred],.03,.03)
    a.plot(limits,limits,ls='--',color=P[1],lw=1.5)
    a.set(xlim=limits,ylim=limits,aspect='equal')
    axes_label(a,'Measured','Predicted')
elif KEY=='residual_model':
    a.scatter(fit,e,c=[P[0]],s=24,alpha=.73,ec='white',lw=.45)
    a.axhline(0,c=P[1],lw=1.2,ls='--')
    axes_label(a,'Fitted response','Observed - fitted')
else:
    a,b,c,d=panel(f,2,2)
    f.subplots_adjust(left=.107,right=.96,top=.924,bottom=.098,hspace=.70,wspace=.33)
    a.scatter(x,y,c=[P[0]],s=16,alpha=.65,ec='white',lw=.25);a.plot(q,mu,c=P[1],lw=1.65)
    axes_label(a,xl,yl,'a)  Linear fit')
    b.scatter(fit,e,c=[P[0]],s=16,alpha=.67,ec='white',lw=.25);b.axhline(0,c=P[1],lw=1)
    axes_label(b,'Fitted value','Residual','b)  Residuals')
    if KEY=='residual_board':
        rs=e/(sd*np.sqrt(1-lev))
        cook=rs**2*lev/(2*(1-lev));j=cook.argmax()
        c.scatter(lev,rs,c=[P[0]],s=17,alpha=.59);c.scatter(lev[j],rs[j],s=49,ec=P[1],fc='none',lw=1.45)
        c.axhline(0,c=grey,lw=.9);axes_label(c,'Leverage','Std. residual','c)  Influence')
        d.vlines(np.arange(1,len(e)+1),0,cook,color=P[0],lw=1.1);d.scatter(j+1,cook[j],c=[P[1]],s=31)
        d.axhline(4/len(e),ls='--',lw=1,c=P[1]);axes_label(d,'Observation','Cook distance',f'd)  Maximum at #{j+1}')
    else:
        v=np.sort(e);z=stats.norm.ppf((np.arange(len(e))+.5)/len(e));c.scatter(z,v,c=[P[0]],s=14)
        c.plot(z,np.polyval(np.polyfit(z,v,1),z),c=P[1],lw=1.25)
        axes_label(c,'Normal quantile','Residual','c)  Q-Q plot')
        histSeries(d,e,15,P[2]);axes_label(d,'Residual','Count','d)  Residual distribution')
%%
x=D(:,1);y=D(:,2);
[fit,e,lev,sd,q,mu,se]=regressFit(x,y);
if ismember(key,{'regression','pi_ci'})
    t=tcrit(numel(x)-1);
    scatter(a,x,y,22,P(1,:),'filled','MarkerFaceAlpha',.48,'MarkerEdgeColor','w');
    L=gobjects(1,0);labs={};
    if strcmp(key,'pi_ci')
        delta=t*sd*sqrt(1+se.^2);
        L(end+1)=band(a,q,mu-delta,mu+delta,P(1,:),.115);L(end).HandleVisibility='on';labs{end+1}='95% prediction';
    end
    delta=t*sd*se;
    L(end+1)=band(a,q,mu-delta,mu+delta,P(2,:),.30);L(end).HandleVisibility='on';labs{end+1}='95% mean CI';
    L(end+1)=plot(a,q,mu,'Color',P(2,:),'LineWidth',2);labs{end+1}='OLS fit';
    topLegend(a,L,labs,3);labelAxes(a,xl,yl);
elseif strcmp(key,'parity')
    pred=y;
    scatter(a,x,pred,24,P(1,:),'filled','MarkerFaceAlpha',.66,'MarkerEdgeColor','w');
    lim=withPadding([x;pred],.03,.03);plot(a,lim,lim,'--','Color',P(2,:),'LineWidth',1.5);
    axis(a,'square');xlim(a,lim);ylim(a,lim);labelAxes(a,'Measured','Predicted');
elseif strcmp(key,'residual_model')
    scatter(a,fit,e,26,P(1,:),'filled','MarkerFaceAlpha',.73,'MarkerEdgeColor','w');
    yline(a,0,'--','Color',P(2,:),'LineWidth',1.2);labelAxes(a,'Fitted response','Observed - fitted');
else
    aa=panels(f,2,2);a=aa(1);b=aa(2);c=aa(3);d=aa(4);
    scatter(a,x,y,18,P(1,:),'filled','MarkerFaceAlpha',.65);plot(a,q,mu,'Color',P(2,:),'LineWidth',1.65);
    labelAxes(a,xl,yl,'a)  Linear fit');
    scatter(b,fit,e,18,P(1,:),'filled','MarkerFaceAlpha',.67);yline(b,0,'Color',P(2,:),'LineWidth',1);
    labelAxes(b,'Fitted value','Residual','b)  Residuals');
    if strcmp(key,'residual_board')
        rs=e./(sd*sqrt(1-lev));cook=rs.^2.*lev./(2*(1-lev));[~,j]=max(cook);
        scatter(c,lev,rs,18,P(1,:),'filled','MarkerFaceAlpha',.59);
        scatter(c,lev(j),rs(j),54,'MarkerEdgeColor',P(2,:),'LineWidth',1.45);
        yline(c,0,'Color',grey);labelAxes(c,'Leverage','Std. residual','c)  Influence');
        stem(d,1:numel(e),cook,'Color',P(1,:),'Marker','none','LineWidth',1.05);scatter(d,j,cook(j),35,P(2,:),'filled');
        yline(d,4/numel(e),'--','Color',P(2,:));labelAxes(d,'Observation','Cook distance',sprintf('d)  Maximum at #%d',j));
    else
        v=sort(e);z=sqrt(2)*erfinv(2*((1:numel(e))'-.5)/numel(e)-1);
        scatter(c,z,v,15,P(1,:),'filled');plot(c,z,polyval(polyfit(z,v,1),z),'Color',P(2,:),'LineWidth',1.25);
        labelAxes(c,'Normal quantile','Residual','c)  Q-Q plot');histSeries(d,e,15,P(3,:));labelAxes(d,'Residual','Count','d)  Residual distribution');
    end
end
@@ bubble density_scatter hexbin hist2d density_contour binned_scatter
x,y=D[:,:2].T
if KEY=='bubble':
    im=a.scatter(x,y,s=D[:,3],c=D[:,2],cmap=cm,alpha=.82,ec=grey,lw=.37)
    f.colorbar(im,ax=a,label='Feature value')
elif KEY=='density_scatter':
    z=kde2d(x,y,x,y);order=np.argsort(z)
    im=a.scatter(x[order],y[order],c=z[order],s=26,cmap=cm,lw=.18,ec=grey)
    f.colorbar(im,ax=a,label='Density')
elif KEY=='hexbin':
    im=a.hexbin(x,y,gridsize=15,mincnt=1,cmap=cm,lw=.45,edgecolors=grey)
    f.colorbar(im,ax=a,label='Count')
elif KEY=='hist2d':
    im=a.hist2d(x,y,bins=20,cmin=1,cmap=cm)[-1]
    f.colorbar(im,ax=a,label='Count');a.grid(False)
elif KEY=='density_contour':
    X,Y=np.meshgrid(np.linspace(x.min(),x.max(),74),np.linspace(y.min(),y.max(),74))
    z=kde2d(x,y,X,Y);im=a.contourf(X,Y,z,levels=14,cmap=cm)
    a.contour(X,Y,z,levels=7,linewidths=.55,alpha=.72,colors='white')
    f.colorbar(im,ax=a,label='Density')
else:
    a.scatter(x,y,c=[tint(P[0],.55)],s=14,alpha=.64)
    groups=np.array_split(np.argsort(x),10)
    u=np.array([x[g].mean() for g in groups]);v=np.array([y[g].mean() for g in groups])
    e=np.array([stats.sem(y[g])*tcrit(len(g)) for g in groups])
    a.errorbar(u,v,yerr=e,fmt='o-',ms=5.5,capsize=4,c=P[1],lw=1.65,ecolor=P[1])
    yl='Binned mean and 95% t CI'
axes_label(a,xl,yl)
%%
x=D(:,1);y=D(:,2);
switch key
    case 'bubble'
        scatter(a,x,y,D(:,4),D(:,3),'filled','MarkerFaceAlpha',.82,'MarkerEdgeColor',grey,'LineWidth',.37);
        cb=colorbar(a);cb.Label.String='Feature value';
    case 'density_scatter'
        z=kde2d(x,y,x,y);[~,ix]=sort(z);
        scatter(a,x(ix),y(ix),26,z(ix),'filled','MarkerEdgeColor',grey,'LineWidth',.18);
        cb=colorbar(a);cb.Label.String='Density';
    case 'hexbin'
        % 归一化后映射到平顶六边形中心，按最近中心聚合计数。
        xmin=min(x);ymin=min(y);dx=(max(x)-xmin)/15;dy=(max(y)-ymin)/10;
        [u,v]=meshgrid(0:15,-1:10);cx=xmin+dx*u(:);cy=ymin+dy*(v(:)+.5*mod(u(:),2));
        distance=((x-cx')/dx).^2*.75+((y-cy')/dy).^2;
        [~,ix]=min(distance,[],2);count=accumarray(ix,1,[numel(cx) 1]);phi=(0:5)'*pi/3;
        for j=find(count(:)>0)'
            patch(a,cx(j)+dx*2/3*cos(phi),cy(j)+dy/sqrt(3)*sin(phi),count(j),'EdgeColor',grey,'LineWidth',.45);
        end
        clim(a,[0 max(count)]);cb=colorbar(a);cb.Label.String='Count';
    case 'hist2d'
        [M,ex,ey]=histcounts2(x,y,linspace(min(x),max(x),21),linspace(min(y),max(y),21));
        im=imagesc(a,(ex(1:end-1)+ex(2:end))/2,(ey(1:end-1)+ey(2:end))/2,M');
        im.AlphaData=M'>0;a.YDir='normal';axis(a,'tight');clim(a,[0 max(M,[],'all')]);grid(a,'off');
        cb=colorbar(a);cb.Label.String='Count';
    case 'density_contour'
        [X,Y]=meshgrid(linspace(min(x),max(x),74),linspace(min(y),max(y),74));
        z=kde2d(x,y,X,Y);contourf(a,X,Y,z,14,'LineStyle','none');contour(a,X,Y,z,7,'LineColor','w','LineWidth',.55);
        cb=colorbar(a);cb.Label.String='Density';
    otherwise
        scatter(a,x,y,15,tint(P(1,:),.55),'filled','MarkerFaceAlpha',.64);
        [~,ix]=sort(x);bounds=round(linspace(0,numel(x),11));
        u=zeros(1,10);v=u;e=u;
        for i=1:10
            g=ix(bounds(i)+1:bounds(i+1));
            u(i)=mean(x(g));v(i)=mean(y(g));e(i)=std(y(g))*tcrit(numel(g))/sqrt(numel(g));
        end
        errorbar(a,u,v,e,'o-','MarkerFaceColor',P(2,:),'Color',P(2,:),'LineWidth',1.65,'CapSize',8);
        yl='Binned mean and 95% t CI';
end
labelAxes(a,xl,yl);
@@ joint marginal_box joint_cloud
x,y=D[:,:2].T
a.set_position([.12,.14,.61,.592]);b=f.add_axes([.12,.747,.61,.173],sharex=a);c=f.add_axes([.744,.14,.181,.592],sharey=a)
if KEY=='joint_cloud':
    groupedCloud(a,D,P,o['markers'],True,17)
    cx=np.linspace(*withPadding(x),18);cy=np.linspace(*withPadding(y),18)
    for i,g in enumerate(np.unique(D[:,2])):
        z=D[D[:,2]==g];histSeries(b,z[:,0],cx,P[i],False,.53);histSeries(c,z[:,1],cy,P[i],False,.53,True)
    f.legend(*a.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.980,.914),fontsize=9,handletextpad=.23)
else:
    a.scatter(x,y,s=19,alpha=.59,c=[P[0]],ec='white',lw=.4)
    if KEY=='joint':
        histSeries(b,x,19,P[0]);histSeries(c,y,19,P[0],False,.78,True)
    else:
        boxGlyph(b,1,x,P[0],.54,True);boxGlyph(c,1,y,P[0],.54)
        b.set_ylim(.5,1.5);c.set_xlim(.5,1.5)
b.set_axis_off();c.set_axis_off();axes_label(a,xl,yl)
%%
x=D(:,1);y=D(:,2);
a.Position=[.115 .139 .60 .595];
b=axes('Parent',f,'Position',[.115 .749 .60 .178]);hold(b,'on');
c=axes('Parent',f,'Position',[.73 .139 .18 .595]);hold(c,'on');
if strcmp(key,'joint_cloud')
    [L,names]=groupedCloud(a,D,P,o.markers,true,19);
    groups=unique(D(:,3));cx=linspace(min(x),max(x),18);cy=linspace(min(y),max(y),18);
    for i=1:numel(groups)
        z=D(D(:,3)==groups(i),:);histSeries(b,z(:,1),cx,P(i,:),false,.53);
        histSeries(c,z(:,2),cy,P(i,:),false,.53,true);
    end
    lg=legend(a,L,names,'Box','off','FontSize',9);lg.Position=[.75 .775 .17 .142];
else
    scatter(a,x,y,21,P(1,:),'filled','MarkerFaceAlpha',.59,'MarkerEdgeColor','w','LineWidth',.4);
    if strcmp(key,'joint')
        histSeries(b,x,19,P(1,:));histSeries(c,y,19,P(1,:),false,.78,true);
    else
        boxGlyph(b,1,x,P(1,:),.54,true);boxGlyph(c,1,y,P(1,:),.54);
        ylim(b,[.5 1.5]);xlim(c,[.5 1.5]);
    end
end
xlim(b,xlim(a));ylim(c,ylim(a));axis(b,'off');axis(c,'off');labelAxes(a,xl,yl);
