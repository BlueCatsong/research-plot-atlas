@@ calibration_grid density_fit
grid4=KEY=='calibration_grid';m=4 if grid4 else 1
if D.shape[1]!=1+m:raise ValueError('Supply a reference and one column per method')
x=D[:,0];rng=withPadding(D,.06,.1);bins=np.linspace(*rng,37)
series=[];peak=1
for y in D[:,1:].T:
    g=np.histogram2d(x,y,bins=(bins,bins))[0]
    count=g[np.searchsorted(bins,x,side='right')-1,np.searchsorted(bins,y,side='right')-1]
    peak=max(peak,count.max());series.append(count)
if grid4:
    aa=panel(f,2,2,sharex=True,sharey=True)
    f.subplots_adjust(left=.092,right=.862,bottom=.105,top=.907,wspace=.085,hspace=.27)
    cax=f.add_axes([.887,.2,.016,.59])
else:
    aa=[a];a.set_position([.116,.14,.70,.758]);cax=f.add_axes([.848,.22,.019,.604])
for j,b in enumerate(aa):
    y=D[:,j+1];count=series[j];order=np.argsort(count,kind='stable')
    model=stats.linregress(x,y)
    slope=model.slope;offset=model.intercept;bias=np.mean(y-x);rmse=np.sqrt(np.mean((y-x)**2))
    b.set_xlim(*rng);b.set_ylim(*rng)
    im=b.scatter(x[order],y[order],s=8.1 if grid4 else 12,c=count[order],cmap=div,vmin=1,vmax=max(peak,2),lw=0)
    b.plot(rng,rng,'k--',lw=1.03,label='1:1')
    b.plot(rng,np.polyval([slope,offset],rng),c=P[1],lw=1.45,label='OLS')
    text=f'Fit  {slope:.2f}x {offset:+.2f}\nR² = {model.rvalue**2:.3f}\nBias = {bias:+.2f}\nRMSE = {rmse:.2f}\nn = {len(y):,}'
    b.text(.036,.943,text,fontsize=8.65 if grid4 else 11,transform=b.transAxes,va='top',linespacing=1.21,
           bbox=dict(fc='white',ec='none',alpha=.88,pad=1.6))
    b.legend(loc='lower right',ncol=1,fontsize=8.3 if grid4 else 10,handlelength=2.1,labelspacing=.28)
    axes_label(b,xl if j>=m-2 else None,yl if j%2==0 else None,f'{"abcd"[j]})  '+h[j+1] if grid4 else 'Agreement and ordinary least squares')
bar=f.colorbar(im,cax=cax,label='Samples per bin');bar.locator=MaxNLocator(integer=True,nbins=6);bar.update_ticks()
%%
grid4=strcmp(key,'calibration_grid');m=1;if grid4,m=4;end
assert(size(D,2)==1+m,'Supply a reference and one column per method.');
x=D(:,1);bounds=withPadding(D,.06,.1);edges=linspace(bounds(1),bounds(2),37);
freq=zeros(numel(x),m);
for j=1:m
    y=D(:,j+1);[H,~,~,ix,iy]=histcounts2(x,y,edges,edges);
    freq(:,j)=H(sub2ind(size(H),ix,iy));
end
mtop=max(2,max(freq,[],'all'));
if grid4
    delete(a);aa=gobjects(1,4);
    for j=1:4
        row=floor((j-1)/2);col=mod(j-1,2);
        aa(j)=axes('Parent',f,'Position',[.085+.403*col .56-.45*row .368 .335]);hold(aa(j),'on');
    end
else
    aa=a;a.Position=[.113 .145 .70 .756];
end
for j=1:m
    ax=aa(j);y=D(:,1+j);z=freq(:,j);[~,ix]=sort(z);cf=polyfit(x,y,1);fit=polyval(cf,x);
    R2=1-sum((y-fit).^2)/sum((y-mean(y)).^2);bias=mean(y-x);rmse=sqrt(mean((y-x).^2));
    sz=12;fs=11;if grid4,sz=9;fs=9;end
    scatter(ax,x(ix),y(ix),sz,z(ix),'filled');colormap(ax,div);clim(ax,[1 mtop]);xlim(ax,bounds);ylim(ax,bounds);
    a1=plot(ax,bounds,bounds,'k--','LineWidth',1.03);a2=plot(ax,bounds,polyval(cf,bounds),'Color',P(2,:),'LineWidth',1.45);
    note=sprintf('Fit  %.2fx %+.2f\nR² = %.3f\nBias = %+.2f\nRMSE = %.2f\nn = %d',cf(1),cf(2),R2,bias,rmse,numel(x));
    text(ax,.038,.95,note,'Units','normalized','FontSize',fs,'VerticalAlignment','top','BackgroundColor','w','Margin',1.7);
    lg=legend(ax,[a1 a2],{'1:1','OLS'},'Location','southeast','FontSize',fs-.45,'Box','off');lg.ItemTokenSize=[20 12];
    if grid4
        title(ax,sprintf('%c)  %s',96+j,h{j+1}));
        if j<=2,ax.XTickLabel=[];else,xlabel(ax,xl);end
        if mod(j,2)==0,ax.YTickLabel=[];else,ylabel(ax,yl);end
    else
        labelAxes(ax,xl,yl,'Agreement and ordinary least squares');
    end
end
ax=aa(end);p0=ax.Position;cb=colorbar(ax);cb.Position=[.882 .205 .017 .59];ax.Position=p0;
cb.Label.String='Samples per bin';
@@ class_bubble bubble_pairs
pair=KEY=='bubble_pairs';x=D[:,0];group=D[:,2].astype(int);count=D[:,3]
if not np.array_equal(group,D[:,2]):raise ValueError('Group labels must be integers')
if (count<=0).any() or (group<1).any() or (group>8).any():raise ValueError('Use groups 1 to 8 and positive counts')
ys=[D[:,1],D[:,4]] if pair else [D[:,1]]
if pair:
    f.clear();aa=[f.add_axes([.088+i*.466,.26,.395,.595]) for i in range(2)]
else:
    aa=[a];a.set_position([.119,.212,.822,.648])
rng=withPadding(np.column_stack([x,*ys]),.06,.07)
groups=np.unique(group);keys=sorted(set([count.min(),np.median(count),count.max()]))
scale=(134 if pair else 196)/count.max()
for j,(b,y) in enumerate(zip(aa,ys)):
    for g in groups:
        mask=group==g
        b.scatter(x[mask],y[mask],s=scale*count[mask],c=[P[g-1]],ec='#535353',lw=.36,alpha=.85,label=f'G{g}')
    b.plot(rng,rng,'k--',lw=1.16)
    b.set(xlim=rng,ylim=rng)
    if pair:
        fit,e,lev,sd,q,mu,se=regressFit(x,y);half=tcrit(len(x)-1)*sd*se
        band(b,q,mu-half,mu+half,ink,.17)
        b.plot(q,mu,c=ink,lw=1.55)
        slope,intercept=np.polyfit(x,y,1)
        b.text(.045,.936,f'OLS  {slope:.2f}x {intercept:+.2f}',va='top',transform=b.transAxes,weight='bold',fontsize=9.5)
    axes_label(b,xl,yl if j==0 else None,(['a)  Condition A','b)  Condition B'][j] if pair else None))
handles=[mpl.lines.Line2D([],[],ls='none',marker='o',ms=7.3,mfc=P[g-1],mec=ink,mew=.5,label=f'G{g}') for g in groups]
f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.99),ncol=min(8,len(groups)),fontsize=9.5,handletextpad=.25,columnspacing=1.35)
sizes=[mpl.lines.Line2D([],[],ls='none',marker='o',mfc='white',mec=ink,ms=np.sqrt(t*scale),label=f'{t:g}') for t in keys]
f.legend(handles=sizes,title='Sample count',loc='lower center',bbox_to_anchor=(.50,.015),ncol=len(keys),fontsize=9,handletextpad=.25,title_fontsize=9.3)
%%
pair=strcmp(key,'bubble_pairs');x=D(:,1);groups=unique(D(:,3));count=D(:,4);
assert(all(count>0) && min(groups)>=1 && max(groups)<=8 && all(groups==round(groups)),'Use groups 1 to 8 and positive counts.');
if pair
    y0=D(:,[2 5]);a.Position=[.09 .268 .387 .57];aa=[a axes('Parent',f,'Position',[.57 .268 .387 .57])];hold(aa(2),'on');scale=135/max(count);
else
    y0=D(:,2);aa=a;a.Position=[.123 .267 .812 .591];scale=193/max(count);
end
lim=withPadding([x y0],.065,.075);L=gobjects(1,numel(groups));labs=cell(1,numel(groups));sizes=unique([min(count) median(count) max(count)]);
for j=1:numel(aa)
    ax=aa(j);y=y0(:,j);p0=ax.Position;
    for k=1:numel(groups)
        g=groups(k);sel=D(:,3)==g;
        scatter(ax,x(sel),y(sel),scale*count(sel),P(g,:),'filled','MarkerEdgeColor',[.32 .32 .32],'MarkerFaceAlpha',.86,'LineWidth',.35);
        if j==1
            L(k)=plot(ax,NaN,NaN,'ko','MarkerFaceColor',P(g,:),'MarkerSize',7.4,'LineWidth',.55);
            labs{k}=sprintf('G%d',g);
        end
    end
    plot(ax,lim,lim,'k--','LineWidth',1.16);xlim(ax,lim);ylim(ax,lim);xlabel(ax,xl);
    if j==1,ylabel(ax,yl);end
    if pair
        [~,~,~,sd,q,mu,se]=regressFit(x,y);half=tcrit(numel(x)-1)*sd*se;
        band(ax,q,mu-half,mu+half,ink,.17);plot(ax,q,mu,'k-','LineWidth',1.55);cf=polyfit(x,y,1);
        text(ax,.046,.932,sprintf('OLS  %.2fx %+.2f',cf(1),cf(2)),'Units','normalized','FontSize',10,'VerticalAlignment','top','FontWeight','bold');
        title(ax,sprintf('%c)  Condition %c',96+j,64+j));
    end
    ax.Position=p0;
end
pos=a.Position;lg=topLegend(a,L,labs,8);lg.ItemTokenSize=[18 15];lg.Position=[.12 .924 .76 .061];a.Position=pos;
keyAx=axes('Parent',f,'Position',[.276 .02 .448 .102],'XLim',[0 1],'YLim',[0 1]);hold(keyAx,'on');
set(keyAx,'XTick',[],'YTick',[]);grid(keyAx,'off');
text(keyAx,.036,.5,'Sample count','VerticalAlignment','middle','FontSize',10);
for j=1:numel(sizes)
    u=.405+.194*(j-1);
    scatter(keyAx,u,.5,scale*sizes(j),'w','filled','MarkerEdgeColor','k');
    text(keyAx,u+.05,.5,num2str(sizes(j)),'VerticalAlignment','middle','FontSize',9.7);
end
