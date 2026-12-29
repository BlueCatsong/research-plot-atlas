@@ tsne umap pca pca_biplot shap feature_importance silhouette
g=D[:,0].astype(int);F=D[:,1:7];labs=h[1:7]
if KEY in ('tsne','umap','pca','pca_biplot'):
    if KEY in ('pca','pca_biplot'):
        Z,U,frac=pcaCalc(F)
        xl=f'PC 1   ({frac[0]*100:.1f}%)';yl=f'PC 2   ({frac[1]*100:.1f}%)'
    else:
        Z=D[:,-2:]
        pref='UMAP' if KEY=='umap' else 't-SNE';xl=pref+' 1';yl=pref+' 2'
    for i,grp in enumerate(np.unique(g)):
        a.scatter(*Z[g==grp].T,marker=o['markers'][i],s=26,c=[P[i]],ec='white',lw=.4,alpha=.67,label='Class '+str(grp))
    if KEY=='pca_biplot':
        arrows=U*3.1
        sides=np.where(arrows[:,0]<0,-1,1)
        ly=arrows[:,1]*1.08
        for side in np.unique(sides):
            pick=sides==side
            ly[pick]=avoidOverlap(ly[pick],.5)
        for i,(u,v) in enumerate(arrows):
            a.annotate('',xy=(u,v),xytext=(0,0),arrowprops=dict(arrowstyle='->',color=ink,lw=1.3,shrinkB=0))
            tx=u+sides[i]*.32
            a.plot([u,tx],[v,ly[i]],lw=.65,c='black',ls=':',zorder=3)
            a.text(tx,ly[i],labs[i],ha='left' if sides[i]>0 else 'right',va='center',fontsize=8.4,weight='bold',bbox=dict(fc='white',alpha=.88,pad=1.2,ec='none'),zorder=5)
        a.set_aspect('equal',adjustable='datalim');a.margins(.16,.14)
    legend(a);axes_label(a,xl,yl)
elif KEY=='silhouette':
    sv=clusterSilhouette(F,g);offset=0;yt=[]
    for i,grp in enumerate(np.unique(g)):
        z=np.sort(sv[g==grp]);rows=np.arange(len(z))+offset
        a.fill_betweenx(rows,0,z,color=P[i],alpha=.77);yt.append(rows.mean());offset+=len(z)+9
    a.axvline(sv.mean(),c=ink,lw=1.4,ls='--',label=f'Mean = {sv.mean():.2f}')
    a.set_yticks(yt,['Class '+str(v) for v in np.unique(g)]);axes_label(a,'Silhouette coefficient');legend(a)
else:
    coeff=np.array([.65,-.40,.32,.22,-.12,.08])
    phi=(F-F.mean(0))*coeff
    imp=np.mean(abs(phi),axis=0);rank=np.argsort(-imp)
    for i,j in enumerate(rank):
        if KEY=='shap':
            c=(F[:,j]-F[:,j].min())/max(np.ptp(F[:,j]),1e-12)
            z=phi[:,j];edges=np.linspace(z.min(),z.max(),24)
            bins=np.digitize(z,edges);u=np.zeros(len(z))
            for v in np.unique(bins):
                pick=np.flatnonzero(bins==v);u[pick]=(r.permutation(len(pick))-(len(pick)-1)/2)*.026
            im=a.scatter(z,i+1+u,c=c,s=13,cmap=div,vmin=0,vmax=1,ec='none',alpha=.82)
        else:
            a.barh(i+1,imp[j],height=.59,color=P[i]);a.text(imp[j]+.013*imp.max(),i+1,f'{imp[j]:.3f}',va='center',fontsize=9)
    if KEY=='shap':
        f.colorbar(im,ax=a,label='Feature value (scaled)');a.axvline(0,color=grey,lw=.85);xl='Linear SHAP value'
    else:
        a.set_xlim(0,1.17*imp.max());xl='Mean absolute linear contribution'
    tickText(a,[labs[i] for i in rank],True);a.set_ylim(len(rank)+.63,.37);a.grid(False,axis='y');axes_label(a,xl)
%%
g=D(:,1);F=D(:,2:7);labs=h(2:7);groups=unique(g);
if ismember(key,{'tsne','umap','pca','pca_biplot'})
    if ismember(key,{'pca','pca_biplot'})
        [Z,U,frac]=pcaCalc(F);xl=sprintf('PC 1   (%.1f%%)',frac(1)*100);yl=sprintf('PC 2   (%.1f%%)',frac(2)*100);
    else
        Z=D(:,end-1:end);pref='UMAP';if strcmp(key,'tsne'),pref='t-SNE';end
        xl=[pref ' 1'];yl=[pref ' 2'];
    end
    L=gobjects(1,numel(groups));
    for i=1:numel(groups)
        z=Z(g==groups(i),:);
        L(i)=scatter(a,z(:,1),z(:,2),29,P(i,:),o.markers{i},'filled','MarkerFaceAlpha',.69,'MarkerEdgeColor','w','LineWidth',.4);
    end
    if strcmp(key,'pca_biplot')
        U=U*3.1;sides=2*(U(:,1)>=0)-1;ly=1.08*U(:,2);
        for side=unique(sides)'
            pick=sides==side;ly(pick)=avoidOverlap(ly(pick),.5);
        end
        for i=1:size(U,1)
            quiver(a,0,0,U(i,1),U(i,2),0,'Color',ink,'LineWidth',1.25,'MaxHeadSize',.24);
            tx=U(i,1)+sides(i)*.32;ha='left';if sides(i)<0,ha='right';end
            plot(a,[U(i,1) tx],[U(i,2) ly(i)],':','Color','k','LineWidth',.65);
            text(a,tx,ly(i),labs{i},'HorizontalAlignment',ha,'FontSize',8.6,'FontWeight','bold','BackgroundColor','w','Margin',1.3);
        end
        axis(a,'equal');xlim(a,withPadding([Z(:,1);U(:,1)+sides*1.46],.07,.07));ylim(a,withPadding([Z(:,2);ly],.09,.09));
    end
    topLegend(a,L,compose('Class %d',groups));labelAxes(a,xl,yl);
elseif strcmp(key,'silhouette')
    sv=clusterSilhouette(F,g);offset=0;yt=zeros(size(groups));
    for i=1:numel(groups)
        z=sort(sv(g==groups(i)));rows=(1:numel(z))'+offset;
        patch(a,[zeros(size(z));flipud(z)],[rows;flipud(rows)],P(i,:),'FaceAlpha',.77,'EdgeColor','none');
        yt(i)=mean(rows);offset=offset+numel(z)+9;
    end
    xline(a,mean(sv),'--',sprintf('Mean = %.2f',mean(sv)),'Color',ink,'LineWidth',1.4);
    yticks(a,yt);yticklabels(a,compose('Class %d',groups));labelAxes(a,'Silhouette coefficient','');
else
    coeff=[.65 -.40 .32 .22 -.12 .08];phi=(F-mean(F,1)).*coeff;
    imp=mean(abs(phi),1);[~,rank0]=sort(imp,'descend');
    for i=1:numel(rank0)
        j=rank0(i);
        if strcmp(key,'shap')
            c=(F(:,j)-min(F(:,j)))/max(max(F(:,j))-min(F(:,j)),1e-12);
            z=phi(:,j);edges=linspace(min(z),max(z),24);
            bins=discretize(z,edges);u=zeros(size(z));
            for v=unique(bins)'
                pick=find(bins==v);u(pick)=(randperm(numel(pick))-(numel(pick)+1)/2)*.026;
            end
            scatter(a,z,i+u,14,c,'filled','MarkerFaceAlpha',.82);
        else
            barh(a,i,imp(j),.59,'FaceColor',P(i,:),'EdgeColor','none');
            text(a,imp(j)+.013*max(imp),i,sprintf('%.3f',imp(j)),'FontSize',9);
        end
    end
    if strcmp(key,'shap')
        colormap(a,div);clim(a,[0 1]);cb=colorbar(a);cb.Label.String='Feature value (scaled)';
        xline(a,0,'Color',grey,'LineWidth',.85);xl='Linear SHAP value';
    else
        xlim(a,[0 1.17*max(imp)]);xl='Mean absolute linear contribution';
    end
    tickText(a,labs(rank0),true);ylim(a,[.37 numel(rank0)+.63]);a.YDir='reverse';a.YGrid='off';labelAxes(a,xl,'');
end
@@ loss learning learn_board cv_folds robustness_board
x=D[:,0];Y=D[:,1:]
if KEY=='cv_folds':
    for row in Y:a.plot(np.arange(1,len(row)+1),row,color=tint(grey,.46),lw=1.03,marker='o',ms=4.3)
    trace(a,np.arange(1,Y.shape[1]+1),Y.mean(0),0,'Fold mean',True,lw=2.6,ms=7)
    tickText(a,h[1:]);legend(a);axes_label(a,xl,yl)
elif KEY=='learning':
    band(a,x,Y[:,1]-Y[:,2],Y[:,1]+Y[:,2],P[1],.19)
    for i in range(2):trace(a,x,Y[:,i],i,['Training','Validation ± SD'][i])
    axes_label(a,xl,yl);legend(a)
elif KEY=='robustness_board':
    a,b=panel(f,1,2);f.subplots_adjust(left=.087,right=.961,top=.797,wspace=.39)
    lineSet(a,x,Y,h,trace,True,False)
    lineSet(b,x,100*(1-Y/Y[[0]]),h,trace,True,False)
    axes_label(a,xl,yl,'a)  Scores');axes_label(b,xl,'Relative drop (%)','b)  Noise sensitivity')
    f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.976),ncol=4)
else:
    if KEY=='learn_board':
        a,b,c=panel(f,3,1,sharex=True)
        f.subplots_adjust(top=.876,hspace=.19,bottom=.12)
    for i in range(2):trace(a,x,Y[:,i],i,['Train','Validation'][i],False,lw=1.55)
    j=np.argmin(Y[:,1]);a.scatter(x[j],Y[j,1],color=P[1],marker='*',s=125,ec='white',lw=.52,zorder=5)
    a.axvline(x[j],lw=.91,ls=':',color=ink,label=f'Minimum at {x[j]:g}')
    legend(a);axes_label(a,xl if KEY=='loss' else None,yl)
    if KEY=='learn_board':
        for i in range(2):trace(b,x,Y[:,i+2],i,None,False,lw=1.55)
        gap=Y[:,2]-Y[:,3];band(c,x,np.zeros(len(gap)),gap,P[2],.22);trace(c,x,gap,2,None,False,ls='-',lw=1.4)
        for ax in (b,c):ax.axvline(x[j],ls=':',color=ink,lw=.98)
        axes_label(b,None,'Accuracy');axes_label(c,xl,'Train - val.')
%%
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'cv_folds')
    plot(a,1:size(Y,2),Y','o-','Color',tint(grey,.46),'LineWidth',1.03,'MarkerSize',4.3);
    L=drawLine(a,1:size(Y,2),mean(Y,1),1,'Fold mean',true,'LineWidth',2.6,'MarkerSize',7);
    tickText(a,h(2:end));topLegend(a,L,{'Fold mean'});labelAxes(a,xl,yl);
elseif strcmp(key,'learning')
    band(a,x,Y(:,2)-Y(:,3),Y(:,2)+Y(:,3),P(2,:),.19);
    for i=1:2,L(i)=drawLine(a,x,Y(:,i),i,'',true);end
    labelAxes(a,xl,yl);topLegend(a,L,{'Training','Validation ± SD'});
elseif strcmp(key,'robustness_board')
    aa=panels(f,1,2);a=aa(1);b=aa(2);
    L=lineSet(a,x,Y,h,true,false);lineSet(b,x,100*(1-Y./Y(1,:)),h,true,false);
    labelAxes(a,xl,yl,'a)  Scores');labelAxes(b,xl,'Relative drop (%)','b)  Noise sensitivity');
    lg=topLegend(a,L,h(2:end));lg.Layout.Tile='north';
else
    if strcmp(key,'learn_board')
        aa=panels(f,3,1);a=aa(1);b=aa(2);c=aa(3);a.XTickLabel=[];b.XTickLabel=[];
    else,xlabel(a,xl);end
    L=gobjects(1,3);
    for i=1:2,L(i)=drawLine(a,x,Y(:,i),i,'',false,'LineWidth',1.55);end
    [~,j]=min(Y(:,2));scatter(a,x(j),Y(j,2),118,P(2,:),'p','filled','MarkerEdgeColor','w');
    L(3)=xline(a,x(j),':','Color',ink,'LineWidth',.95);
    topLegend(a,L,{'Train','Validation',sprintf('Minimum at %g',x(j))});ylabel(a,yl);
    if strcmp(key,'learn_board')
        for i=1:2,drawLine(b,x,Y(:,i+2),i,'',false,'LineWidth',1.55);end
        gap=Y(:,3)-Y(:,4);band(c,x,zeros(size(gap)),gap,P(3,:),.22);drawLine(c,x,gap,3,'',false,'LineStyle','-','LineWidth',1.4);
        for ax=[b c],xline(ax,x(j),':','Color',ink,'LineWidth',.98);end
        labelAxes(b,'','Accuracy');labelAxes(c,xl,'Train - val.');
    end
end
@@ efficiency pareto_front grouped_trade ablation_board
x,y=D[:,:2].T;sel=frontIndex(D);n=len(D)
if KEY=='efficiency':
    dx=max(np.ptp(x),1e-6);dy=max(np.ptp(y),1e-6)
    # Try each quadrant, avoiding the other markers and the labels already placed.
    points=np.column_stack((x/dx,y/dy));occupied=points.copy()
    offsets=np.array([[.042,.056],[.042,-.056],[-.042,.056],[-.042,-.056],[0,.081],[0,-.081],[.065,0],[-.065,0]])
    for i,(u,v) in enumerate(zip(x,y)):
        a.scatter(u,v,s=39+6*D[i,3],c=[P[i]],marker=o['markers'][i%len(o['markers'])],ec='white',lw=.7)
        probes=points[i]+offsets
        distances=np.linalg.norm((probes[:,None,:]-occupied[None,:,:])/[.06,.056],axis=2)
        pos=probes[np.argmax(distances.min(axis=1)-np.arange(len(offsets))*.008)]
        occupied=np.vstack([occupied,pos])
        a.text(pos[0]*dx,pos[1]*dy,f'M{i+1}',ha='center',va='center',fontsize=9)
    a.margins(.13,.17);axes_label(a,xl,yl,'Marker area increases with energy')
elif KEY=='ablation_board':
    a,b,c=panel(f,1,3,gridspec_kw={'width_ratios':[1,1,1.4]})
    f.subplots_adjust(left=.072,right=.963,top=.835,wspace=.45)
    idx=np.arange(n)+1;labs=[f'V{j}' for j in idx]
    for i in range(n):
        a.barh(i+1,y[i]-y[0],height=.55,color=P[0 if y[i]>=y[0] else 1])
        b.barh(i+1,x[i],height=.55,color=P[2])
        c.scatter(x[i],y[i],c=[P[i]],s=55,marker=o['markers'][i])
        c.annotate(labs[i],(x[i],y[i]),xytext=(4,6 if i%2==0 else -12),textcoords='offset points',fontsize=8)
    for ax in [a,b]:ax.set_ylim(n+.5,.5);tickText(ax,labs,True)
    c.margins(.18);axes_label(a,'Gain (pp)',None,'a)  vs V1');axes_label(b,xl,None,'b)  Cost');axes_label(c,xl,yl,'c)  Trade-off')
else:
    if KEY=='grouped_trade':
        a,b=panel(f,1,2);f.subplots_adjust(top=.8,left=.092,right=.968,wspace=.34)
    a.scatter(x,y,c=[tint(P[0],.55)],s=25,ec='white',lw=.36,label='Candidates')
    a.plot(x[sel],y[sel],marker='o',ms=5.2,mfc='white',c=P[1],lw=1.5,label='Pareto front')
    axes_label(a,xl,yl)
    if KEY=='grouped_trade':
        norm=(D-D.min(0))/np.maximum(np.ptp(D,axis=0),1e-12);norm[:,[0,2,3]]=1-norm[:,[0,2,3]]
        b.plot(np.arange(1,5),norm.T,c=tint(grey,.78),lw=.62)
        for j in sel:b.plot(np.arange(1,5),norm[j],c=P[1],lw=1.15,alpha=.8)
        tickText(b,h);b.tick_params(axis='x',rotation=24);axes_label(b,None,'Utility (scaled)')
        f.legend(*a.get_legend_handles_labels(),ncol=2,loc='upper center')
    else:legend(a,2)
%%
x=D(:,1);y=D(:,2);sel=frontIndex(D);n=size(D,1);
if strcmp(key,'efficiency')
    dx=max(max(x)-min(x),1e-6);dy=max(max(y)-min(y),1e-6);
    points=[x/dx y/dy];occupied=points;
    offsets=[.042 .056;.042 -.056;-.042 .056;-.042 -.056;0 .081;0 -.081;.065 0;-.065 0];
    for i=1:n
        scatter(a,x(i),y(i),39+6*D(i,4),P(i,:),o.markers{1+mod(i-1,numel(o.markers))},'filled','MarkerEdgeColor','w');
        probes=points(i,:)+offsets;
        distances=hypot((probes(:,1)-occupied(:,1)')/.06,(probes(:,2)-occupied(:,2)')/.056);
        [~,best]=max(min(distances,[],2)-(0:size(offsets,1)-1)'*.008);
        pos=probes(best,:);occupied=[occupied;pos];
        text(a,pos(1)*dx,pos(2)*dy,sprintf('M%d',i),'HorizontalAlignment','center','FontSize',9);
    end
    xlim(a,withPadding(x,.13,.15));ylim(a,withPadding(y,.15,.15));labelAxes(a,xl,yl,'Marker area increases with energy');
elseif strcmp(key,'ablation_board')
    aa=panels(f,1,3);a=aa(1);b=aa(2);c=aa(3);labs=compose('V%d',1:n);
    for i=1:n
        barh(a,i,y(i)-y(1),.55,'FaceColor',P(1+(y(i)<y(1)),:),'EdgeColor','none');
        barh(b,i,x(i),.55,'FaceColor',P(3,:),'EdgeColor','none');
        scatter(c,x(i),y(i),56,P(i,:),o.markers{i},'filled');
        text(c,x(i)+.29,y(i)+.55*(-1)^(i-1),labs{i},'FontSize',8);
    end
    for ax=[a b],ylim(ax,[.5 n+.5]);ax.YDir='reverse';tickText(ax,labs,true);end
    xlim(c,withPadding(x,.12,.2));ylim(c,withPadding(y,.2,.2));
    labelAxes(a,'Gain (pp)','','a)  vs V1');labelAxes(b,xl,'','b)  Cost');labelAxes(c,xl,yl,'c)  Trade-off');
else
    if strcmp(key,'grouped_trade'),aa=panels(f,1,2);a=aa(1);b=aa(2);end
    L=gobjects(1,2);L(1)=scatter(a,x,y,26,tint(P(1,:),.55),'filled','MarkerEdgeColor','w');
    L(2)=plot(a,x(sel),y(sel),'o-','Color',P(2,:),'MarkerFaceColor','w','MarkerSize',5.5,'LineWidth',1.5);
    labelAxes(a,xl,yl);lg=topLegend(a,L,{'Candidates','Pareto front'},2);
    if strcmp(key,'grouped_trade')
        U=(D-min(D,[],1))./max(max(D,[],1)-min(D,[],1),1e-12);
        U(:,[1 3 4])=1-U(:,[1 3 4]);
        plot(b,1:4,U','Color',tint(grey,.78),'LineWidth',.62);
        plot(b,1:4,U(sel,:)','Color',tint(P(2,:),.13),'LineWidth',1.15);
        tickText(b,h);xtickangle(b,24);labelAxes(b,'','Utility (scaled)');lg.Layout.Tile='north';
    end
end
