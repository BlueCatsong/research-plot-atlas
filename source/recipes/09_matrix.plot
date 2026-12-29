@@ correlation clustermap triangular_heatmap bubble_corr matrix_heatmap partial_corr feature_corr hyperparam calendar_heatmap matrix_tracks dendrogram
if KEY=='dendrogram':
    T,order=treeOrder(D)
    plotTree(a,T,order,P[0]);tickText(a,[f'S{i+1}' for i in order]);a.grid(False,axis='x');axes_label(a,xl,yl)
elif KEY in ('calendar_heatmap','matrix_heatmap','matrix_tracks','hyperparam'):
    if KEY=='calendar_heatmap':
        displayHeat(f,a,D.T,cm,'Count')
        tickText(a,h,True);a.set_xticks(range(1,len(D)+1))
    elif KEY=='hyperparam':
        displayHeat(f,a,D[:,1:],cm,'Validation',[.68,.96],'%.2f')
        tickText(a,h[1:]);tickText(a,[str(int(d)) for d in D[:,0]],True)
    else:
        track=KEY=='matrix_tracks'
        if track:
            a.set_position([.113,.148,.637,.58])
            top=f.add_axes([.113,.749,.637,.142],sharex=a)
            side=f.add_axes([.763,.148,.16,.58],sharey=a)
            top.bar(np.arange(1,D.shape[1]+1),D.sum(0),color=P[0],width=.77)
            side.barh(np.arange(1,D.shape[0]+1),D.sum(1),color=P[1],height=.77)
            top.tick_params(labelbottom=False);side.tick_params(labelleft=False);top.grid(False);side.grid(False)
            top.set_title('Column sums',loc='left');side.set_title('Row sums')
        displayHeat(f,a,D,cm,'Count',None,'%.0f',not track)
        tickText(a,h);tickText(a,[f'C{i+1}' for i in range(len(D))],True)
    axes_label(a,xl,yl)
else:
    F=D[:,1:7] if KEY=='feature_corr' else D
    labs=h[1:7] if KEY=='feature_corr' else h
    M=np.corrcoef(F.T);m=len(M)
    if KEY=='partial_corr':
        Q=np.linalg.pinv(M);M=-Q/np.sqrt(np.outer(np.diag(Q),np.diag(Q)));np.fill_diagonal(M,1)
    if KEY=='triangular_heatmap':M[np.triu_indices(m,1)]=np.nan
    if KEY=='bubble_corr':
        ii,jj=np.tril_indices(m)
        im=a.scatter(jj+1,ii+1,c=M[ii,jj],s=44+1110*abs(M[ii,jj]),cmap=div,vmin=-1,vmax=1,ec=grey,lw=.45)
        for i,j in zip(ii,jj):
            v=M[i,j]
            if abs(v)>.54:
                rgb=div((v+1)/2);clr='white' if np.dot(rgb[:3],[.299,.587,.114])<.56 else ink
                a.text(j+1,i+1,f'{v:.1f}',color=clr,ha='center',va='center',fontsize=8.4)
        f.colorbar(im,ax=a,label='Pearson r',shrink=.9)
        a.set(xlim=(.5,m+.5),ylim=(m+.5,.5),aspect='equal');a.grid(False)
    else:
        clustered=KEY=='clustermap'
        if clustered:
            T,order=treeOrder(F.T);M=M[order][:,order];labs=[labs[i] for i in order]
            a.set_position([.25,.185,.545,.574])
            top=f.add_axes([.25,.771,.545,.159]);left=f.add_axes([.09,.185,.152,.574])
            plotTree(top,T,order,P[0]);plotTree(left,T,order,P[0],True)
            top.set_axis_off();left.set_axis_off();a.yaxis.tick_right()
        displayHeat(f,a,M,div,'Partial r' if KEY=='partial_corr' else 'Pearson r',[-1,1],'%.2f',not clustered)
    tickText(a,labs);tickText(a,labs,True)
    a.tick_params(axis='x',rotation=24);a.tick_params(length=0)
%%
if strcmp(key,'dendrogram')
    [T,order]=treeOrder(D);plotTree(a,T,order,P(1,:));tickText(a,compose('S%d',order));
    a.XGrid='off';labelAxes(a,xl,yl);
elseif ismember(key,{'calendar_heatmap','matrix_heatmap','matrix_tracks','hyperparam'})
    if strcmp(key,'calendar_heatmap')
        displayHeat(a,D',cm,'Count');tickText(a,h,true);xticks(a,1:size(D,1));
    elseif strcmp(key,'hyperparam')
        displayHeat(a,D(:,2:end),cm,'Validation',[.68 .96],'%.2f');
        tickText(a,h(2:end));tickText(a,string(D(:,1)),true);
    else
        track=strcmp(key,'matrix_tracks');
        if track
            a.Position=[.113 .148 .637 .58];
            top=axes('Parent',f,'Position',[.113 .749 .637 .142]);hold(top,'on');
            side=axes('Parent',f,'Position',[.763 .148 .16 .58]);hold(side,'on');
            bar(top,1:size(D,2),sum(D,1),.77,'FaceColor',P(1,:),'EdgeColor','none');xlim(top,[.5 size(D,2)+.5]);
            barh(side,1:size(D,1),sum(D,2),.77,'FaceColor',P(2,:),'EdgeColor','none');ylim(side,[.5 size(D,1)+.5]);
            side.YDir='reverse';top.XTickLabel=[];side.YTickLabel=[];grid(top,'off');grid(side,'off');
            title(top,'Column sums');title(side,'Row sums');
        end
        displayHeat(a,D,cm,'Count',[],'%.0f',~track);tickText(a,h);tickText(a,compose('C%d',1:size(D,1)),true);
    end
    labelAxes(a,xl,yl);
else
    F=D;labs=h;
    if strcmp(key,'feature_corr'),F=D(:,2:7);labs=h(2:7);end
    M=corrcoef(F);m=size(M,1);lab='Pearson r';
    if strcmp(key,'partial_corr')
        Q=pinv(M);M=-Q./sqrt(diag(Q)*diag(Q)');M(1:m+1:end)=1;lab='Partial r';
    end
    if strcmp(key,'triangular_heatmap'),M(triu(true(m),1))=NaN;end
    if strcmp(key,'bubble_corr')
        [ii,jj]=find(tril(true(m)));idx=sub2ind(size(M),ii,jj);
        scatter(a,jj,ii,44+1110*abs(M(idx)),M(idx),'filled','MarkerEdgeColor',grey,'LineWidth',.45);
        colormap(a,div);clim(a,[-1 1]);cb=colorbar(a);cb.Label.String='Pearson r';
        for it=1:numel(idx)
            v=M(idx(it));if abs(v)<=.54,continue;end
            clr=ink;rgb=div(max(1,min(256,round((v+1)*127.5)+1)),:);
            if rgb*[.299;.587;.114]<.56,clr=[1 1 1];end
            text(a,jj(it),ii(it),sprintf('%.1f',v),'Color',clr,'FontSize',9,'HorizontalAlignment','center');
        end
        xlim(a,[.5 m+.5]);ylim(a,[.5 m+.5]);axis(a,'square');a.YDir='reverse';grid(a,'off');
    else
        clustered=strcmp(key,'clustermap');
        if clustered
            [T,order]=treeOrder(F');M=M(order,order);labs=labs(order);
            a.Position=[.25 .185 .545 .574];a.YAxisLocation='right';
            top=axes('Parent',f,'Position',[.25 .771 .545 .159]);hold(top,'on');
            left=axes('Parent',f,'Position',[.09 .185 .152 .574]);hold(left,'on');
            plotTree(top,T,order,P(1,:));plotTree(left,T,order,P(1,:),true);axis(top,'off');axis(left,'off');
        end
        displayHeat(a,M,div,lab,[-1 1],'%.2f',~clustered);
    end
    tickText(a,labs);tickText(a,labs,true);xtickangle(a,24);a.TickLength=[0 0];
end
@@ pairplot correlogram
n=3 if KEY=='pairplot' else 4
aa=panel(f,n,n);f.subplots_adjust(left=.106,bottom=.122,right=.948,top=.955,hspace=.16,wspace=.19)
M=np.corrcoef(D.T)
for i in range(n):
    for j in range(n):
        ax=aa[i*n+j]
        if i==j:histSeries(ax,D[:,i],15,P[i])
        elif KEY=='correlogram' and i<j:
            v=M[i,j];clr=div(.5+v/2)
            ax.set_facecolor(clr)
            ax.text(.5,.5,f'{v:+.2f}',transform=ax.transAxes,ha='center',va='center',color='white' if np.dot(clr[:3],[.299,.587,.114])<.56 else ink,weight='bold',fontsize=13)
            ax.set_xticks([]);ax.set_yticks([])
        else:ax.scatter(D[:,j],D[:,i],s=8,c=[P[i]],alpha=.46,lw=0)
        ax.grid(False)
        ax.tick_params(labelbottom=i==n-1,labelleft=j==0,axis='both',labelsize=8,length=2.5,pad=2)
        if i==n-1:ax.set_xlabel(h[j],fontsize=10)
        if j==0:ax.set_ylabel(h[i],fontsize=10)
%%
n=3;if strcmp(key,'correlogram'),n=4;end
aa=panels(f,n,n);M=corrcoef(D);
for i=1:n
    for j=1:n
        ax=aa((i-1)*n+j);ax.FontSize=8;
        if i==j
            histSeries(ax,D(:,i),15,P(i,:));
        elseif strcmp(key,'correlogram') && i<j
            v=M(i,j);clr=div(1+round(255*(.5+v/2)),:);ax.Color=clr;
            tc=ink;if clr*[.299;.587;.114]<.56,tc=[1 1 1];end
            text(ax,.5,.5,sprintf('%+.2f',v),'Units','normalized','HorizontalAlignment','center','Color',tc,'FontWeight','bold','FontSize',13);
            ax.XTick=[];ax.YTick=[];
        else
            scatter(ax,D(:,j),D(:,i),8,P(i,:),'filled','MarkerFaceAlpha',.46);
        end
        grid(ax,'off');
        if i==n,xlabel(ax,h{j},'FontSize',10);else,ax.XTickLabel=[];end
        if j==1,ylabel(ax,h{i},'FontSize',10);else,ax.YTickLabel=[];end
    end
end
@@ radar parallel ternary
if KEY=='ternary':
    A=D/D.sum(1,keepdims=True)
    V=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    xy=A@V
    for i in range(3):
        a.plot(*V[[i,(i+1)%3]].T,c=ink,lw=1.2)
        for u in [.2,.4,.6,.8]:
            q=(1-u)*V[[(i+1)%3,(i+2)%3]]+u*V[i];a.plot(*q.T,color=grid,lw=.8)
        x,y=V[i];a.text(x+(x-.5)*.11,y+(.04 if y>0 else -.04),h[i],ha='center',va='center',weight='bold')
    a.scatter(*xy.T,s=26,c=A[:,0],cmap=cm,ec=grey,lw=.45)
    a.set_aspect('equal');a.set(xlim=(-.12,1.12),ylim=(-.12,1.0));a.axis('off')
elif KEY=='radar':
    f.clear();a=f.add_subplot(projection='polar');a.set_position([.15,.225,.7,.675])
    t=np.linspace(0,2*np.pi,len(h)+1);a.set_theta_offset(np.pi/2);a.set_theta_direction(-1)
    for i,row in enumerate(D):
        y=np.r_[row,row[0]];trace(a,t,y,i,f'Method {i+1}',True,markevery=1);a.fill(t,y,color=P[i],alpha=.075)
    a.set_ylim(0,1);a.set_yticks([.25,.5,.75,1]);a.set_xticks(t[:-1],h);a.tick_params(pad=9)
    legend(a,3,bbox_to_anchor=(.5,-.355))
else:
    for i,row in enumerate(D):trace(a,np.arange(1,len(h)+1),row,i,f'Method {i+1}',True,markevery=1)
    a.set_ylim(0,1.05);tickText(a,h);legend(a);axes_label(a,None,yl)
%%
if strcmp(key,'ternary')
    A=D./sum(D,2);V=[0 0;1 0;.5 sqrt(3)/2];xy=A*V;
    for i=1:3
        v=V([i mod(i,3)+1],:);plot(a,v(:,1),v(:,2),'Color',ink,'LineWidth',1.2);
        for u=[.2 .4 .6 .8]
            q=(1-u)*V(mod(i:i+1,3)+1,:)+u*V(i,:);
            plot(a,q(:,1),q(:,2),'Color',gridColor,'LineWidth',.8);
        end
        x=V(i,1);y=V(i,2);text(a,x+(x-.5)*.11,y+.04*(2*(y>0)-1),h{i},'HorizontalAlignment','center','FontWeight','bold');
    end
    scatter(a,xy(:,1),xy(:,2),26,A(:,1),'filled','MarkerEdgeColor',grey,'LineWidth',.45);
    axis(a,'equal');axis(a,'off');xlim(a,[-.1 1.1]);ylim(a,[-.08 .98]);
elseif strcmp(key,'radar')
    delete(a);a=polaraxes('Parent',f);hold(a,'on');t=linspace(0,2*pi,numel(h)+1);
    a.ThetaZeroLocation='top';a.ThetaDir='clockwise';L=gobjects(1,size(D,1));
    for i=1:size(D,1)
        L(i)=polarplot(a,t,D(i,[1:end 1]),'Color',P(i,:),'LineWidth',o.width,'Marker',o.markers{i},'MarkerFaceColor','w','LineStyle',o.styles{i});
    end
    rlim(a,[0 1]);rticks(a,[.25 .5 .75 1]);thetaticks(a,t(1:end-1)*180/pi);thetaticklabels(a,h);
    legend(a,L,compose('Method %d',1:numel(L)),'Location','southoutside','Box','off','NumColumns',3);
else
    L=gobjects(1,size(D,1));
    for i=1:size(D,1),L(i)=drawLine(a,1:numel(h),D(i,:),i,'',true);end
    ylim(a,[0 1.05]);tickText(a,h);topLegend(a,L,compose('Method %d',1:numel(L)));labelAxes(a,'',yl);
end
@@ corr_board
M=np.corrcoef(D.T);i,j=np.unravel_index(np.argmax(abs(M-np.eye(len(M)))),M.shape)
x,y=D[:,i],D[:,j];fit,e,lev,sd,q,mu,se=regressFit(x,y)
a.set_position([.105,.245,.386,.53]);b=f.add_axes([.627,.611,.32,.266]);c=f.add_axes([.627,.153,.32,.266])
displayHeat(f,a,M,div,'r',[-1,1],'%.2f',False)
tickText(a,h);tickText(a,h,True);a.tick_params(axis='x',rotation=28)
a.add_patch(Rectangle((j+.5,i+.5),1,1,fill=False,lw=2.3,ec=ink));a.set_title('a)  Pearson r',loc='left')
b.scatter(x,y,c=[P[0]],s=13,alpha=.54,lw=0);b.plot(q,mu,c=P[1],lw=1.8);axes_label(b,h[i],h[j],f'b)  Selected pair   /   r = {M[i,j]:.2f}')
c.scatter(fit,e,c=[P[2]],s=13,alpha=.54,lw=0);c.axhline(0,c=grey,lw=1);axes_label(c,'Fitted','Residual','c)  Residuals')
%%
M=corrcoef(D);R=abs(M-eye(size(M)));[~,ix]=max(R,[],'all');[j,i]=ind2sub(size(M),ix);
x=D(:,i);y=D(:,j);[fit,e,~,~,q,mu]=regressFit(x,y);
a.Position=[.105 .245 .386 .53];b=axes('Parent',f,'Position',[.627 .611 .32 .266]);hold(b,'on');
c=axes('Parent',f,'Position',[.627 .153 .32 .266]);hold(c,'on');
displayHeat(a,M,div,'r',[-1 1],'%.2f',false);tickText(a,h);tickText(a,h,true);xtickangle(a,28);
rectangle(a,'Position',[j-.5 i-.5 1 1],'LineWidth',2.3,'EdgeColor',ink);title(a,'a)  Pearson r');
scatter(b,x,y,14,P(1,:),'filled','MarkerFaceAlpha',.54);plot(b,q,mu,'Color',P(2,:),'LineWidth',1.8);
labelAxes(b,h{i},h{j},sprintf('b)  Selected pair   /   r = %.2f',M(i,j)));
scatter(c,fit,e,14,P(3,:),'filled','MarkerFaceAlpha',.54);yline(c,0,'Color',grey);labelAxes(c,'Fitted','Residual','c)  Residuals');
