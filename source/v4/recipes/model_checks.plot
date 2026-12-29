@@ loss
x,lt,lv,at,av=D.T
if np.any(np.diff(x)<=0) or np.min(D[:,3:])<0 or np.max(D[:,3:])>1:raise ValueError('Use ordered epochs and accuracies in [0,1]')
j=np.argmin(lv);a.set_position([.093,.155,.374,.674]);b=f.add_axes([.589,.155,.376,.674])
for ax,u,v,label in [(a,lt,lv,'Loss'),(b,at*100,av*100,'Accuracy (%)')]:
    ax.fill_between(x,u,v,fc=tint(P[0],.865),lw=0)
    ax.plot(x,u,c=P[0],lw=1.58)
    ax.plot(x,v,c=P[1],lw=1.65,ls='--')
    ax.axvline(x[j],c='#394251',lw=1,ls=':')
    ax.plot(x[j],v[j],'o',mfc=P[1],mec='white',ms=7,mew=1)
    axes_label(ax,xl,label)
    ax.set_xlim(spanPad(x,.028));ax.set_ylim(spanPad(np.r_[u,v],.072))
panelName(a,f'Minimum validation loss   {lv[j]:.3g}')
panelName(b,f'At epoch {x[j]:g}   /   validation {100*av[j]:.1f}%')
f.legend(a.lines[:3],['Training','Validation','Minimum validation loss'],ncol=3,loc='upper center',bbox_to_anchor=(.525,1.012),fontsize=9.67)
%%
x=D(:,1);lt=D(:,2);lv=D(:,3);at=D(:,4);av=D(:,5);
assert(all(diff(x)>0)&&min([at;av])>=0&&max([at;av])<=1,'Use ordered epochs and accuracies in [0,1].');
[~,j]=min(lv);a.Position=[.093 .155 .374 .674];b=axes('Parent',f,'Position',[.589 .155 .376 .674]);hold(b,'on');
for i=1:2
    if i==1,ax=a;u=lt;v=lv;label='Loss';else,ax=b;u=100*at;v=100*av;label='Accuracy (%)';end
    patch(ax,[x;flipud(x)],[u;flipud(v)],tint(P(1,:),.865),'EdgeColor','none');
    h1=plot(ax,x,u,'Color',P(1,:),'LineWidth',1.58);h2=plot(ax,x,v,'--','Color',P(2,:),'LineWidth',1.65);
    xlim(ax,spanPad(x,.028));ylim(ax,spanPad([u;v],.072));h3=plot(ax,[x(j) x(j)],ylim(ax),':','Color',[.22 .26 .32],'LineWidth',1);
    plot(ax,x(j),v(j),'o','MarkerFaceColor',P(2,:),'MarkerEdgeColor','w','MarkerSize',7,'LineWidth',1);
    labelAxes(ax,xl,label);if i==1,handles=[h1 h2 h3];end
end
panelName(a,sprintf('Minimum validation loss   %.3g',lv(j)));panelName(b,sprintf('At epoch %g   /   validation %.1f%%',x(j),100*av(j)));
lg=doubleLegend(a,handles,{'Training','Validation','Minimum validation loss'},3);lg.Units='normalized';pos=lg.Position;lg.Position=[.525-pos(3)/2 .926 pos(3:4)];
@@ umap
g=D[:,0];features=D[:,1:-2];x,y=D[:,-2:].T;groups=np.unique(g);m=len(groups)
sd=features.std(0,ddof=1)
if np.any(sd<=0):raise ValueError('Each feature should vary')
Z=(features-features.mean(0))/sd
means=np.array([Z[g==k].mean(0) for k in groups])
labels=[f'C{k:g}' for k in groups]
a.set_position([.093,.159,.399,.711]);b=f.add_axes([.642,.159,.319,.711])
for i,k in enumerate(groups):
    mask=g==k;c=P[i]
    a.scatter(x[mask],y[mask],fc=tint(c,.31),ec=tint(c,-.22),s=19,marker='os^d><'[i%6],lw=.57,label=labels[i]+f' ({sum(mask)})')
a.set_xlim(spanPad(x));a.set_ylim(spanPad(y));axes_label(a,'UMAP 1','UMAP 2')
a.legend(loc='lower center',bbox_to_anchor=(.5,1.012),borderaxespad=0,ncol=m,handlelength=1.1,handletextpad=.34,columnspacing=.75,fontsize=9.5)
n=features.shape[1];size=max(np.max(abs(means)),1e-10)
b.set(xlim=(.5,m+.5),ylim=(n+.5,.5),yticks=np.arange(1,n+1),yticklabels=h[1:-2],xticks=np.arange(1,m+1),xticklabels=labels)
b.tick_params(length=0,pad=6)
for i,col in enumerate(means,1):
    for j,v in enumerate(col,1):
        b.add_patch(plt.Rectangle((i-.49,j-.49),.98,.98,fc=tint(P[int(v<0)],.98-.57*abs(v)/size),ec='white',lw=1))
        centerLabel(b,i,j,f'{v:+.2f}',9.95,'center',abs(v)==max(abs(means[:,j-1])))
panelName(b,'Mean feature z-score')
b.set_xlabel('Standardized before grouping',fontsize=9.6)
%%
g=D(:,1);features=D(:,2:end-2);x=D(:,end-1);y=D(:,end);groups=unique(g);m=numel(groups);
sd=std(features);assert(min(sd)>0,'Each feature should vary.');
Z=(features-mean(features))./sd;means=zeros(m,size(features,2));
a.Position=[.093 .159 .399 .711];b=axes('Parent',f,'Position',[.642 .159 .319 .711]);hold(b,'on');
handles=gobjects(1,m);labs=cell(1,m);names=labs;mk='os^d><';
for i=1:m
    mask=g==groups(i);c=P(i,:);means(i,:)=mean(Z(mask,:),1);
    names{i}=sprintf('C%g',groups(i));labs{i}=sprintf('%s (%d)',names{i},sum(mask));
    handles(i)=scatter(a,x(mask),y(mask),19,'Marker',mk(1+mod(i-1,6)),'MarkerFaceColor',tint(c,.31),'MarkerEdgeColor',tint(c,-.22),'LineWidth',.57);
end
xlim(a,spanPad(x));ylim(a,spanPad(y));labelAxes(a,'UMAP 1','UMAP 2');lg=doubleLegend(a,handles,labs,m);lg.ItemTokenSize=[11 11];lg.FontSize=9.5;
n=size(features,2);lim=max(max(abs(means(:))),1e-10);set(b,'XLim',[.5 m+.5],'YLim',[.5 n+.5],'YDir','reverse','YTick',1:n,'YTickLabel',h(2:end-2),'XTick',1:m,'XTickLabel',names,'TickLength',[0 0]);
for i=1:m
    for j=1:n
        v=means(i,j);rectangle(b,'Position',[i-.49 j-.49 .98 .98],'FaceColor',tint(P(1+(v<0),:),.98-.57*abs(v)/lim),'EdgeColor','w');
        centerLabel(b,i,j,sprintf('%+.2f',v),9.95,'center',abs(v)==max(abs(means(:,j))));
    end
end
panelName(b,'Mean feature z-score');xlabel(b,'Standardized before grouping','FontSize',9.6);
@@ threshold_sweep
y=D[:,0];sco=D[:,-1]
if set(y)!={0,1} or np.min(sco)<0 or np.max(sco)>1:raise ValueError('Use binary labels and probabilities')
q=np.linspace(.01,.99,121);pred=sco[:,None]>=q;tp=y@pred;total=pred.sum(0)
prec=tp/np.maximum(total,1);rec=tp/sum(y);F=2*tp/(total+sum(y));j=np.argmax(F)
a.set_position([.09,.169,.475,.68]);b=f.add_axes([.672,.169,.295,.68])
for i,(v,nm) in enumerate(zip((prec,rec,F),('Precision','Recall','F1'))):
    a.plot(q,v,color=P[i],lw=1.85,ls=['-','--','-.'][i],label=nm)
    a.plot(q[j],v[j],marker='os^'[i],ms=6.35,markerfacecolor=P[i],markeredgecolor='white')
a.axvline(q[j],ls=':',c='#363e45',lw=1.15)
a.set(xlim=(0,1),ylim=(-.03,1.06));axes_label(a,'Probability threshold','Score')
a.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,borderaxespad=0,fontsize=9.85)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,6)
for i,(label,value) in enumerate([('Precision',f'{prec[j]:.3f}'),('Recall',f'{rec[j]:.3f}'),('F1',f'{F[j]:.3f}'),('True positives',f'{tp[j]:.0f}'),('False positives',f'{total[j]-tp[j]:.0f}'),('Missed positives',f'{sum(y)-tp[j]:.0f}')],1):
    if i<=3:b.plot(.071,i,marker='os^'[i-1],ms=6.2,color=P[i-1])
    centerLabel(b,.151,i,label,9.8,'left')
    centerLabel(b,.931,i,value,9.8,'right',True)
panelName(b,f'Max F1 at {q[j]:.4f}')
b.set_xlabel(h[-1]+f'   /   n = {len(y)}',fontsize=10)
%%
y=D(:,1);sco=D(:,end);assert(isequal(unique(y),[0;1]) && min(sco)>=0 && max(sco)<=1,'Use binary labels and probabilities.');
q=linspace(.01,.99,121);pred=sco>=q;tp=y'*double(pred);total=sum(pred);
prec=tp./max(total,1);rec=tp/sum(y);F=2*tp./(total+sum(y));[~,j]=max(F);
a.Position=[.09 .169 .475 .68];b=axes('Parent',f,'Position',[.672 .169 .295 .68]);hold(b,'on');
data=[prec;rec;F];names={'Precision','Recall','F1'};handles=gobjects(1,3);mk='os^';ls={'-','--','-.'};
for i=1:3
    handles(i)=plot(a,q,data(i,:),'Color',P(i,:),'LineWidth',1.85,'LineStyle',ls{i});
    plot(a,q(j),data(i,j),mk(i),'MarkerSize',6.35,'MarkerFaceColor',P(i,:),'MarkerEdgeColor','w');
end
xlim(a,[0 1]);ylim(a,[-.03 1.06]);plot(a,[q(j) q(j)],ylim(a),':','Color',[.2 .24 .27],'LineWidth',1.15);
labelAxes(a,'Probability threshold','Score');lg=doubleLegend(a,handles,names,3);lg.FontSize=9.85;
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},6);
labels=[names {'True positives','False positives','Missed positives'}];
vals=[data(:,j);tp(j);total(j)-tp(j);sum(y)-tp(j)];
for i=1:6
    fmt='%.0f';
    if i<=3
        plot(b,.071,i,mk(i),'MarkerSize',6.2,'MarkerFaceColor',P(i,:),'Color',P(i,:));fmt='%.3f';
    end
    centerLabel(b,.151,i,labels{i},9.8,'left');centerLabel(b,.931,i,sprintf(fmt,vals(i)),9.8,'right',true);
end
panelName(b,sprintf('Max F1 at %.4f',q(j)));xlabel(b,sprintf('%s   /   n = %d',h{end},numel(y)),'FontSize',10);
@@ det
y=D[:,0];m=D.shape[1]-1
a.set_position([.094,.157,.4,.681]);b=f.add_axes([.616,.157,.348,.681])
a.axvspan(0,.1,color=tint(P[0],.85),lw=0)
handles=[]
for i,score in enumerate(D.T[1:]):
    fp,tp,prec,auc,ap=rates(y,score)
    handles.append(trace(a,fp,1-tp,i,h[i+1],False,lw=1.72))
    trace(b,fp,1-tp,i,h[i+1],False,lw=1.8)
for ax,lim in [(a,1),(b,.10)]:
    ax.set(xlim=(0,lim),ylim=(0,1.01),xticks=np.linspace(0,lim,6))
    axes_label(ax,'False positive rate','False negative rate')
    ax.tick_params(axis='y',pad=9);ax.tick_params(axis='x',pad=6)
    ax.grid(True,color='#d7dfe7',lw=.55)
panelName(a,'All thresholds');panelName(b,'Low false-positive region')
f.legend(handles,h[1:],ncol=min(6,m),loc='upper center',bbox_to_anchor=(.528,1.008),fontsize=9.6)
%%
y=D(:,1);m=size(D,2)-1;a.Position=[.094 .157 .4 .681];b=axes('Parent',f,'Position',[.616 .157 .348 .681]);hold(b,'on');
patch(a,[0 .1 .1 0],[0 0 1.01 1.01],tint(P(1,:),.85),'EdgeColor','none');
handles=gobjects(1,m);
for i=1:m
    [fp,tp]=rates(y,D(:,i+1));
    handles(i)=drawLine(a,fp,1-tp,i,h{i+1},false,'LineWidth',1.72);
    drawLine(b,fp,1-tp,i,h{i+1},false,'LineWidth',1.8);
end
for ax=[a b]
    mx=1;if ax==b,mx=.1;end
    xlim(ax,[0 mx]);ylim(ax,[0 1.01]);xticks(ax,linspace(0,mx,6));
    labelAxes(ax,'False positive rate','False negative rate');set(ax,'XGrid','on','YGrid','on','GridColor',[215 223 231]/255,'GridAlpha',.72);
end
panelName(a,'All thresholds');panelName(b,'Low false-positive region');
lg=doubleLegend(a,handles,h(2:end),min(6,m));lg.Units='normalized';lg.FontSize=9.6;pos=lg.Position;lg.Position=[.528-pos(3)/2 .925 pos(3:4)];
