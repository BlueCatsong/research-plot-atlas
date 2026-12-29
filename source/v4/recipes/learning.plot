@@ confusion
th=.5 if o['threshold'] is None else float(o['threshold'])
truth=D[:,0]
if not np.all(np.isin(truth,[0,1])) or np.any((D[:,1:]<0)|(D[:,1:]>1)) or not 0<=th<=1:raise ValueError("Use binary truth and class probabilities from 0 to 1")
labels=twoNames(o['groups']) if o['groups'] else ['Negative','Positive']
m=len(h)-1
f.clear()
for j in range(m):
    pred=D[:,j+1]>=th
    M=np.array([[np.sum((truth==k)&(pred==p)) for p in (0,1)] for k in (0,1)])
    a=f.add_axes([.121+.862*j/m,.234,.862/m-.022,.587])
    a.set(xlim=(-.5,1.5),ylim=(1.5,-.5),xticks=[0,1],xticklabels=labels,yticks=[0,1],yticklabels=labels if not j else ['', ''])
    a.tick_params(length=0,labelsize=9.5,pad=5)
    if not j:a.set_ylabel('Truth',fontsize=10.4)
    for k in (0,1):
        for l in (0,1):
            p=M[k,l]/max(1,M[k].sum())
            a.add_patch(Rectangle((l-.5,k-.5),1,1,fc=tint(P[int(k!=l)],.93-.49*np.sqrt(p)),ec='white',lw=2))
            centerLabel(a,l,k-.101,str(M[k,l]),13,'center',True)
            centerLabel(a,l,k+.167,f'{p:.1%}' if M[k].sum() else 'N/A',10.1)
    panelName(a,f'{h[j+1]}   /   {np.trace(M)/len(D):.1%}')
f.text(.543,.066,f'Predicted class at threshold {th:g}    /    counts and row percentages    /    accuracy above each panel',fontsize=10.1,ha='center')
%%
th=o.threshold;if isempty(th),th=.5;end
truth=D(:,1);
assert(all(ismember(truth,[0 1])) && min(D(:))>=0 && max(D(:))<=1 && th>=0 && th<=1,'Use binary truth and class probabilities from 0 to 1.');
labels={'Negative','Positive'};if ~isempty(o.groups),labels=twoNames(o.groups);end
m=numel(h)-1;delete(a);
for j=1:m
    pred=D(:,j+1)>=th;
    M=accumarray([truth+1 pred+1],1,[2 2]);
    a=axes('Parent',f,'Position',[.121+.862*(j-1)/m .234 .862/m-.022 .587]);hold(a,'on');
    set(a,'XLim',[-.5 1.5],'YLim',[-.5 1.5],'YDir','reverse','XTick',[0 1],'XTickLabel',labels,'YTick',[0 1],'YTickLabel',labels,'TickLength',[0 0],'TickLabelInterpreter','none','FontSize',9.5);
    if j==1,ylabel(a,'Truth','FontSize',10.4);else,yticklabels(a,{});end
    for k=1:2
        for l=1:2
            p=M(k,l)/max(1,sum(M(k,:)));
            rectangle(a,'Position',[l-1.5 k-1.5 1 1],'FaceColor',tint(P(1+(k~=l),:),.93-.49*sqrt(p)),'EdgeColor','w','LineWidth',2);
            centerLabel(a,l-1,k-1-.101,sprintf('%d',M(k,l)),13,'center',true);
            txt='N/A';if sum(M(k,:))>0,txt=sprintf('%.1f%%',p*100);end
            centerLabel(a,l-1,k-1+.167,txt,10.1);
        end
    end
    panelName(a,sprintf('%s   /   %.1f%%',h{j+1},100*trace(M)/size(D,1)));
end
txt=sprintf('Predicted class at threshold %g    /    counts and row percentages    /    accuracy above each panel',th);
annotation(f,'textbox',[.08 .032 .91 .084],'String',txt,'EdgeColor','none','Color','k','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10.1,'Interpreter','none');
@@ feature_importance
if source is not None and o['reference'] is None:raise ValueError('Set reference to your fitted coefficients')
F=D[:,1:];coef=np.array([.65,-.4,.32,.22,-.12,.08]) if o['reference'] is None else np.asarray(o['reference'])
if len(coef)!=F.shape[1]:raise ValueError("Supply one coefficient per feature in reference")
phi=(F-F.mean(0))*coef;imp=np.mean(abs(phi),axis=0)
n=len(imp);idx=np.argsort(-imp,kind='stable');b=rowPair(f,a,n,.109,.363,.058)
mx=max(imp.max(),1e-9)
a.set_xlim(0,mx*1.36);rowFrame(a,[h[j+1] for j in idx],n,False)
b.set_xlim(spanPad(phi,.055));rowFrame(b,None,n)
b.axvline(0,c='#677789',ls='--',lw=1.06)
for i,j in enumerate(idx,1):
    a.barh(i,imp[j],height=.548,color=tint(P[0],.11+.39*(i-1)/n),ec=tint(P[0],-.11),lw=.78)
    centerLabel(a,imp[j]+.035*mx,i,f'{imp[j]:.3f}',9.1,'left',True)
    u=phi[:,j]
    b.scatter(u,i+swarm(u,.247),fc=np.where((u<0)[:,None],P[1],P[0]),alpha=.54,ec='none',s=9.4)
panelName(a,'Mean absolute contribution')
panelName(b,'Individual signed contributions')
a.set_xlabel('Absolute contribution');b.set_xlabel('Contribution to the linear prediction')
%%
assert(isempty(source) || ~isempty(o.reference),'Set reference to your fitted coefficients.');
F=D(:,2:end);coef=o.reference;if isempty(coef),coef=[.65 -.4 .32 .22 -.12 .08];end
assert(numel(coef)==size(F,2),'Supply one coefficient per feature in reference.');
phi=(F-mean(F,1)).*coef(:)';imp=mean(abs(phi),1);
n=numel(imp);[~,idx]=sort(imp,'descend');b=rowPair(f,a,n,.109,.363,.058);mx=max(max(imp),1e-9);
xlim(a,[0 mx*1.36]);rowFrame(a,h(idx+1),n,false);
xlim(b,spanPad(phi,.055));rowFrame(b,{},n);plot(b,[0 0],[.5 n+.5],'--','Color',[103 119 137]/255,'LineWidth',1.06);
for i=1:n
    j=idx(i);patch(a,[0 1 1 0]*imp(j),i+[-1 -1 1 1]*.274,tint(P(1,:),.11+.39*(i-1)/n),'EdgeColor',tint(P(1,:),-.11),'LineWidth',.78);
    centerLabel(a,imp(j)+.035*mx,i,sprintf('%.3f',imp(j)),9.1,'left',true);
    u=phi(:,j);scatter(b,u,i+swarm(u,.247),9.4,P(1+(u<0),:),'filled','MarkerFaceAlpha',.54,'MarkerEdgeColor','none');
end
panelName(a,'Mean absolute contribution');panelName(b,'Individual signed contributions');
xlabel(a,'Absolute contribution');xlabel(b,'Contribution to the linear prediction');
@@ cv_folds
Y=D[:,1:];N,m=Y.shape;diff=Y[:,1:]-Y[:,[0]];lim=max(np.max(abs(diff)),1e-9)
a.set_position([.091,.155,.393,.72]);b=f.add_axes([.624,.155,.339,.72])
a.set(xlim=(.68,m+.32),ylim=spanPad(Y,.08),xticks=range(1,m+1),xticklabels=h[1:])
a.plot(np.arange(1,m+1),Y.T,color=tint(P[0],.62),lw=1.12,marker='o',ms=3.9,mec=tint(P[0],.27),mfc='white')
a.plot(np.arange(1,m+1),Y.mean(0),color=P[1],lw=2.4,marker='D',ms=6.6,mec=tint(P[1],-.12),mfc=P[1])
b.set(xlim=(.5,m-.5),ylim=(N+.5,.5),xticks=range(1,m),xticklabels=h[2:],yticks=range(1,N+1),yticklabels=[f'Fold {i:g}' for i in D[:,0]])
b.tick_params(length=0,pad=5)
for i in range(N):
    for j,v in enumerate(diff[i]):
        c=tint(P[int(v<0)],.96-.61*abs(v)/lim)
        b.add_patch(Rectangle((j+.501,i+.501),.998,.998,fc=c,ec='white',lw=1.6))
        centerLabel(b,j+1,i+1,f'{v:+.3f}',9.25)
panelName(a,'Paired folds and model means')
panelName(b,'Difference from '+h[1]);a.set_ylabel(yl);a.set_xlabel(xl);b.set_xlabel('Fold score difference')
%%
Y=D(:,2:end);[N,m]=size(Y);delta=Y(:,2:end)-Y(:,1);lim=max(max(abs(delta(:))),1e-9);
a.Position=[.091 .155 .393 .72];b=axes('Parent',f,'Position',[.624 .155 .339 .72]);hold(b,'on');
set(a,'XLim',[.68 m+.32],'YLim',spanPad(Y,.08),'XTick',1:m,'XTickLabel',h(2:end),'TickLabelInterpreter','none');
plot(a,1:m,Y','-o','Color',tint(P(1,:),.62),'LineWidth',1.12,'MarkerSize',3.9,'MarkerEdgeColor',tint(P(1,:),.27),'MarkerFaceColor','w');
plot(a,1:m,mean(Y,1),'-d','Color',P(2,:),'LineWidth',2.4,'MarkerSize',6.6,'MarkerEdgeColor',tint(P(2,:),-.12),'MarkerFaceColor',P(2,:));
set(b,'XLim',[.5 m-.5],'YLim',[.5 N+.5],'YDir','reverse','XTick',1:m-1,'XTickLabel',h(3:end),'YTick',1:N,'YTickLabel',compose('Fold %g',D(:,1)),'TickLabelInterpreter','none','TickLength',[0 0]);
for i=1:N
    for j=1:m-1
        v=delta(i,j);c=tint(P(1+(v<0),:),.96-.61*abs(v)/lim);
        rectangle(b,'Position',[j-.499 i-.499 .998 .998],'FaceColor',c,'EdgeColor','w','LineWidth',1.6);
        centerLabel(b,j,i,sprintf('%+.3f',v),9.25);
    end
end
panelName(a,'Paired folds and model means');panelName(b,['Difference from ' h{2}]);ylabel(a,yl);xlabel(a,xl);xlabel(b,'Fold score difference');
