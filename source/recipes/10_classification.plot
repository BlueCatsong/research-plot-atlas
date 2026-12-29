@@ roc pr det roc_zoom pr_iso calibration reliability_hist lift_gain threshold_sweep
y=D[:,0];scores=D[:,1:]
if KEY=='roc_zoom':
    # 使用独立放大窗，横坐标只显示低误报段。
    region=o['zoom'] if o['zoom'] is not None else [0,.12,.22,1]
    a.set_position([.099,.161,.474,.652]);b=f.add_axes([.69,.209,.273,.52])
    b.set(xlim=region[:2],ylim=region[2:]);b.set_title('Low FPR')
    b.xaxis.set_major_locator(MaxNLocator(3));b.yaxis.tick_right()
    a.add_patch(Rectangle((region[0],region[2]),region[1]-region[0],region[3]-region[2],edgecolor=P[0],fc=(*P[0],.055),ls='--',lw=1.25))
    for j,v in enumerate(region[2:]):
        f.add_artist(ConnectionPatch((region[1],v),(0,j),'data','axes fraction',axesA=a,axesB=b,color=grey,lw=.75,ls='--',alpha=.68))
    for sp in b.spines.values():sp.set_visible(True)
if KEY=='lift_gain':
    a,b=panel(f,1,2);f.subplots_adjust(left=.087,top=.8,wspace=.35,right=.971)
    a.plot([0,1],[0,1],ls='--',color=grey,lw=1.1);b.axhline(1,lw=1.1,c=grey,ls='--')
    axes_label(a,'Fraction reviewed','Fraction captured','a)  Cumulative gain');axes_label(b,'Fraction reviewed','Lift','b)  Lift')
if KEY=='threshold_sweep':
    q=np.linspace(.01,.99,121);pred=scores[:,[-1]]>=q
    tp=(pred*y[:,None]).sum(0);precision=tp/np.maximum(pred.sum(0),1);recall=tp/y.sum();F=2*tp/(pred.sum(0)+y.sum())
    for i,(z,lab) in enumerate(zip([precision,recall,F],['Precision','Recall','F1'])):trace(a,q,z,i,lab,False)
    j=F.argmax();a.scatter(q[j],F[j],s=52,c=[P[2]],ec='white',zorder=4)
    a.axvline(q[j],ls=':',c=grey,lw=1.3,label=f'Best at {q[j]:.2f}');axes_label(a,'Threshold','Score')
elif KEY in ('calibration','reliability_hist'):
    if KEY=='reliability_hist':
        a,b=panel(f,2,1,sharex=True,gridspec_kw={'height_ratios':[2.4,1]})
        f.subplots_adjust(hspace=.18,top=.855,bottom=.165)
    a.plot([0,1],[0,1],c=grey,lw=1.2,ls='--')
    for i,sc in enumerate(scores.T):
        u,v,cnt=reliability(y,sc)
        trace(a,u,v,i,h[i+1],True,markevery=1)
        if KEY=='reliability_hist':b.bar(np.arange(.05,1,.1)+(i-1)*.027,cnt,width=.026,color=P[i])
    if KEY=='reliability_hist':axes_label(b,xl,'Count');axes_label(a,None,yl)
    else:axes_label(a,xl,yl)
else:
    if KEY in ('roc','roc_zoom'):a.plot([0,1],[0,1],c=grey,ls=':',lw=1.13)
    if KEY in ('pr','pr_iso'):a.axhline(np.mean(y),c=grey,ls=':',lw=1.13)
    if KEY=='pr_iso':
        for level in [.25,.50,.75]:
            u=np.linspace(level/(2-level),1,150);v=level*u/(2*u-level)
            a.plot(u,v,c=tint(grey,.38),lw=1,ls='--')
            a.text(.985,v[-1]+.014,f'F1 {level:.2f}',color=grey,ha='right',fontsize=8.6)
    for i,sc in enumerate(scores.T):
        fp,tp,pr,auc,ap=rates(y,sc)
        label=h[i+1]
        if KEY in ('roc','roc_zoom'):
            trace(a,fp,tp,i,f'{label}  {auc:.3f}',False)
            if KEY=='roc_zoom':trace(b,fp,tp,i,None,False,lw=1.25)
            axes_label(a,'False positive rate','True positive rate')
        elif KEY in ('pr','pr_iso'):
            trace(a,tp,pr,i,f'{label}  {ap:.3f}',False,drawstyle='steps-pre')
            if KEY=='pr_iso':
                j=np.argmax(2*tp*pr/np.maximum(tp+pr,1e-9));a.scatter(tp[j],pr[j],s=55,ec='white',fc=[P[i]],zorder=5)
            axes_label(a,'Recall','Precision')
        elif KEY=='det':
            trace(a,fp,1-tp,i,label,False);axes_label(a,'False positive rate','False negative rate')
        elif KEY=='lift_gain':
            frac=np.arange(1,len(sc)+1)/len(sc)
            gain=np.cumsum(y[np.argsort(-sc)])/y.sum()
            trace(a,frac,gain,i,label,False);trace(b,frac,gain/frac,i,None,False)
if KEY!='lift_gain':
    a.set(xlim=(-.01,1.01),ylim=(-.015,1.04))
if KEY=='roc_zoom':legend(a,3,loc='lower left',bbox_to_anchor=(-.1,1.05),title='Area under ROC')
elif KEY in ('roc','pr','pr_iso'):legend(a,3,title='AUC' if KEY=='roc' else 'Average precision')
elif KEY=='lift_gain':f.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.986),ncol=3)
else:legend(a)
%%
y=D(:,1);scores=D(:,2:end);m=size(scores,2);
L=gobjects(1,m);names=h(2:end);
if strcmp(key,'roc_zoom')
    reg=o.zoom;if isempty(reg),reg=[0 .12 .22 1];end
    a.Position=[.099 .161 .474 .652];b=axes('Parent',f,'Position',[.69 .209 .273 .52]);hold(b,'on');
    xlim(b,reg(1:2));ylim(b,reg(3:4));b.YAxisLocation='right';box(b,'on');title(b,'Low FPR');
    rectangle(a,'Position',[reg(1) reg(3) diff(reg(1:2)) diff(reg(3:4))],'EdgeColor',P(1,:),'LineStyle','--','LineWidth',1.25);
end
if strcmp(key,'lift_gain')
    aa=panels(f,1,2);a=aa(1);b=aa(2);plot(a,[0 1],[0 1],'--','Color',grey,'LineWidth',1.1);yline(b,1,'--','Color',grey);
    labelAxes(a,'Fraction reviewed','Fraction captured','a)  Cumulative gain');labelAxes(b,'Fraction reviewed','Lift','b)  Lift');
end
if strcmp(key,'threshold_sweep')
    q=linspace(.01,.99,121);pred=scores(:,end)>=q;tp=sum(pred.*y,1);precision=tp./max(1,sum(pred,1));recall=tp/sum(y);F=2*tp./(sum(pred,1)+sum(y));
    V=[precision;recall;F];names={'Precision','Recall','F1'};
    for i=1:3,L(i)=drawLine(a,q,V(i,:),i,names{i},false);end
    [~,j]=max(F);scatter(a,q(j),F(j),56,P(3,:),'filled','MarkerEdgeColor','w');
    L(4)=xline(a,q(j),':','Color',grey,'LineWidth',1.3);names{4}=sprintf('Best at %.2f',q(j));labelAxes(a,'Threshold','Score');
elseif ismember(key,{'calibration','reliability_hist'})
    if strcmp(key,'reliability_hist')
        a.Position=[.12 .462 .815 .384];b=axes('Parent',f,'Position',[.12 .146 .815 .19]);hold(b,'on');
    end
    plot(a,[0 1],[0 1],'--','Color',grey,'LineWidth',1.15);
    for i=1:m
        [u,v,cnt]=reliability(y,scores(:,i));L(i)=drawLine(a,u,v,i,names{i},true,'MarkerIndices',1:numel(u));
        if strcmp(key,'reliability_hist'),bar(b,(.05:.1:.95)+(i-2)*.027,cnt,.26,'FaceColor',P(i,:),'EdgeColor','none');end
    end
    if strcmp(key,'reliability_hist')
        labelAxes(b,xl,'Count');xlim(b,[-.01 1.01]);ylabel(a,yl);
    else
        labelAxes(a,xl,yl);
    end
else
    if ismember(key,{'roc','roc_zoom'}),plot(a,[0 1],[0 1],':','Color',grey,'LineWidth',1.1);end
    if ismember(key,{'pr','pr_iso'}),yline(a,mean(y),':','Color',grey);end
    if strcmp(key,'pr_iso')
        for level=[.25 .50 .75]
            u=linspace(level/(2-level),1,150);v=level*u./(2*u-level);
            plot(a,u,v,'--','Color',tint(grey,.38),'LineWidth',1);
            text(a,.985,v(end)+.028,sprintf('F1 %.2f',level),'HorizontalAlignment','right','Color',grey,'FontSize',8.6);
        end
    end
    for i=1:m
        sc=scores(:,i);[fp,tp,pr,auc,ap]=rates(y,sc);
        switch key
            case {'roc','roc_zoom'}
                names{i}=sprintf('%s  %.3f',names{i},auc);L(i)=drawLine(a,fp,tp,i,'',false);
                if strcmp(key,'roc_zoom'),drawLine(b,fp,tp,i,'',false,'LineWidth',1.25);end
                labelAxes(a,'False positive rate','True positive rate');
            case {'pr','pr_iso'}
                names{i}=sprintf('%s  %.3f',names{i},ap);
                [u,v]=stepCoords(flipud(tp),flipud(pr));L(i)=drawLine(a,u,v,i,'',false);
                if strcmp(key,'pr_iso')
                    [~,j]=max(2*tp.*pr./max(tp+pr,1e-9));scatter(a,tp(j),pr(j),56,P(i,:),'filled','MarkerEdgeColor','w');
                end
                labelAxes(a,'Recall','Precision');
            case 'det'
                L(i)=drawLine(a,fp,1-tp,i,'',false);labelAxes(a,'False positive rate','False negative rate');
            case 'lift_gain'
                frac=(1:numel(sc))'/numel(sc);[~,ix]=sort(sc,'descend');gain=cumsum(y(ix))/sum(y);
                L(i)=drawLine(a,frac,gain,i,'',false);drawLine(b,frac,gain./frac,i,'',false);
        end
    end
end
if ~strcmp(key,'lift_gain'),xlim(a,[-.01 1.01]);ylim(a,[-.015 1.04]);end
if strcmp(key,'roc_zoom')
    lg=topLegend(a,L,names,3);lg.Title.String='Area under ROC';lg.Position=[.20 .843 .60 .138];a.Position=[.099 .161 .474 .652];
    drawnow;mp=a.Position;dp=b.Position;xr=xlim(a);yr=ylim(a);
    for side=0:1
        xx=[mp(1)+mp(3)*(reg(2)-xr(1))/diff(xr) dp(1)];
        yy=[mp(2)+mp(4)*(reg(3+side)-yr(1))/diff(yr) dp(2)+side*dp(4)];
        annotation(f,'line',xx,yy,'Color',grey,'LineWidth',.75,'LineStyle','--');
    end
elseif ismember(key,{'pr','roc','pr_iso'})
    lg=topLegend(a,L,names,3);lg.Title.String='Average precision';
    if strcmp(key,'roc'),lg.Title.String='AUC';end
elseif strcmp(key,'lift_gain')
    lg=topLegend(a,L,names,3);lg.Layout.Tile='north';
else
    topLegend(a,L,names);
end
@@ confusion confusion_pair model_board
if KEY=='confusion':
    M=classTable(D[:,0],D[:,-1]>=.5,2)
    displayHeat(f,a,M,cm,'Count',[0,M.max()],'%.0f')
    tickText(a,['Negative','Positive']);tickText(a,['Negative','Positive'],True);axes_label(a,'Predicted','Actual')
elif KEY=='confusion_pair':
    aa=panel(f,1,3);f.subplots_adjust(wspace=.33,top=.80,left=.075,right=.975,bottom=.215)
    T=[]
    for j in [1,2]:
        M=classTable(D[:,0]-1,D[:,j]-1,4);T.append(100*M/np.maximum(M.sum(1,keepdims=True),1))
    T.append(T[1]-T[0]);mx=max(1,np.max(abs(T[2])))
    for j,(ax,z) in enumerate(zip(aa,T)):
        displayHeat(f,ax,z,cm if j<2 else div,'',[0,100] if j<2 else [-mx,mx],'%.0f' if j<2 else '%+.1f',False)
        ax.set_xticks(range(1,5));ax.set_yticks(range(1,5))
        axes_label(ax,'Predicted','Actual' if j==0 else None,['a)  A  /  row %','b)  B  /  row %','c)  B - A  /  pp'][j])
else:
    a,b,c,d=panel(f,2,2)
    f.subplots_adjust(top=.846,hspace=.72,wspace=.36,bottom=.095,left=.108)
    y=D[:,0]
    for i,sc in enumerate(D[:,1:].T):
        fp,tp,pr,auc,ap=rates(y,sc)
        trace(a,fp,tp,i,h[i+1],False);trace(b,tp,pr,i,None,False,drawstyle='steps-pre')
        u,v,cnt=reliability(y,sc);trace(c,u,v,i,None,True,markevery=1,ms=4.4)
    for ax in [a,b,c]:ax.set(xlim=(-.02,1.02),ylim=(-.04,1.04))
    for ax in (a,c):ax.plot([0,1],[0,1],ls='--',lw=.8,c=grey)
    b.axhline(y.mean(),ls='--',lw=.9,c=grey)
    axes_label(a,'FPR','TPR','a)  ROC');axes_label(b,'Recall','Precision','b)  Precision-recall')
    axes_label(c,'Predicted probability','Observed rate','c)  Calibration')
    M=classTable(y,D[:,-1]>=.5,2)
    displayHeat(f,d,M,cm,'',[0,M.max()],'%.0f',False);tickText(d,['0','1']);tickText(d,['0','1'],True)
    axes_label(d,'Predicted','Actual','d)  '+h[-1]+'  /  threshold 0.50')
    f.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,.992))
%%
if strcmp(key,'confusion')
    M=classTable(D(:,1),D(:,end)>=.5,2);
    displayHeat(a,M,cm,'Count',[0 max(M,[],'all')],'%.0f');
    tickText(a,{'Negative','Positive'});tickText(a,{'Negative','Positive'},true);labelAxes(a,'Predicted','Actual');
elseif strcmp(key,'confusion_pair')
    aa=panels(f,1,3);T=zeros(4,4,3);
    for j=1:2
        M=classTable(D(:,1)-1,D(:,j+1)-1,4);
        T(:,:,j)=100*M./max(sum(M,2),1);
    end
    T(:,:,3)=T(:,:,2)-T(:,:,1);mx=max(1,max(abs(T(:,:,3)),[],'all'));
    captions={'a)  A  /  row %','b)  B  /  row %','c)  B - A  /  pp'};
    for j=1:3
        ax=aa(j);
        if j<3,displayHeat(ax,T(:,:,j),cm,'',[0 100],'%.0f',false);
        else,displayHeat(ax,T(:,:,j),div,'',[-mx mx],'%+.1f',false);end
        xticks(ax,1:4);yticks(ax,1:4);labelAxes(ax,'Predicted','',captions{j});
    end
    ylabel(aa(1),'Actual');
else
    aa=panels(f,2,2);a=aa(1);b=aa(2);c=aa(3);d=aa(4);
    y=D(:,1);L=gobjects(1,size(D,2)-1);
    for i=1:numel(L)
        sc=D(:,i+1);[fp,tp,pr]=rates(y,sc);L(i)=drawLine(a,fp,tp,i,h{i+1},false);
        [u,v]=stepCoords(flipud(tp),flipud(pr));drawLine(b,u,v,i,'',false);
        [u,v]=reliability(y,sc);drawLine(c,u,v,i,'',true,'MarkerIndices',1:numel(u),'MarkerSize',4.5);
    end
    for ax=[a b c],xlim(ax,[-.02 1.02]);ylim(ax,[-.04 1.04]);end
    for ax=[a c],plot(ax,[0 1],[0 1],'--','Color',grey,'LineWidth',.8);end
    yline(b,mean(y),'--','Color',grey,'LineWidth',.9);
    labelAxes(a,'FPR','TPR','a)  ROC');labelAxes(b,'Recall','Precision','b)  Precision-recall');
    labelAxes(c,'Predicted probability','Observed rate','c)  Calibration');
    M=classTable(y,D(:,end)>=.5,2);displayHeat(d,M,cm,'',[0 max(M,[],'all')],'%.0f',false);
    tickText(d,{'0','1'});tickText(d,{'0','1'},true);labelAxes(d,'Predicted','Actual',['d)  ' h{end} '  /  threshold 0.50']);
    lg=topLegend(a,L,h(2:end),3);lg.Layout.Tile='north';
end
