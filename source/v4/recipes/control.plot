@@ sensitivity
labels=condNames(o['names'],len(D),'F') if o['names'] or len(D)!=5 or source is not None else ['Pressure','Temperature','Roughness','Gap','Load']
span=abs(D[:,1]-D[:,0]);idx=np.argsort(-span,kind='stable');n=len(D)
b=rowPair(f,a,n,.154,.484,.046)
a.set_xlim(spanPad(np.r_[D.ravel(),0],.228));rowFrame(a,[labels[j] for j in idx],n,False)
a.axvline(0,c='#172737',lw=1);b.set_xlim(0,max(span.max(),1e-8)*1.36);rowFrame(b,None,n)
for i,j in enumerate(idx,1):
    handles=[]
    for k,v in enumerate(D[j]):
        ypos=i+(k-.5)*.271
        handles.append(a.barh(ypos,v,height=.269,fc=tint(P[k],.19),ec=P[k],lw=.61))
        centerLabel(a,v+(.017 if v>=0 else -.017)*np.ptp(a.get_xlim()),ypos,f'{v:+.1f}',8.85,'left' if v>=0 else 'right')
    b.plot([0,span[j]],[i]*2,lw=2.73,color=tint(P[0],.39))
    b.plot(span[j],i,'o',mfc=P[0],mec='white',ms=7)
    centerLabel(b,span[j]+.066*max(span),i,f'{span[j]:.1f}',9.5,'left',True)
doubleLegend(a,handles,h,2)
a.set_xlabel(xl);b.set_xlabel('Span (percentage points)',fontsize=9.6);panelName(b,'Absolute span')
%%
labels=condNames(o.names,size(D,1),'F');
if isempty(o.names) && size(D,1)==5 && isempty(source),labels={'Pressure','Temperature','Roughness','Gap','Load'};end
span=abs(D(:,2)-D(:,1));[~,idx]=sort(span,'descend');n=size(D,1);
b=rowPair(f,a,n,.154,.484,.046);
xlim(a,spanPad([D(:);0],.228));rowFrame(a,labels(idx),n,false);
plot(a,[0 0],[.5 n+.5],'Color',[23 39 55]/255,'LineWidth',1);
xlim(b,[0 max(max(span),1e-8)*1.36]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);handles=gobjects(1,2);
    for k=1:2
        v=D(j,k);ypos=i+(k-1.5)*.271;
        handles(k)=patch(a,[0 v v 0],ypos+[-1 -1 1 1]*.1345,tint(P(k,:),.19),'EdgeColor',P(k,:),'LineWidth',.61);
        sg=1;ha='left';if v<0,sg=-1;ha='right';end
        centerLabel(a,v+sg*.017*diff(xlim(a)),ypos,sprintf('%+.1f',v),8.85,ha);
    end
    plot(b,[0 span(j)],[i i],'LineWidth',2.73,'Color',tint(P(1,:),.39));
    plot(b,span(j),i,'o','MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','MarkerSize',7);
    centerLabel(b,span(j)+.066*max(span),i,sprintf('%.1f',span(j)),9.5,'left',true);
end
doubleLegend(a,handles,h,2);xlabel(a,xl);xlabel(b,'Span (percentage points)','FontSize',9.6);panelName(b,'Absolute span');
@@ root_locus
from itertools import permutations
if D.shape!=(1,3) or D.min()<=0:raise ValueError("Use positive cubic, quadratic and linear coefficients")
crit=D[0,1]*D[0,2]/D[0,0];kk=np.unique(np.r_[np.linspace(0,max(35,crit*1.16),501),crit])
roots=np.array([np.roots(np.r_[D[0],v]) for v in kk],dtype=complex)
for j in range(1,len(kk)):
    perm=min(permutations(range(3)),key=lambda p:np.sum(abs(roots[j,list(p)]-roots[j-1])**2))
    roots[j]=roots[j,list(perm)]
a.set_position([.087,.164,.39,.709]);b=f.add_axes([.595,.164,.371,.709])
a.set_xlim(spanPad(roots.real,.08))
a.axvspan(a.get_xlim()[0],0,fc='#eef4f8',lw=0)
a.axvline(0,c='#616e7b',lw=.8);a.axhline(0,c='#616e7b',lw=.8)
for i,z in enumerate(roots.T):
    a.plot(z.real,z.imag,c=P[i],lw=2.05)
    a.plot(z[0].real,z[0].imag,'x',ms=7.5,mew=1.7,c=P[i])
    a.plot(z[-1].real,z[-1].imag,'o',ms=6.2,mec=P[i],mfc='white',mew=1.27)
absc=roots.real.max(1)
b.fill_between(kk,absc,0,where=absc<=0,fc=tint(P[0],.71),interpolate=True)
b.fill_between(kk,absc,0,where=absc>=0,fc=tint(P[1],.72),interpolate=True)
b.plot(kk,absc,c='#2e3b47',lw=1.46)
b.axhline(0,c='k',lw=.8);b.axvline(crit,c=P[1],lw=1.31,ls='--')
b.plot(crit,0,'D',mec=P[1],mfc='white',ms=7.1)
b.set_xlim(0,kk.max())
axes_label(a,xl,yl);axes_label(b,'Gain K','Maximum pole real part')
panelName(a,'Pole trajectories   /   crosses at K = 0')
panelName(b,f'Critical gain   {crit:.3g}')
%%
assert(isequal(size(D),[1 3]) && min(D)>0,'Use positive cubic, quadratic and linear coefficients.');
crit=D(2)*D(3)/D(1);kk=unique([linspace(0,max(35,crit*1.16),501) crit]);
R=complex(zeros(numel(kk),3));pp=perms(1:3);
for j=1:numel(kk)
    rr=roots([D kk(j)]);R(j,:)=rr.';
    if j>1
        cand=rr(pp);[~,idx]=min(sum(abs(cand-R(j-1,:)).^2,2));R(j,:)=cand(idx,:);
    end
end
a.Position=[.087 .164 .39 .709];b=axes('Parent',f,'Position',[.595 .164 .371 .709]);hold(b,'on');
xx=spanPad(real(R),.08);yy=spanPad(imag(R),.08);xlim(a,xx);ylim(a,yy);
patch(a,[xx(1) 0 0 xx(1)],yy([1 1 2 2]),[238 244 248]/255,'EdgeColor','none');
plot(a,[0 0],yy,'Color',[.38 .43 .48],'LineWidth',.8);plot(a,xx,[0 0],'Color',[.38 .43 .48],'LineWidth',.8);
for i=1:3
    z=R(:,i);plot(a,real(z),imag(z),'Color',P(i,:),'LineWidth',2.05);
    plot(a,real(z(1)),imag(z(1)),'x','MarkerSize',7.5,'LineWidth',1.7,'Color',P(i,:));
    plot(a,real(z(end)),imag(z(end)),'o','MarkerSize',6.2,'MarkerEdgeColor',P(i,:),'MarkerFaceColor','w','LineWidth',1.27);
end
absc=max(real(R),[],2)';
for i=1:2
    sel=kk<=crit;if i==2,sel=kk>=crit;end
    xv=kk(sel);yv=absc(sel);patch(b,[xv fliplr(xv)],[yv zeros(size(xv))],tint(P(i,:),.71),'EdgeColor','none');
end
plot(b,kk,absc,'Color',[.18 .23 .28],'LineWidth',1.46);
plot(b,[0 max(kk)],[0 0],'k-','LineWidth',.8);xlim(b,[0 max(kk)]);ylim(b,spanPad(absc));
plot(b,[crit crit],ylim(b),'--','Color',P(2,:),'LineWidth',1.31);plot(b,crit,0,'d','MarkerEdgeColor',P(2,:),'MarkerFaceColor','w','MarkerSize',7.1);
labelAxes(a,xl,yl);labelAxes(b,'Gain K','Maximum pole real part');
panelName(a,'Pole trajectories   /   crosses at K = 0');panelName(b,sprintf('Critical gain   %.3g',crit));
@@ campbell
rpm=D[:,0]
if np.min(np.diff(rpm))<=0:raise ValueError('Use increasing speeds')
a.set_position([.092,.162,.486,.674]);b=f.add_axes([.692,.162,.282,.674])
handles=[];hits=[]
for j in [1,2,3]:
    order=rpm*j/60;a.plot(rpm,order,color='#758697',lw=1.12,ls=['--',':','-.'][j-1])
    a.text(1.014,order[-1],f'{j}×',transform=a.get_yaxis_transform(),va='center',ha='left',fontsize=9.5)
    for i,v in enumerate(D[:,1:].T):
        diff=v-order
        ids=np.flatnonzero((diff[:-1]*diff[1:]<0)|(diff[:-1]==0))
        for k in ids:
            speed=rpm[k] if diff[k]==0 else rpm[k]-diff[k]*(rpm[k+1]-rpm[k])/(diff[k+1]-diff[k])
            hits.append((i,j,speed))
        if diff[-1]==0:hits.append((i,j,rpm[-1]))
for i,v in enumerate(D[:,1:].T):handles.append(trace(a,rpm,v,i,h[i+1],False,lw=2,ls='-'))
for i,j,u in hits:a.plot(u,u*j/60,'o',mfc='white',mec=P[i],ms=6.77,mew=1.48,zorder=4)
a.set(xlim=(rpm[0],rpm[-1]),ylim=(0,1.054*max(D[:,1:].max(),rpm[-1]*3/60)))
doubleLegend(a,handles,h[1:])
axes_label(a,xl,yl);hits.sort()
b.set(xlim=(0,1),xticks=[])
rowFrame(b,None,max(1,len(hits)))
if not hits:centerLabel(b,.5,1,'No crossing')
for k,(i,j,v) in enumerate(hits,1):
    b.plot(.083,k,'o',mfc=P[i],mec=P[i],ms=6.04)
    centerLabel(b,.274,k,h[i+1],9.48)
    centerLabel(b,.534,k,f'{j}×',9.65)
    centerLabel(b,.81,k,f'{v:.0f}',9.9,'center',True)
panelName(b,'Interpolated crossings');b.set_xlabel('Mode   /   order   /   rpm',fontsize=10)
%%
rpm=D(:,1);assert(all(diff(rpm)>0),'Use increasing speeds.');
a.Position=[.092 .162 .486 .674];b=axes('Parent',f,'Position',[.692 .162 .282 .674]);hold(b,'on');
handles=gobjects(1,size(D,2)-1);hits=zeros(0,3);ls={'--',':','-.'};
for j=1:3
    ord=rpm*j/60;plot(a,rpm,ord,'Color',[117 134 151]/255,'LineWidth',1.12,'LineStyle',ls{j});
    centerLabel(a,rpm(end)+.014*(rpm(end)-rpm(1)),ord(end),sprintf('%d×',j),9.5,'left');
    for i=1:size(D,2)-1
        res=D(:,i+1)-ord;ids=find(res(1:end-1).*res(2:end)<0 | res(1:end-1)==0);
        for k=reshape(ids,1,[])
            v=rpm(k);if res(k)~=0,v=v-res(k)*(rpm(k+1)-rpm(k))/(res(k+1)-res(k));end
            hits=[hits;i j v];
        end
        if res(end)==0,hits=[hits;i j rpm(end)];end
    end
end
for i=1:size(D,2)-1,handles(i)=drawLine(a,rpm,D(:,i+1),i,h{i+1},false,'LineWidth',2,'LineStyle','-');end
for k=1:size(hits,1)
    i=hits(k,1);j=hits(k,2);u=hits(k,3);plot(a,u,u*j/60,'o','MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'MarkerSize',6.77,'LineWidth',1.48);
end
xlim(a,[rpm(1) rpm(end)]);ylim(a,[0 1.054*max(max(D(:,2:end),[],'all'),rpm(end)*3/60)]);
doubleLegend(a,handles,h(2:end));labelAxes(a,xl,yl);hits=sortrows(hits);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},max(1,size(hits,1)));
if isempty(hits),centerLabel(b,.5,1,'No crossing');end
for k=1:size(hits,1)
    i=hits(k,1);j=hits(k,2);v=hits(k,3);plot(b,.083,k,'o','MarkerFaceColor',P(i,:),'MarkerEdgeColor',P(i,:),'MarkerSize',6.04);
    centerLabel(b,.274,k,h{i+1},9.48);centerLabel(b,.534,k,sprintf('%d×',j),9.65);centerLabel(b,.81,k,sprintf('%.0f',v),9.9,'center',true);
end
panelName(b,'Interpolated crossings');xlabel(b,'Mode   /   order   /   rpm','FontSize',10);
