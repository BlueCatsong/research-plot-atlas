@@ forest
n=len(h)
a.set_position([.066,.196,.346,.655]);b=f.add_axes([.526,.196,.435,.655])
a.set_xlim(spanPad(D));rowFrame(a,h,n)
for i,z in enumerate(D.T):
    a.scatter(z,i+1+swarm(z,.25),fc=tint(P[i],.55),ec=tint(P[i],-.09),lw=.49,s=13)
    a.plot(z.mean(),i+1,'D',mfc='white',mec='#131e2c',ms=6.9,mew=1.4,zorder=3)
ee=[welchCI(D[:,0],z)[:2] for z in D.T[1:]]
b.set_xlim(spanPad(np.r_[0,[d+w for d,w in ee],[d-w for d,w in ee]],.091))
rowFrame(b,[k+' vs '+h[0] for k in h[1:]],n-1)
b.axvline(0,ls='--',lw=1,c='#556574')
for i,(d,w) in enumerate(ee,1):
    horizontalCI(b,i-.112,d-w,d,d+w,P[i],'s',6.65)
    centerLabel(b,np.mean(b.get_xlim()),i+.216,f'{d:+.2f}    [{d-w:+.2f},  {d+w:+.2f}]',9.25)
panelName(a,'Samples and group means')
panelName(b,'Mean differences and 95% Welch CI')
a.set_xlabel(yl);b.set_xlabel(deltaUnit(yl))
%%
n=numel(h);a.Position=[.066 .196 .346 .655];b=axes('Parent',f,'Position',[.526 .196 .435 .655]);hold(b,'on');
xlim(a,spanPad(D));rowFrame(a,h,n);ee=zeros(n-1,2);labs=cell(1,n-1);
for i=1:n
    z=D(:,i);scatter(a,z,i+swarm(z,.25),13,'MarkerFaceColor',tint(P(i,:),.55),'MarkerEdgeColor',tint(P(i,:),-.09),'LineWidth',.49);
    plot(a,mean(z),i,'d','MarkerFaceColor','w','MarkerEdgeColor',[.074 .117 .17],'MarkerSize',6.9,'LineWidth',1.4);
    if i>1
        [ee(i-1,1),ee(i-1,2)]=welchCI(D(:,1),z);labs{i-1}=[h{i} ' vs ' h{1}];
    end
end
xlim(b,spanPad([0;ee(:,1)+ee(:,2);ee(:,1)-ee(:,2)],.091));rowFrame(b,labs,n-1);
plot(b,[0 0],[.5 n-.5],'--','LineWidth',1,'Color',[.33 .395 .455]);
for i=1:n-1
    d=ee(i,1);w=ee(i,2);
    horizontalCI(b,i-.112,d-w,d,d+w,P(i+1,:),'s',6.65);
    centerLabel(b,mean(xlim(b)),i+.216,sprintf('%+.2f    [%+.2f,  %+.2f]',d,d-w,d+w),9.25);
end
panelName(a,'Samples and group means');panelName(b,'Mean differences and 95% Welch CI');
xlabel(a,yl);xlabel(b,deltaUnit(yl));
@@ nested_intervals
n=len(h);b=rowPair(f,a,n,.074,.541,.047)
a.set_xlim(spanPad(D));rowFrame(a,h,n)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,z in enumerate(D.T):
    y=i+1;lo,q,med,v,hi=np.quantile(z,[.05,.25,.5,.75,.95]);c=P[i]
    a.plot([lo,hi],[y-.107]*2,lw=2,color=tint(c,.25))
    a.plot([q,v],[y-.107]*2,lw=8.25,color=c,solid_capstyle='butt')
    a.plot(med,y-.107,'o',mfc='white',mec=tint(c,-.25),ms=6.7,mew=1.46)
    a.scatter(z,y+.204+swarm(z,.104),fc=tint(c,.55),ec=tint(c,-.03),s=10,lw=.48)
    for j,value in enumerate([lo,q,med,v,hi]):centerLabel(b,.1+.2*j,y,f'{value:.2f}',9.38,'center',j==2)
for v in [.2,.4,.6,.8]:b.axvline(v,c='#c9d1dc',lw=.59)
panelName(a,'Median and central 50% and 90% intervals')
panelName(b,'P5       P25       P50       P75       P95')
a.set_xlabel(yl);b.set_xlabel('Sample percentiles')
%%
n=numel(h);b=rowPair(f,a,n,.074,.541,.047);xlim(a,spanPad(D));rowFrame(a,h,n);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    z=D(:,i);q=sampleQuant(z,[.05 .25 .5 .75 .95]);c=P(i,:);
    plot(a,q([1 5]),[i i]-.107,'LineWidth',2,'Color',tint(c,.25));
    plot(a,q([2 4]),[i i]-.107,'LineWidth',8.25,'Color',c);
    plot(a,q(3),i-.107,'o','MarkerFaceColor','w','MarkerEdgeColor',tint(c,-.25),'MarkerSize',6.7,'LineWidth',1.46);
    scatter(a,z,i+.204+swarm(z,.104),10,'MarkerFaceColor',tint(c,.55),'MarkerEdgeColor',tint(c,-.03),'LineWidth',.48);
    for j=1:5,centerLabel(b,.1+.2*(j-1),i,sprintf('%.2f',q(j)),9.38,'center',j==3);end
end
for v=[.2 .4 .6 .8],plot(b,[v v],[.5 n+.5],'Color',[201 209 220]/255,'LineWidth',.59);end
panelName(a,'Median and central 50% and 90% intervals');panelName(b,'P5       P25       P50       P75       P95');xlabel(a,yl);xlabel(b,'Sample percentiles');
@@ meta_forest
v,se=D.T;n=len(v)
if (se<=0).any():raise ValueError('SE must be positive')
weights=se**-2;avg=np.average(v,weights=weights);ci=1.96/np.sqrt(weights.sum())
w=weights/weights.sum()
b=rowPair(f,a,n+1,.1,.412,.043)
a.set_xlim(spanPad(np.r_[v-1.96*se,v+1.96*se,0,avg-ci,avg+ci],.078))
rowFrame(a,condNames(o['names'],n,'S')+['Pooled'],n+1)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n+1)
a.axvline(0,ls=':',lw=1.1,c='#637080');a.axvline(avg,c=P[1],ls='--',lw=1.15)
for i,(z,e) in enumerate(zip(np.r_[v,avg],np.r_[1.96*se,ci]),1):
    if i<=n:
        horizontalCI(a,i,z-e,z,z+e,P[0],'s',10.25*np.sqrt(w[i-1]/w.max()))
        b.barh(i,.171*w[i-1]/w.max(),height=.437,left=.665,color=tint(P[0],.43),ec=P[0],lw=.6)
        centerLabel(b,.929,i,f'{100*w[i-1]:.1f}%',9.1)
    else:
        a.fill([z-e,z,z+e,z],[i,i-.31,i,i+.31],fc=P[1],ec=P[1])
        centerLabel(b,.807,i,'100%',9.4,'center',True)
    centerLabel(b,.111,i,f'{z:.2f}',9.4,'center',True)
    centerLabel(b,.419,i,f'[{z-e:.2f},  {z+e:.2f}]',9.36,'center',i>n)
for x0 in [.205,.63]:b.axvline(x0,c='#bac6d1',lw=.65)
panelName(a,'Common-effect model')
panelName(b,'Effect           95% CI                   Weight')
a.set_xlabel(xl);b.set_xlabel('Inverse-variance weights')
%%
v=D(:,1);se=D(:,2);n=numel(v);
assert(all(se>0),'SE must be positive.');
weights=se.^(-2);w=weights/sum(weights);avg=sum(v.*w);ci=1.96/sqrt(sum(weights));
b=rowPair(f,a,n+1,.1,.412,.043);
xlim(a,spanPad([v-1.96*se;v+1.96*se;0;avg-ci;avg+ci],.078));
rowFrame(a,[condNames(o.names,n,'S') {'Pooled'}],n+1);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n+1);
plot(a,[0 0],[.5 n+1.5],':','LineWidth',1.1,'Color',[99 112 128]/255);
plot(a,[avg avg],[.5 n+1.5],'--','Color',P(2,:),'LineWidth',1.15);
for i=1:n+1
    if i<=n
        z=v(i);e=1.96*se(i);
        horizontalCI(a,i,z-e,z,z+e,P(1,:),'s',10.25*sqrt(w(i)/max(w)));
        patch(b,.665+[0 1 1 0]*.171*w(i)/max(w),i+[-1 -1 1 1]*.2185,tint(P(1,:),.43),'EdgeColor',P(1,:),'LineWidth',.6);
        centerLabel(b,.929,i,sprintf('%.1f%%',100*w(i)),9.1);
    else
        z=avg;e=ci;patch(a,[z-e z z+e z],[i i-.31 i i+.31],P(2,:),'EdgeColor',P(2,:));
        centerLabel(b,.807,i,'100%',9.4,'center',true);
    end
    centerLabel(b,.111,i,sprintf('%.2f',z),9.4,'center',true);
    centerLabel(b,.419,i,sprintf('[%.2f,  %.2f]',z-e,z+e),9.36,'center',i>n);
end
for x0=[.205 .63],plot(b,[x0 x0],[.5 n+1.5],'Color',[186 198 209]/255,'LineWidth',.65);end
panelName(a,'Common-effect model');panelName(b,'Effect           95% CI                   Weight');xlabel(a,xl);xlabel(b,'Inverse-variance weights');
@@ wilson_rate
success,total=D.T;n=len(total)
if np.any((success<0)|(total<=0)|(success>total)) or not np.all(np.floor(D)==D):raise ValueError('Invalid binomial counts')
p=success/total;z=stats.norm.ppf(.975)
den=1+z*z/total;center=(p+z*z/(2*total))/den;half=z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/den
b=rowPair(f,a,n,.072,.45,.047)
a.set_xlim(-.025,1.025);rowFrame(a,condNames(o['names'],n,'G'),n)
b.set(xlim=(0,1),xticks=[]);rowFrame(b,None,n)
for i,val in enumerate(p):
    y=i+1;lo=center[i]-half[i];hi=center[i]+half[i]
    horizontalCI(a,y,lo,val,hi,P[0],'o',6.9)
    centerLabel(b,.115,y,f'{success[i]:.0f}/{total[i]:.0f}',9.27)
    centerLabel(b,.319,y,f'{val:.1%}',9.65,'center',True)
    centerLabel(b,.697,y,f'[{lo:.1%},  {hi:.1%}]',9.34)
for x0 in [.218,.425]:b.axvline(x0,c='#bac6d1',lw=.65)
panelName(a,'Proportions and 95% Wilson CI')
panelName(b,'Count       Rate              95% CI')
a.set_xlabel('Success proportion');b.set_xlabel('Successes / trials')
%%
success=D(:,1);total=D(:,2);n=numel(total);
assert(all(success>=0 & total>0 & success<=total) && all(floor(D(:))==D(:)),'Invalid binomial counts.');
p=success./total;z=1.95996398454;
den=1+z*z./total;center=(p+z*z./(2*total))./den;
half=z*sqrt(p.*(1-p)./total+z*z./(4*total.^2))./den;
b=rowPair(f,a,n,.072,.45,.047);xlim(a,[-.025 1.025]);rowFrame(a,condNames(o.names,n,'G'),n);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    lo=center(i)-half(i);hi=center(i)+half(i);
    horizontalCI(a,i,lo,p(i),hi,P(1,:),'o',6.9);
    centerLabel(b,.115,i,sprintf('%.0f/%.0f',success(i),total(i)),9.27);
    centerLabel(b,.319,i,sprintf('%.1f%%',100*p(i)),9.65,'center',true);
    centerLabel(b,.697,i,sprintf('[%.1f%%,  %.1f%%]',lo*100,hi*100),9.34);
end
for x0=[.218 .425],plot(b,[x0 x0],[.5 n+.5],'Color',[186 198 209]/255,'LineWidth',.65);end
panelName(a,'Proportions and 95% Wilson CI');panelName(b,'Count       Rate              95% CI');
xlabel(a,'Success proportion');xlabel(b,'Successes / trials');
