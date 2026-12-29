@@ psd
if len(D)<256 or D.shape[1]!=3:raise ValueError('Use time, input and output with at least 256 uniform samples')
fs=signalTime(D[:,0])
freq,p1=psdCurve(D[:,1],fs);_,p2=psdCurve(D[:,2],fs)
if min(max(p1),max(p2))<=0:raise ValueError('Both channels should have nonzero power')
idx=1+np.argmax(p1[1:]);peak=freq[idx]
lo=max(0,idx-6);hi=min(len(freq)-1,idx+6);use=slice(lo,hi+1)
a.set_position([.104,.16,.405,.664]);b=f.add_axes([.619,.16,.35,.664])
a.axvspan(freq[lo],freq[hi],fc=tint(P[0],.86),zorder=-1)
handles=[]
for i,v in enumerate([p1,p2]):
    handles.append(a.semilogy(freq,np.maximum(v,max(v)*1e-12),color=P[i],ls=['-','--'][i],lw=1.45)[0])
    b.plot(freq[use],v[use],color=P[i],ls=['-','--'][i],marker='os'[i],ms=5.35,mec=P[i],mfc='white',mew=1.3,lw=1.74)
a.set_xlim(0,freq[-1]);b.set_xlim(spanPad(freq[use],.035));b.set_ylim(0,1.132*max(max(p1[use]),max(p2[use])))
axes_label(a,'Frequency (Hz)','PSD (a.u.²/Hz)');axes_label(b,'Frequency (Hz)','PSD (a.u.²/Hz)')
panelName(a,'Welch spectrum   /   log scale');panelName(b,f'Input peak   /   {peak:.2f} Hz')
f.legend(handles,h[1:3],ncol=2,loc='upper center',bbox_to_anchor=(.535,1.01),fontsize=10)
%%
assert(size(D,1)>=256 && size(D,2)==3,'Use time, input and output with at least 256 uniform samples.');
fs=signalTime(D(:,1));[freq,p1]=psdCurve(D(:,2),fs);[~,p2]=psdCurve(D(:,3),fs);
assert(min(max(p1),max(p2))>0,'Both channels should have nonzero power.');
[~,idx]=max(p1(2:end));idx=idx+1;peak=freq(idx);
lo=max(1,idx-6);hi=min(numel(freq),idx+6);use=lo:hi;
a.Position=[.104 .16 .405 .664];b=axes('Parent',f,'Position',[.619 .16 .35 .664]);hold(b,'on');
a.YScale='log';Y=[p1(:) p2(:)];safe=max(Y,max(Y)*1e-12);
bounds=10.^[floor(log10(min(safe(:)))) ceil(log10(max(safe(:))))];ylim(a,bounds);xlim(a,[0 freq(end)]);
patch(a,freq([lo hi hi lo]),bounds([1 1 2 2]),tint(P(1,:),.86),'EdgeColor','none');
handles=gobjects(1,2);styles={'-','--'};mk={'o','s'};
for i=1:2
    handles(i)=plot(a,freq,safe(:,i),'LineStyle',styles{i},'Color',P(i,:),'LineWidth',1.45);
    plot(b,freq(use),Y(use,i),'LineStyle',styles{i},'Color',P(i,:),'Marker',mk{i},'MarkerSize',5.35,'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'LineWidth',1.58);
end
xlim(b,spanPad(freq(use),.035));ylim(b,[0 1.132*max(Y(use,:),[],'all')]);
labelAxes(a,'Frequency (Hz)','PSD (a.u.²/Hz)');labelAxes(b,'Frequency (Hz)','PSD (a.u.²/Hz)');
panelName(a,'Welch spectrum   /   log scale');panelName(b,sprintf('Input peak   /   %.2f Hz',peak));
lg=doubleLegend(a,handles,h(2:3),2);lg.Units='normalized';pos=lg.Position;lg.Position=[.535-pos(3)/2 .925 pos(3:4)];
@@ nyquist
if np.any(D<=0):raise ValueError('Use positive parameters')
om=np.geomspace(.08,140,660);handles=[]
a.set_position([.092,.159,.324,.663]);b=f.add_axes([.538,.159,.423,.663])
a.axhline(0,c='#838e9d',lw=.7);a.axvline(0,c='#838e9d',lw=.7)
a.plot(-1,0,marker='x',ms=9,mew=1.7,color='black')
labels=[]
for i,(z,w) in enumerate(D):
    H=w**2/(w**2-om**2+2j*z*w*om);d=abs(1+H);j=np.argmin(d)
    handles.append(trace(a,H.real,H.imag,i,None,False,lw=1.7))
    trace(a,H.real,-H.imag,i,None,False,lw=1.25)
    trace(b,om,d,i,None,False,lw=1.75)
    labels.append(f'ζ = {z:.2f}   /   min {d[j]:.3f}')
    a.plot([-1,H.real[j]],[0,H.imag[j]],ls=':',c=P[i],lw=1.1)
    a.plot(H.real[j],H.imag[j],marker='os^d'[i%4],mfc='white',mec=P[i],ms=5.7,mew=1.42)
    b.plot(om[j],d[j],marker='os^d'[i%4],mfc='white',mec=P[i],ms=5.7,mew=1.42)
a.set_aspect('equal',adjustable='box')
b.set_xscale('log');b.set_xlim(om[0],om[-1]);b.set_ylim(bottom=0)
axes_label(a,'Real part','Imaginary part');axes_label(b,'Angular frequency (rad/s)','|1 + H|')
panelName(a,'Nyquist response');panelName(b,'Distance to (−1, 0)')
f.legend(handles,labels,ncol=len(handles),loc='upper center',bbox_to_anchor=(.525,1.01),fontsize=9.75)
%%
assert(all(D>0,'all'),'Use positive parameters.');
om=logspace(log10(.08),log10(140),660);handles=gobjects(1,size(D,1));labels=cell(1,numel(handles));
a.Position=[.092 .159 .324 .663];b=axes('Parent',f,'Position',[.538 .159 .423 .663]);hold(b,'on');
plot(a,-1,0,'kx','MarkerSize',9,'LineWidth',1.7);mk='os^d';ext=-1;fy=0;dd=0;
for i=1:size(D,1)
    z=D(i,1);w=D(i,2);H=w^2./(w^2-om.^2+2i*z*w*om);d=abs(1+H);[~,j]=min(d);
    labels{i}=sprintf('ζ = %.2f   /   min %.3f',z,d(j));ext=[ext real(H)];fy=max(fy,max(abs(imag(H))));dd=max(dd,max(d));
    handles(i)=drawLine(a,real(H),imag(H),i,labels{i},false,'LineWidth',1.7);
    drawLine(a,real(H),-imag(H),i,'',false,'LineWidth',1.25);
    drawLine(b,om,d,i,'',false,'LineWidth',1.75);
    plot(a,[-1 real(H(j))],[0 imag(H(j))],':','Color',P(i,:),'LineWidth',1.1);
    plot(a,real(H(j)),imag(H(j)),mk(1+mod(i-1,4)),'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'MarkerSize',5.7,'LineWidth',1.42);
    plot(b,om(j),d(j),mk(1+mod(i-1,4)),'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'MarkerSize',5.7,'LineWidth',1.42);
end
xlim(a,spanPad(ext,.08));ylim(a,[-1 1]*fy*1.06);daspect(a,[1 1 1]);
xline(a,0,'Color',[.52 .55 .61],'LineWidth',.7);yline(a,0,'Color',[.52 .55 .61],'LineWidth',.7);
b.XScale='log';xlim(b,[om(1) om(end)]);ylim(b,[0 dd*1.08]);
labelAxes(a,'Real part','Imaginary part');labelAxes(b,'Angular frequency (rad/s)','|1 + H|');
panelName(a,'Nyquist response');panelName(b,'Distance to (−1, 0)');
lg=doubleLegend(a,handles,labels,numel(handles));lg.Units='normalized';lg.FontSize=9.75;pos=lg.Position;lg.Position=[.525-pos(3)/2 .927 pos(3:4)];
@@ step_specs
z,w=D[0]
if not 0<z<1 or w<=0:raise ValueError('Use a positive frequency and damping between 0 and 1')
time=np.linspace(0,8/(z*w),3601);v=response2(time,z,w)
i=v.argmax();j=np.flatnonzero(abs(v-1)>.02)[-1]+1
lo=max(0,j-545);hi=min(len(time)-1,j+545);sl=slice(lo,hi+1)
a.set_position([.099,.164,.393,.67]);b=f.add_axes([.613,.164,.352,.67])
span=max(.023,max(abs(v[sl]-1)))*1.09
for ax in (a,b):
    ax.axhspan(.98,1.02,fc=tint(P[2],.71),ec='none',zorder=-3)
    ax.axhline(1,c='#405367',lw=.85,ls='--')
    ax.axvline(time[j],c=P[1],ls=':',lw=1.57)
    ax.plot(time,v,c=P[0],lw=1.91)
    axes_label(ax,'Time (s)','Response')
a.plot(time[i],v[i],'o',mfc=P[1],mec='white',ms=7)
a.axvspan(time[lo],time[hi],fc=tint(P[0],.884),zorder=-4)
a.set(xlim=(0,time[-1]),ylim=(0,v[i]*1.12));b.set(xlim=(time[lo],time[hi]),ylim=(1-span,1+span))
b.plot(time[j],v[j],'D',mfc=P[1],mec='white',ms=7)
panelName(a,f'Overshoot   {100*(v[i]-1):.1f}%   at   {time[i]:.2f} s')
panelName(b,f'Settling time   {time[j]:.2f} s')
f.legend([a.patches[0],a.lines[1]],['±2% of final value','First sustained entry'],loc='upper center',bbox_to_anchor=(.53,1.016),ncol=2,fontsize=9.9)
%%
z=D(1,1);w=D(1,2);time=linspace(0,8/(z*w),3601);v=response2(time,z,w,false);
[~,i]=max(v);j=find(abs(v-1)>.02,1,'last')+1;
lo=max(1,j-545);hi=min(numel(time),j+545);
a.Position=[.099 .164 .393 .67];b=axes('Parent',f,'Position',[.613 .164 .352 .67]);hold(b,'on');
amp=max(.023,max(abs(v(lo:hi)-1)))*1.09;
xlim(a,[0 time(end)]);ylim(a,[0 v(i)*1.12]);xlim(b,time([lo hi]));ylim(b,1+[-amp amp]);
l=ylim(a);patch(a,time([lo hi hi lo]),l([1 1 2 2]),tint(P(1,:),.884),'EdgeColor','none');
for ax=[a b]
    lim=xlim(ax);p=patch(ax,lim([1 2 2 1]),[.98 .98 1.02 1.02],tint(P(3,:),.71),'EdgeColor','none');
    plot(ax,lim,[1 1],'--','Color',[.25 .33 .4],'LineWidth',.85);
    u=plot(ax,[time(j) time(j)],ylim(ax),':','Color',P(2,:),'LineWidth',1.57);
    plot(ax,time,v,'Color',P(1,:),'LineWidth',1.91);labelAxes(ax,'Time (s)','Response');
    if ax==a,handles=[p u];end
end
plot(a,time(i),v(i),'o','MarkerFaceColor',P(2,:),'MarkerEdgeColor','w','MarkerSize',7);
plot(b,time(j),v(j),'d','MarkerFaceColor',P(2,:),'MarkerEdgeColor','w','MarkerSize',7);
panelName(a,sprintf('Overshoot   %.1f%%   at   %.2f s',100*(v(i)-1),time(i)));
panelName(b,sprintf('Settling time   %.2f s',time(j)));
lg=doubleLegend(a,handles,{'±2% of final value','First sustained entry'},2);lg.Units='normalized';pos=lg.Position;lg.Position=[.53-pos(3)/2 .926 pos(3:4)];
