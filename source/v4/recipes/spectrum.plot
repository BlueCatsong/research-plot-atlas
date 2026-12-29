@@ fft
t=D[:,0];n=len(t);dt=np.mean(np.diff(t))
if n<8 or dt<=0 or not np.allclose(np.diff(t),dt,rtol=1e-4):raise ValueError("Use at least 8 equally spaced time points")
freq=np.fft.rfftfreq(n,dt)
amp=abs(np.fft.rfft(D[:,1]))/n
amp[1:(-1 if n%2==0 else None)]*=2
main=1+np.argmax(amp[1:]);peak=freq[main];height=amp[main]
a.set_position([.095,.57,.855,.312]);b=f.add_axes([.095,.15,.855,.31])
a.fill_between(freq,0,amp,color=tint(P[0],.54))
a.plot(freq,amp,color=P[0],lw=1.12)
a.plot(peak,height,'o',ms=6,mfc='white',mec=P[1],mew=1.4)
lo=max(0,freq[main]-freq[1]*8);hi=min(freq[-1],freq[main]+freq[1]*8)
a.axvspan(lo,hi,fc=tint(P[1],.84),ec='none',zorder=-1)
a.set(xlim=(0,freq[-1]),ylim=(0,max(amp.max()*1.12,1e-10)))
a.set_ylabel('Amplitude')
panelName(a,f'Single-sided spectrum   /   peak {peak:.2f} Hz   /   amplitude {height:.3g}')
b.semilogy(freq,np.where(amp>0,amp,np.nan),color=P[0],lw=1.12)
b.axvspan(lo,hi,fc=tint(P[1],.84),ec='none',zorder=-1)
b.set_xlim(0,freq[-1]);b.set_xlabel('Frequency (Hz)');b.set_ylabel('Amplitude (log)')
b.grid(axis='y',lw=.55)
x0=.617 if peak<freq[-1]*.52 else .19
c=f.add_axes([x0,.677,.252,.177]);sel=(freq>=lo)&(freq<=hi)
c.vlines(freq[sel],0,amp[sel],color=P[1],lw=1.1)
c.scatter(freq[sel],amp[sel],s=11,c=[P[1]],zorder=3)
c.set(xlim=spanPad(freq[sel]),xticks=[lo,peak,hi],ylim=(-.055*height,1.14*height),yticks=[0,height])
c.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.3g}'))
c.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.3g}'))
c.tick_params(labelsize=8.8)
%%
t=D(:,1);n=numel(t);dt=mean(diff(t));
assert(n>=8 && dt>0 && all(abs(diff(t)-dt)<dt*1e-4+1e-8),'Use at least 8 equally spaced time points.');
freq=(0:floor(n/2))'/(dt*n);amp=abs(fft(D(:,2)))/n;amp=amp(1:numel(freq));
last=numel(amp)-(mod(n,2)==0);amp(2:last)=2*amp(2:last);
[height,j]=max(amp(2:end));main=j+1;peak=freq(main);
a.Position=[.095 .57 .855 .312];b=axes('Parent',f,'Position',[.095 .15 .855 .31]);hold(b,'on');
lo=max(0,peak-freq(2)*8);hi=min(freq(end),peak+freq(2)*8);
lim=max(max(amp)*1.12,1e-10);xlim(a,[0 freq(end)]);ylim(a,[0 lim]);
patch(a,[lo hi hi lo],[0 0 lim lim],tint(P(2,:),.84),'EdgeColor','none');
patch(a,[freq;flipud(freq)],[amp;zeros(size(amp))],tint(P(1,:),.54),'EdgeColor','none');
plot(a,freq,amp,'Color',P(1,:),'LineWidth',1.12);
plot(a,peak,height,'o','MarkerSize',6,'MarkerFaceColor','w','MarkerEdgeColor',P(2,:),'LineWidth',1.4);
ylabel(a,'Amplitude');panelName(a,sprintf('Single-sided spectrum   /   peak %.2f Hz   /   amplitude %.3g',peak,height));
vals=amp;vals(vals<=0)=NaN;
set(b,'YScale','log','XLim',[0 freq(end)],'YGrid','on','GridColor',[.84 .88 .92]);
bb=[min(vals)*.6 max(vals)*1.38];ylim(b,bb);
patch(b,[lo hi hi lo],bb([1 1 2 2]),tint(P(2,:),.84),'EdgeColor','none');
plot(b,freq,vals,'Color',P(1,:),'LineWidth',1.12);xlabel(b,'Frequency (Hz)');ylabel(b,'Amplitude (log)');
x0=.617;if peak>=freq(end)*.52,x0=.19;end
c=axes('Parent',f,'Position',[x0 .677 .252 .177]);hold(c,'on');sel=freq>=lo & freq<=hi;
stem(c,freq(sel),amp(sel),'Color',P(2,:),'LineWidth',1.1,'MarkerSize',3.3,'MarkerFaceColor',P(2,:),'ShowBaseLine','off');
set(c,'XLim',spanPad(freq(sel)),'XTick',unique([lo peak hi]),'YLim',[-.055 1.14]*height,'YTick',[0 height],'FontSize',8.8);
yticklabels(c,compose('%.3g',[0 height]));xticklabels(c,compose('%.3g',xticks(c)));
@@ step_response impulse
imp=KEY=='impulse';target=0 if imp else 1
if np.any(D[:,0]<=0) or np.any(D[:,0]>=1) or np.any(D[:,1]<=0):raise ValueError('Use positive frequency and 0 < damping < 1')
rate=np.min(D[:,0]*D[:,1]);t=np.linspace(0,8/rate,1500)
Y=np.stack([response2(t,z,w,imp) for z,w in D])
a.set_position([.083,.161,.408,.652]);b=f.add_axes([.611,.161,.356,.652])
lo,hi=2.75/rate,6.5/rate;idx=(t>=lo)&(t<=hi)
a.axvspan(lo,hi,fc='#eaf0f6',ec='none')
handles=[];labels=[]
for i,v in enumerate(Y):
    handles.append(trace(a,t,v,i,None,False,lw=1.87))
    labels.append(f'Damping {D[i,0]:.2f}')
    trace(b,t[idx],v[idx]-target,i,None,False,lw=1.79)
    j=np.argmax(v)
    a.plot(t[j],v[j],marker='os^Dvp'[i%6],ms=5.75,mfc='white',mec=P[i],mew=1.36)
a.axhline(target,c='#657485',ls=':',lw=1.05);b.axhline(0,c='#657485',ls=':',lw=1.05)
a.set_xlim(0,t[-1]);b.set_xlim(lo,hi)
if not imp:b.axhspan(-.02,.02,color=tint(P[2],.76),lw=0,zorder=-2)
for ax in (a,b):ax.set_xlabel(xl)
a.set_ylabel(yl);b.set_ylabel('Response' if imp else 'Response minus 1',fontsize=10.1)
panelName(a,'Full response and peak values');panelName(b,'Late response' if imp else 'Detail and ±2% band')
f.legend(handles,labels,ncol=len(D),loc='upper center',bbox_to_anchor=(.527,1.003),fontsize=9.8)
%%
imp=strcmp(key,'impulse');target=1-double(imp);
assert(all(D(:,1)>0 & D(:,1)<1 & D(:,2)>0),'Use positive frequency and 0 < damping < 1.');
rate=min(D(:,1).*D(:,2));t=linspace(0,8/rate,1500);Y=zeros(size(D,1),numel(t));
for i=1:size(D,1),Y(i,:)=response2(t,D(i,1),D(i,2),imp);end
a.Position=[.083 .161 .408 .652];b=axes('Parent',f,'Position',[.611 .161 .356 .652]);hold(b,'on');
lo=2.75/rate;hi=6.5/rate;idx=t>=lo & t<=hi;lim=spanPad(Y);
xlim(a,[0 t(end)]);xlim(b,[lo hi]);ylim(a,lim);
patch(a,[lo hi hi lo],lim([1 1 2 2]),[234 240 246]/255,'EdgeColor','none');
if ~imp,patch(b,[lo hi hi lo],[-.02 -.02 .02 .02],tint(P(3,:),.76),'EdgeColor','none');end
handles=gobjects(1,size(D,1));labels=cell(1,size(D,1));mk={'o','s','^','d','v','p'};
for i=1:size(D,1)
    v=Y(i,:);handles(i)=drawLine(a,t,v,i,'',false,'LineWidth',1.87);
    labels{i}=sprintf('Damping %.2f',D(i,1));drawLine(b,t(idx),v(idx)-target,i,'',false,'LineWidth',1.79);
    [~,j]=max(v);plot(a,t(j),v(j),mk{mod(i-1,6)+1},'MarkerSize',5.75,'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'LineWidth',1.36);
end
plot(a,xlim(a),[target target],':','Color',[101 116 133]/255,'LineWidth',1.05);
plot(b,xlim(b),[0 0],':','Color',[101 116 133]/255,'LineWidth',1.05);
xlabel(a,xl);xlabel(b,xl);ylabel(a,yl);panelName(a,'Full response and peak values');
if imp,ylabel(b,'Response','FontSize',10.1);panelName(b,'Late response');
else,ylabel(b,'Response minus 1','FontSize',10.1);panelName(b,'Detail and ±2% band');end
lg=doubleLegend(a,handles,labels,numel(handles));lg.FontSize=9.8;lg.Units='normalized';q=lg.Position;lg.Position=[.527-q(3)/2 .927 q(3:4)];
