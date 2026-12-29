@@ step_response impulse step_specs
time=np.linspace(0,8/np.min(D[:,0]*D[:,1]),860)
if KEY=='step_specs':
    z,w=D[0];y=response2(time,z,w)
    i=y.argmax();outside=np.flatnonzero(abs(y-1)>.02);j=min(len(y)-1,outside[-1]+1) if len(outside) else 0
    a.axhspan(.98,1.02,fc=P[2],alpha=.24,label='±2% band')
    a.axhline(1,ls='--',lw=.9,c=grey)
    trace(a,time,y,0,None,False)
    a.scatter(time[i],y[i],c=[P[1]],s=48,ec='white',zorder=5)
    a.annotate(f'Overshoot  {(y[i]-1)*100:.1f}%',xy=(time[i],y[i]),xytext=(.31,.91),textcoords='axes fraction',arrowprops=dict(arrowstyle='->',color=P[1]),color=P[1],weight='bold')
    a.axvline(time[j],ls='--',c=P[2],lw=1.5,label=f'Settling time {time[j]:.2f} s')
    a.set_ylim(0,y.max()*1.22)
else:
    for i,(z,w) in enumerate(D):
        y=response2(time,z,w,KEY=='impulse')
        trace(a,time,y,i,f'Damping {z:.2f}',False)
    if KEY=='step_response':a.axhline(1,lw=1.1,c=grey,ls=':')
legend(a,3);axes_label(a,xl,yl);a.set_xlim(0,time[-1])
%%
time=linspace(0,8/min(D(:,1).*D(:,2)),860)';
if strcmp(key,'step_specs')
    z=D(1,1);w=D(1,2);y=response2(time,z,w,false);
    [peak,i]=max(y);last=find(abs(y-1)>.02,1,'last');j=1;
    if ~isempty(last),j=min(numel(y),last+1);end
    L=gobjects(1,2);
    L(1)=band(a,time,.98*ones(size(time)),1.02*ones(size(time)),P(3,:),.24);L(1).HandleVisibility='on';
    yline(a,1,'--','Color',grey,'LineWidth',.9);drawLine(a,time,y,1,'',false);
    scatter(a,time(i),peak,52,P(2,:),'filled','MarkerEdgeColor','w');
    tx=time(end)*.31;ty=peak*1.11;
    plot(a,[time(i) tx],[peak ty],'Color',P(2,:),'LineWidth',1.1);
    text(a,tx,ty,sprintf('Overshoot  %.1f%%',(peak-1)*100),'Color',P(2,:),'FontWeight','bold');
    L(2)=xline(a,time(j),'--','Color',P(3,:),'LineWidth',1.5);
    labs={'±2% band',sprintf('Settling time %.2f s',time(j))};ylim(a,[0 peak*1.22]);
else
    L=gobjects(1,size(D,1));labs=cell(size(L));
    for i=1:size(D,1)
        z=D(i,1);w=D(i,2);y=response2(time,z,w,strcmp(key,'impulse'));
        labs{i}=sprintf('Damping %.2f',z);L(i)=drawLine(a,time,y,i,labs{i},false);
    end
    if strcmp(key,'step_response'),yline(a,1,':','Color',grey,'LineWidth',1.1);end
end
topLegend(a,L,labs,3);labelAxes(a,xl,yl);xlim(a,[0 time(end)]);
@@ bode bode_multi nyquist
nyq=KEY=='nyquist';omega=np.geomspace(.08,140,660)
if not nyq:
    a,b=panel(f,2,1,sharex=True)
    f.subplots_adjust(hspace=.15,top=.868,bottom=.12)
for i,(z,w) in enumerate(D):
    H=w*w/((1j*omega)**2+2*z*w*1j*omega+w*w);lab=f'z = {z:.2f}'
    if nyq:
        trace(a,H.real,H.imag,i,lab,False);trace(a,H.real,-H.imag,i,None,False,lw=1.2)
    else:
        mag=20*np.log10(abs(H))
        trace(a,omega,mag,i,lab,False)
        trace(b,omega,np.rad2deg(np.unwrap(np.angle(H))),i,None,False)
        if KEY=='bode_multi' and z<1/np.sqrt(2):
            j=mag.argmax();a.scatter(omega[j],mag[j],s=46,fc='white',ec=P[i],lw=1.46,zorder=5)
            a.annotate(f'{omega[j]:.1f}',(omega[j],mag[j]),xytext=(3,9),textcoords='offset points',color=P[i],fontsize=9)
if nyq:
    a.axvline(0,c=grey,lw=.82);a.axhline(0,c=grey,lw=.82);a.scatter(-1,0,c=ink,marker='x',s=56)
    axes_label(a,'Real part','Imaginary part');a.set_aspect('equal',adjustable='datalim')
else:
    a.set_xscale('log');a.set_xlim(omega[0],omega[-1]);a.margins(y=.21)
    axes_label(a,None,'Magnitude (dB)');axes_label(b,'Angular frequency (rad/s)','Phase (deg)')
legend(a,3)
%%
nyq=strcmp(key,'nyquist');omega=logspace(log10(.08),log10(140),660)';
if ~nyq
    aa=panels(f,2,1);a=aa(1);b=aa(2);a.XTickLabel=[];
end
L=gobjects(1,size(D,1));labs=cell(size(L));
for i=1:size(D,1)
    z=D(i,1);w=D(i,2);H=w^2./((1i*omega).^2+2*z*w*1i*omega+w^2);
    labs{i}=sprintf('z = %.2f',z);
    if nyq
        L(i)=drawLine(a,real(H),imag(H),i,labs{i},false);
        drawLine(a,real(H),-imag(H),i,'',false,'LineWidth',1.2);
    else
        mag=20*log10(abs(H));
        L(i)=drawLine(a,omega,mag,i,labs{i},false);
        drawLine(b,omega,unwrap(angle(H))*180/pi,i,'',false);
        if strcmp(key,'bode_multi') && z<1/sqrt(2)
            [~,j]=max(mag);scatter(a,omega(j),mag(j),48,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',1.46);
            text(a,omega(j)*1.06,mag(j)+6,sprintf('%.1f',omega(j)),'Color',P(i,:),'FontSize',9);
        end
    end
end
if nyq
    xline(a,0,'Color',grey,'LineWidth',.82);yline(a,0,'Color',grey,'LineWidth',.82);
    scatter(a,-1,0,58,ink,'x','LineWidth',1.5);axis(a,'equal');labelAxes(a,'Real part','Imaginary part');
else
    for ax=[a b],ax.XScale='log';ax.XMinorGrid='off';xlim(ax,[omega(1) omega(end)]);end
    lim=ylim(a);ylim(a,[lim(1) lim(2)+10]);labelAxes(a,'','Magnitude (dB)');labelAxes(b,'Angular frequency (rad/s)','Phase (deg)');
end
topLegend(a,L,labs,3);
@@ root_locus hysteresis polar polar_hist sensitivity
if KEY=='root_locus':
    from itertools import permutations
    k=np.linspace(0,35,400)
    roots=np.array([np.roots(np.r_[D[0],v]) for v in k],dtype=complex)
    for j in range(1,len(roots)):
        idx=min(permutations(range(3)),key=lambda p:np.sum(abs(roots[j,list(p)]-roots[j-1])**2))
        roots[j]=roots[j,list(idx)]
    for i,z in enumerate(roots.T):
        a.plot(z.real,z.imag,c=P[i],lw=1.9);a.scatter(z[0].real,z[0].imag,marker='x',s=63,c=[P[i]],zorder=4)
    a.axhline(0,c=grey,lw=.75);a.axvline(0,c=grey,lw=.75)
    axes_label(a,xl,yl,'Closed-loop poles   /   gain 0–35')
elif KEY=='hysteresis':
    for i,z in enumerate(D.T[1:]):trace(a,D[:,0],z,i,h[i+1],False)
    legend(a);axes_label(a,xl,yl)
elif KEY=='sensitivity':
    labels=['Pressure','Temperature','Roughness','Gap','Load'];ix=np.argsort(-np.ptp(D,axis=1))
    for j in range(2):a.barh(np.arange(1,len(D)+1),D[ix,j],height=.62,color=P[j],label=h[j])
    a.axvline(0,c=ink,lw=1);tickText(a,[labels[i] for i in ix],True);a.invert_yaxis()
    a.grid(False,axis='y');legend(a,2);axes_label(a,xl)
else:
    f.clear();a=f.add_subplot(projection='polar')
    if KEY=='polar':
        for i,row in enumerate(D.T[1:]):trace(a,D[:,0],row,i,h[i+1],False)
        a.set_ylim(0,1);legend(a,3,bbox_to_anchor=(.5,-.29))
    else:
        counts,edges=np.histogram(D[:,0]%(2*np.pi),bins=18,range=(0,2*np.pi))
        a.bar((edges[:-1]+edges[1:])/2,counts,width=2*np.pi/18*.92,color=P[0],alpha=.86,ec='white')
        a.set_title('Directional counts',pad=15)
%%
if strcmp(key,'root_locus')
    gains=linspace(0,35,400);rr=zeros(numel(gains),3);order=perms(1:3);
    for j=1:numel(gains)
        z=roots([D(1,:) gains(j)])';
        if j>1
            [~,ix]=min(sum(abs(z(order)-rr(j-1,:)).^2,2));z=z(order(ix,:));
        end
        rr(j,:)=z;
    end
    for i=1:3
        plot(a,real(rr(:,i)),imag(rr(:,i)),'Color',P(i,:),'LineWidth',1.9);
        scatter(a,real(rr(1,i)),imag(rr(1,i)),65,P(i,:),'x','LineWidth',1.6);
    end
    yline(a,0,'Color',grey,'LineWidth',.75);xline(a,0,'Color',grey,'LineWidth',.75);
    labelAxes(a,xl,yl,'Closed-loop poles   /   gain 0–35');
elseif strcmp(key,'hysteresis')
    L=gobjects(1,size(D,2)-1);
    for i=1:numel(L),L(i)=drawLine(a,D(:,1),D(:,i+1),i,h{i+1},false);end
    topLegend(a,L,h(2:end));labelAxes(a,xl,yl);
elseif strcmp(key,'sensitivity')
    labels={'Pressure','Temperature','Roughness','Gap','Load'};[~,ix]=sort(max(D,[],2)-min(D,[],2),'descend');
    for j=1:2,L(j)=barh(a,1:size(D,1),D(ix,j),.62,'FaceColor',P(j,:),'EdgeColor','none');end
    xline(a,0,'Color',ink);tickText(a,labels(ix),true);a.YDir='reverse';a.YGrid='off';
    topLegend(a,L,h,2);labelAxes(a,xl,'');
else
    delete(a);a=polaraxes('Parent',f);hold(a,'on');
    if strcmp(key,'polar')
        L=gobjects(1,size(D,2)-1);
        for i=1:numel(L),L(i)=polarplot(a,D(:,1),D(:,i+1),'Color',P(i,:),'LineStyle',o.styles{i},'LineWidth',o.width);end
        rlim(a,[0 1]);legend(a,L,h(2:end),'Location','southoutside','Box','off','NumColumns',3);
    else
        polarhistogram(a,mod(D(:,1),2*pi),linspace(0,2*pi,19),'FaceColor',P(1,:),'FaceAlpha',.86,'EdgeColor','w');
        title(a,'Directional counts');
    end
end
