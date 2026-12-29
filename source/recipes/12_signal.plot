@@ psd fft coherence stft cwt spectrogram_ridge crosscorrelation spectrum_time_combo spectral_board spectrum_peaks
t,x,y=D[:,:3].T;fs=signalTime(t)
if KEY in ('psd','spectrum_time_combo'):
    if KEY=='spectrum_time_combo':
        b,a=panel(f,2,1);f.subplots_adjust(hspace=.52,bottom=.118,top=.943)
        b.plot(t,x,lw=.8,c=P[0]);axes_label(b,'Time (s)','Signal (a.u.)');b.set_xlim(t[0],t[-1])
    freq,z=psdCurve(x,fs)
    a.semilogy(freq,z,c=P[1] if KEY=='spectrum_time_combo' else P[0],lw=1.55)
    axes_label(a,'Frequency (Hz)','PSD (a.u.²/Hz)')
elif KEY=='coherence':
    freq,ct,U,w=windowFFT(x,fs,160,80);V=windowFFT(y,fs,160,80)[2]
    coh=np.abs(np.mean(U*np.conj(V),axis=1))**2/(np.mean(abs(U)**2,axis=1)*np.mean(abs(V)**2,axis=1))
    a.plot(freq,coh,color=P[0],lw=1.7)
    a.set_ylim(-.02,1.03);axes_label(a,'Frequency (Hz)','Magnitude-squared coherence')
elif KEY in ('stft','cwt','spectrogram_ridge','spectral_board'):
    if KEY=='cwt':
        freq=np.geomspace(7,min(165,fs*.48),64);sec=t;A=morletMap(x,fs,freq)
        m=a.pcolormesh(sec,freq,A,shading='auto',cmap=cm,vmin=-36,vmax=A.max())
        a.set_yscale('log');unit='Morlet power (dB)'
    else:
        if KEY=='spectral_board':
            f.clear()
            b=f.add_axes([.115,.695,.77,.215]);a=f.add_axes([.115,.131,.54,.435]);c=f.add_axes([.722,.131,.22,.435],sharey=a)
            b.plot(t,x,lw=.8,c=P[0]);b.set_xlim(t[0],t[-1]);axes_label(b,None,'Signal','a)  Time domain')
            fr,mag=spectrum1(x,fs);c.plot(mag,fr,c=P[1],lw=1.1)
            c.set_ylim(0,min(150,fs/2));axes_label(c,'Amplitude',None,'c)  FFT');c.tick_params(labelleft=False)
            a.set_title('b)  STFT',loc='left')
        freq,sec,V,w=windowFFT(x,fs);sec+=t[0]
        A=20*np.log10(np.maximum(abs(V)*2/w.sum(),1e-9));unit='Amplitude (dB)'
        m=a.pcolormesh(sec,freq,A,cmap=cm,vmin=-43,vmax=0,shading='auto')
        if KEY=='spectrogram_ridge':
            idx=A.argmax(0);a.plot(sec,freq[idx],lw=1.3,c='white',marker='.',ms=4.2)
        a.set_ylim(0,min(150,fs/2))
    a.grid(False)
    if KEY=='spectral_board':
        cb=f.add_axes([.963,.131,.013,.435]);f.colorbar(m,cax=cb);cb.set_title('dB',fontsize=9)
    else:f.colorbar(m,ax=a,label=unit)
    axes_label(a,'Time (s)','Frequency (Hz)')
elif KEY=='crosscorrelation':
    x=x-x.mean();y=y-y.mean()
    cor=signal.correlate(y,x,'full')/np.sqrt((x@x)*(y@y))
    lag=signal.correlation_lags(len(y),len(x))*1000/fs
    mask=abs(lag)<=200;peak=lag[cor.argmax()]
    a.plot(lag[mask],cor[mask],color=P[0],lw=1.5)
    a.axvline(peak,color=P[1],ls='--',lw=1.4,label=f'Peak at {peak:.1f} ms')
    legend(a);axes_label(a,'Lag (ms)','Normalized correlation')
else:
    freq,z=spectrum1(x,fs)
    a.plot(freq,z,color=P[0],lw=1.15);a.set_xlim(0,min(fs/2,150))
    axes_label(a,'Frequency (Hz)','Amplitude (a.u.)')
    if KEY=='spectrum_peaks':
        a.set_position([.112,.583,.836,.322])
        peaks=signal.find_peaks(z)[0];idx=peaks[np.argsort(-z[peaks])[:2]]
        a.set_ylim(0,z.max()*1.37)
        for j,i in enumerate(idx):
            a.scatter(freq[i],z[i],s=37,ec='white',fc=[P[j+1]],zorder=4)
            a.annotate(f'{freq[i]:.1f} Hz',(freq[i],z[i]),xytext=(33,10),textcoords='offset points',arrowprops=dict(arrowstyle='-',color=P[j+1]),fontsize=9,weight='bold')
            b=f.add_axes([.112+j*.46,.123,.366,.246])
            lim=o['zoom'] if j==0 else o['zoom2']
            if lim is None:lim=[freq[i]-4,freq[i]+4] if j==0 else [2,24]
            b.plot(freq,z,c=P[j+1],lw=1.4);b.set_xlim(lim[:2])
            peak=z[(freq>=lim[0])&(freq<=lim[1])].max();b.set_ylim(0,peak*1.14)
            a.axvspan(*lim[:2],alpha=.108,color=P[j+1])
            axes_label(b,'Frequency (Hz)',None,'Peak detail' if j==0 else 'Low-frequency band')
%%
t=D(:,1);x=D(:,2);y=D(:,3);fs=signalTime(t);
if ismember(key,{'psd','spectrum_time_combo'})
    idx=1;
    if strcmp(key,'spectrum_time_combo')
        aa=panels(f,2,1);b=aa(1);a=aa(2);idx=2;
        plot(b,t,x,'Color',P(1,:),'LineWidth',.8);labelAxes(b,'Time (s)','Signal (a.u.)');xlim(b,[t(1) t(end)]);
    end
    [freq,z]=psdCurve(x,fs);plot(a,freq,z,'Color',P(idx,:),'LineWidth',1.55);
    a.YScale='log';a.YMinorGrid='off';labelAxes(a,'Frequency (Hz)','PSD (a.u.²/Hz)');
elseif strcmp(key,'coherence')
    [freq,~,U]=windowFFT(x,fs,160,80);[~,~,V]=windowFFT(y,fs,160,80);
    coh=abs(mean(U.*conj(V),2)).^2./(mean(abs(U).^2,2).*mean(abs(V).^2,2));
    plot(a,freq,coh,'Color',P(1,:),'LineWidth',1.7);ylim(a,[-.02 1.03]);labelAxes(a,'Frequency (Hz)','Magnitude-squared coherence');
elseif ismember(key,{'stft','cwt','spectrogram_ridge','spectral_board'})
    if strcmp(key,'cwt')
        freq=logspace(log10(7),log10(min(165,fs*.48)),64);A=morletMap(x,fs,freq);
        surface(a,t',freq,zeros(size(A)),A,'FaceColor','flat','EdgeColor','none');view(a,2);axis(a,'tight');
        a.YScale='log';a.YMinorGrid='off';clim(a,[-36 max(A,[],'all')]);unit='Morlet power (dB)';
    else
        if strcmp(key,'spectral_board')
            a.Position=[.115 .131 .54 .435];
            b=axes('Parent',f,'Position',[.115 .695 .77 .215]);hold(b,'on');
            c=axes('Parent',f,'Position',[.722 .131 .22 .435]);hold(c,'on');
            plot(b,t,x,'Color',P(1,:),'LineWidth',.8);xlim(b,[t(1) t(end)]);labelAxes(b,'','Signal','a)  Time domain');
            [fr,mag]=spectrum1(x,fs);plot(c,mag,fr,'Color',P(2,:),'LineWidth',1.1);
            ylim(c,[0 min(150,fs/2)]);c.YTickLabel=[];labelAxes(c,'Amplitude','','c)  FFT');title(a,'b)  STFT');
        end
        [freq,sec,V,w]=windowFFT(x,fs);sec=sec+t(1);
        A=20*log10(max(abs(V)*2/sum(w),1e-9));unit='Amplitude (dB)';
        imagesc(a,sec,freq,A);a.YDir='normal';clim(a,[-43 0]);axis(a,'tight');
        if strcmp(key,'spectrogram_ridge')
            [~,idx]=max(A,[],1);plot(a,sec,freq(idx),'.-','Color','w','LineWidth',1.3,'MarkerSize',4.2);
        end
        ylim(a,[0 min(150,fs/2)]);
    end
    grid(a,'off');colormap(a,cm);cb=colorbar(a);
    if strcmp(key,'spectral_board')
        a.Position=[.115 .131 .54 .435];cb.Position=[.955 .131 .013 .435];cb.Label.String='dB';
    else,cb.Label.String=unit;end
    labelAxes(a,'Time (s)','Frequency (Hz)');
elseif strcmp(key,'crosscorrelation')
    x=x-mean(x);y=y-mean(y);co=conv(y,flipud(x))/sqrt((x'*x)*(y'*y));
    lag=(-(numel(x)-1):numel(y)-1)'*1000/fs;mask=abs(lag)<=200;[~,j]=max(co);peak=lag(j);
    plot(a,lag(mask),co(mask),'Color',P(1,:),'LineWidth',1.5);
    L=xline(a,peak,'--','Color',P(2,:),'LineWidth',1.4);
    topLegend(a,L,{sprintf('Peak at %.1f ms',peak)});labelAxes(a,'Lag (ms)','Normalized correlation');
else
    [freq,z]=spectrum1(x,fs);
    plot(a,freq,z,'Color',P(1,:),'LineWidth',1.15);xlim(a,[0 min(fs/2,150)]);labelAxes(a,'Frequency (Hz)','Amplitude (a.u.)');
    if strcmp(key,'spectrum_peaks')
        a.Position=[.112 .583 .836 .322];
        peaks=find(z(2:end-1)>z(1:end-2) & z(2:end-1)>=z(3:end))+1;
        [~,ix]=sort(z(peaks),'descend');idx=peaks(ix(1:2));ylim(a,[0 max(z)*1.37]);
        for j=1:2
            i=idx(j);scatter(a,freq(i),z(i),41,P(j+1,:),'filled','MarkerEdgeColor','w');
            text(a,freq(i)+3,z(i)*1.08,sprintf('%.1f Hz',freq(i)),'FontWeight','bold','FontSize',9);
            b=axes('Parent',f,'Position',[.112+(j-1)*.46 .123 .366 .246]);hold(b,'on');
            if j==1
                lim=o.zoom;if isempty(lim),lim=[freq(i)-4 freq(i)+4];end
                cap='Peak detail';
            else
                lim=o.zoom2;if isempty(lim),lim=[2 24];end
                cap='Low-frequency band';
            end
            plot(b,freq,z,'Color',P(j+1,:),'LineWidth',1.4);xlim(b,lim(1:2));
            peak=max(z(freq>=lim(1) & freq<=lim(2)));ylim(b,[0 peak*1.14]);
            vspan(a,lim(1),lim(2),P(j+1,:),.108);labelAxes(b,'Frequency (Hz)','',cap);
        end
    end
end
@@ campbell order_map
rpm=D[:,0]
if KEY=='order_map':
    V=D[:,1:];n=V.shape[1]
    order=np.arange(n//2+1)*64/n
    A=abs(np.fft.rfft(V,axis=1))*2/n
    im=a.pcolormesh(order,rpm,A,shading='auto',cmap=cm)
    f.colorbar(im,ax=a,label='Amplitude');a.set_xlim(0,10);a.grid(False)
else:
    for i,z in enumerate(D[:,1:].T):trace(a,rpm,z,i,h[i+1],False,lw=2.2,ls='-')
    for j in [1,2,3]:
        z=rpm*j/60
        a.plot(rpm,z,c=grey,ls=['--',':','-.'][j-1],lw=1.16)
        a.text(rpm[-1]*1.016,z[-1],str(j)+'x',va='center',weight='bold')
        for i,row in enumerate(D[:,1:].T):
            diff=z-row
            idx=np.where((diff[1:]>=0)&(diff[:-1]<0))[0]
            t=rpm[idx]-diff[idx]*np.diff(rpm)[idx]/np.diff(diff)[idx]
            a.scatter(t,t*j/60,c='white',ec=P[i],s=53,lw=1.65,zorder=5)
    legend(a);a.set_xlim(0,rpm[-1]*1.08)
axes_label(a,xl,yl)
%%
rpm=D(:,1);
if strcmp(key,'order_map')
    V=D(:,2:end);n=size(V,2);order=(0:floor(n/2))*64/n;
    A=abs(fft(V,[],2))*2/n;imagesc(a,order,rpm,A(:,1:numel(order)));
    a.YDir='normal';grid(a,'off');axis(a,'tight');xlim(a,[0 10]);cb=colorbar(a);cb.Label.String='Amplitude';
else
    L=gobjects(1,size(D,2)-1);
    for i=1:numel(L),L(i)=drawLine(a,rpm,D(:,i+1),i,h{i+1},false,'LineWidth',2.2,'LineStyle','-');end
    styles={'--',':','-.'};
    for j=1:3
        z=rpm*j/60;plot(a,rpm,z,'Color',grey,'LineStyle',styles{j},'LineWidth',1.16);
        text(a,rpm(end)*1.016,z(end),sprintf('%dx',j),'FontWeight','bold');
        for i=1:numel(L)
            delta=z-D(:,i+1);idx=find(delta(2:end)>=0 & delta(1:end-1)<0);
            t=rpm(idx)-delta(idx).*(rpm(idx+1)-rpm(idx))./(delta(idx+1)-delta(idx));
            if ~isempty(t),scatter(a,t,t*j/60,56,'w','filled','MarkerEdgeColor',P(i,:),'LineWidth',1.65);end
        end
    end
    topLegend(a,L,h(2:end));xlim(a,[0 rpm(end)*1.08]);
end
labelAxes(a,xl,yl);
