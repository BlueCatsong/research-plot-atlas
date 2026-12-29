function page = atlas_print(f,file,widthMM,dpi)
% ATLAS_PRINT   按给定版心宽度输出 PDF、PNG 或 TIFF，保留原图的长宽比
%   f = plot_atlas('I01',1);
%   atlas_print(f,'panel.pdf',182);
%   atlas_print(f,'panel.tif',88.9,650);
% 参数为图窗、新文件路径、目标宽度（毫米）、栅格分辨率。仅处理普通 figure。
% 请按目标期刊检查最终实际印刷尺寸下的字号、线宽、透明效果和字体嵌入。
% 同名文件已存在时停止，避免覆盖。无须附加工具箱。
if nargin<3 || isempty(widthMM),widthMM=182;end
if nargin<4 || isempty(dpi),dpi=450;end
validateattributes(widthMM,{'numeric'},{'scalar','positive','finite'});
validateattributes(dpi,{'numeric'},{'scalar','positive','integer','finite'});
assert(isscalar(f) && isgraphics(f,'figure'),'请传入图窗句柄。');
file=char(file);[folder,~,ext]=fileparts(file);
assert(~isfile(file),'文件已存在，请选一个新文件名。');
assert(ismember(lower(ext),{'.pdf','.png','.tif','.tiff'}),'可用格式为 PDF、PNG、TIFF。');
if ~isempty(folder) && ~isfolder(folder),mkdir(folder);end
drawnow;
p=getpixelposition(f);
page=[widthMM widthMM*p(4)/p(3)];
% 在独立副本中按原图比例缩放点、线和文字，保留用户图窗及打印设置。
% 使用 openfig 避免多面板、图例和双坐标轴在普通对象复制时丢失关联。
temp=[tempname '.fig'];
tmpGuard=onCleanup(@()removeSnapshot(temp)); %#ok<NASGU>
savefig(f,temp,'compact');
g=openfig(temp,'new','invisible');
figGuard=onCleanup(@()close(g)); %#ok<NASGU>
margin=.041;if widthMM<120,margin=.065;end
area=page.*(1-2*margin);
factor=area(1)/25.4*get(groot,'ScreenPixelsPerInch')/p(3);
% Short plots need a larger type scale than geometrically reduced lines.
fontFactor=max(.635,factor);
for lg=reshape(findall(g,'Type','legend'),1,[])
    lg.ItemTokenSize=max([10 7],round(reshape(lg.ItemTokenSize,1,[])*factor));
end
for t=reshape(findall(g,'Type','text'),1,[])
    if isprop(t,'Margin'),t.Margin=max(.1,t.Margin*factor);end
end
for name={'FontSize','LineWidth','MarkerSize','CapSize','SizeData'}
    prop=name{1};items=findall(g,'-property',prop);
    for j=1:numel(items)
        h=items(j);
        if ~isgraphics(h),continue;end
        mode=[prop 'Mode'];
        if isprop(h,mode) && strcmp(h.(mode),'auto') && ~ismember(h.Type,{'axes','polaraxes','colorbar','legend'})
            continue
        end
        if strcmp(prop,'FontSize') && isprop(h,'FontUnits') && ~strcmp(h.FontUnits,'points'),continue;end
        val=h.(prop);
        if ~isnumeric(val) || isempty(val),continue;end
        if strcmp(prop,'SizeData')
            h.(prop)=val*factor^2;
        elseif strcmp(prop,'FontSize')
            h.(prop)=val*fontFactor;
        else
            h.(prop)=val*factor;
        end
    end
end
% Single-column insets have less room for end ticks next to the leader lines.
if widthMM<120 && startsWith(g.Name,{'zoom_dual ','inset_zoom ','dropout_zoom ','log_tail '})
    % Leave the area beneath the inset ticks clear, even when the type is scaled up.
    for seg=reshape(findall(g,'Type','lineshape'),1,[])
        ends=seg.Y;
        if ends(2)>ends(1) && strcmp(seg.LineStyle,'--')
            ends(2)=ends(2)-min(.026,.76*diff(ends));seg.Y=ends;
        end
    end
    for a=reshape(findall(g,'Type','axes'),1,[])
        if a.Position(2)<.5 || ~strcmp(a.XTickMode,'auto'),continue;end
        xr=xlim(a);windowWidth=diff(xr);
        rough=windowWidth/3.25;
        base=10^floor(log10(rough));
        steps=base*[1 2 2.5 5 10];
        [~,k]=min(abs(steps-rough));step=steps(k);
        ticks=(ceil((xr(1)+.12*windowWidth)/step):floor((xr(2)-.12*windowWidth)/step))*step;
        if numel(ticks)>=2,xticks(a,ticks);end
    end
end
g.PaperUnits='centimeters';g.PaperSize=page/10;
g.PaperPositionMode='manual';g.PaperPosition=[page*margin area]/10;g.InvertHardcopy='off';
switch lower(ext)
    case '.pdf'
        print(g,file,'-dpdf','-vector');
    otherwise
        g.PaperPosition=[0 0 area/10];
        tmp=[tempname '.png'];pngGuard=onCleanup(@()removeSnapshot(tmp)); %#ok<NASGU>
        print(g,tmp,'-dpng',sprintf('-r%d',dpi));
        I=imread(tmp);px=round(page*dpi/25.4);pad=floor((px-[size(I,2) size(I,1)])/2);
        out=uint8(255*ones([px(2) px(1) 3],'uint8'));
        out(pad(2)+(1:size(I,1)),pad(1)+(1:size(I,2)),:)=I;
        if strcmpi(ext,'.png')
            r=round(dpi/.0254);
            imwrite(out,file,'png','ResolutionUnit','meter','XResolution',r,'YResolution',r);
        else
            imwrite(out,file,'tif','Compression','lzw','Resolution',dpi);
        end
end
assert(isfile(file),'文件未能写入，请核对输出路径。');
end
function removeSnapshot(file)
if isfile(file),delete(file);end
end
