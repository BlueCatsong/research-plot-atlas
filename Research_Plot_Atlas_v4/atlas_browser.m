function w=atlas_browser(visibility)
% ATLAS_BROWSER  MATLAB 原生选图窗口。直接运行 atlas_browser 即可。
% 若无图形桌面，可调用 plot_atlas('I01',1,'auto',[],'output.pdf',struct('visible','off'))。
if nargin<1,visibility='on';end
root=fileparts(mfilename('fullpath'));
T=plot_atlas('list');
P=readtable(fullfile(root,'palettes.csv'),'TextType','string','Encoding','UTF-8','VariableNamingRule','preserve');
C=T(T.scenario==1,:);
priority="ADIJKBCEFGH";order=zeros(height(C),1);
for i=1:height(C),order(i)=strfind(char(priority),char(C.category(i)));end
[~,perm]=sort(order);C=C(perm,:);
C=[C(C.chart_id=="dumbbell",:);C(C.chart_id~="dumbbell",:)];
[~,first]=unique(C.category,'stable');category=C.category(first);
matchText=lower(C.index+" "+C.chart_id+" "+C.chart_cn+" "+C.chart_en+" "+C.application+" "+C.category_cn);
paper=[.969 .98 .98];ink=[.092 .195 .245];teal=[.015 .391 .373];gray=[.31 .41 .46];
w=uifigure('Name','科研绘图图册 04  ·  MATLAB','Color',paper,'Position',[90 80 1180 785],...
    'Visible','off','Tag','AtlasBrowser','AutoResizeChildren','on');
movegui(w,'center');
main=uigridlayout(w,[1 2],'ColumnWidth',{310,'1x'},'Padding',[14 14 14 14],'ColumnSpacing',14,...
    'BackgroundColor',paper,'Scrollable','on');
left=uigridlayout(main,[6 1],'RowHeight',{35,25,34,34,24,'1x'},...
    'Padding',[14 14 14 14],'BackgroundColor',[1 1 1],'RowSpacing',7);
heading=lbl(left,'科研绘图图册   /   04',21,ink);heading.FontWeight='bold';
lbl(left,sprintf('MATLAB   ·   %d 种图形    %d 个实例',height(C),height(T)),13,gray);
categories=uidropdown(left,'Items',cellstr(["全部分类";category+"   "+C.category_cn(first)]),...
    'ItemsData',cellstr(["all";category]),'Value','all','ValueChangedFcn',@filterList,'Tag','Categories','FontSize',14);
query=uieditfield(left,'text','Placeholder','中文名称、用途或英文 ID，回车查找',...
    'ValueChangedFcn',@filterList,'Tag','Search','FontSize',13);
count=lbl(left,'',13,teal);
list=uilistbox(left,'Items',{},'FontSize',14,'ValueChangedFcn',@selectChart,'Tag','Charts',...
    'BackgroundColor',[.986 .994 .994]);
right=uigridlayout(main,[10 1],'RowHeight',{34,35,33,29,'1x',24,49,36,30,20},...
    'Padding',[17 13 17 13],'BackgroundColor',[1 1 1],'RowSpacing',7);
name=lbl(right,'',20,ink);name.FontWeight='bold';name.Tag='ChartTitle';
description=lbl(right,'',13,gray);
filters=uigridlayout(right,[1 4],'ColumnWidth',{35,'1.3x',37,'1x'},'Padding',0,'BackgroundColor','white');
lbl(filters,'实例',13,ink);
scenario=uidropdown(filters,'Items',{},'ValueChangedFcn',@displaySelection,'Tag','Scenario','FontSize',14);
lbl(filters,'配色',13,ink);
palette=uidropdown(filters,'Items',cellstr(["实例原色";P.cn+"   ·   "+P.id]),...
    'ItemsData',cellstr(["auto";P.id]),'Value','auto','Tag','Palette','FontSize',14,...
    'ValueChangedFcn',@showPalette);
styleBar=uigridlayout(right,[1 3],'ColumnWidth',{'1x',105,158},'Padding',0,'ColumnSpacing',10,'BackgroundColor','white');
chips=uigridlayout(styleBar,[1 12],'ColumnWidth',repmat({'1x'},1,12),'Padding',[0 3 0 3],'ColumnSpacing',3,'BackgroundColor','white');
swatch=gobjects(12,1);
for j=1:12
    swatch(j)=uibutton(chips,'Text','','ButtonPushedFcn',@copyColor,'Tag',sprintf('Color%02d',j));
end
ordered=uicheckbox(styleBar,'Text','截图原序','ValueChangedFcn',@showPalette,'Tag','Ordered','FontSize',13);
fontMenu=uidropdown(styleBar,'Items',{'默认字体','Times New Roman','Arial','微软雅黑'},...
    'ItemsData',{'inheritFont','Times New Roman','Arial','Microsoft YaHei'},'Value','inheritFont','Tag','Font','FontSize',13,'ValueChangedFcn',@showPalette);
picture=uiimage(right,'ScaleMethod','fit','BackgroundColor','white','Tag','Preview');
detail=lbl(right,'',13,teal);detail.Tag='Source';
info=lbl(right,'',13,gray);info.Tag='DataNote';
buttons=uigridlayout(right,[1 4],'ColumnWidth',{'1x','1x','1x','1x'},...
    'Padding',0,'ColumnSpacing',10,'BackgroundColor','white');
runButton=act(buttons,'运行模板',@(~,~)drawChart(false),'Run');runButton.BackgroundColor=teal;runButton.FontColor='white';
openButton=act(buttons,'打开可编辑 FIG',@openSaved,'OpenFig');
loadButton=act(buttons,'替换为我的 CSV',@(~,~)drawChart(true),'UseCSV');
editButton=act(buttons,'查看 .m 源码',@editFile,'Edit');
status=lbl(right,'',12,gray);status.Tag='Status';
lbl(right,'点色块复制 HEX。运行模板应用所选配色和字体，预览与 FIG 保留实例原色。所有示例使用合成数据。',12,gray);
selectedRows=[];current=1;
filterList([],[]);
w.Visible=visibility;
    function a=lbl(parent,txt,sz,color)
        a=uilabel(parent,'Text',txt,'FontSize',sz,'FontColor',color,'WordWrap','on','Interpreter','none');
    end
    function b=act(parent,txt,fn,tag)
        b=uibutton(parent,'Text',txt,'FontSize',13,'Tag',tag,'ButtonPushedFcn',fn,...
            'BackgroundColor',[.943 .97 .964],'FontColor',teal);
    end
    function filterList(~,~)
        use=true(height(C),1);
        if ~strcmp(categories.Value,'all'),use=C.category==string(categories.Value);end
        for term=split(lower(strtrim(string(query.Value))))'
            if strlength(term)>0,use=use & contains(matchText,term);end
        end
        row=find(use);count.Text=sprintf('%d 种图形',numel(row));
        box=[runButton openButton loadButton editButton];
        list.ItemsData={};
        if isempty(row)
            list.Items={};name.Text='没有匹配的图形';description.Text='请调整关键词或切换为全部分类。';
            picture.ImageSource='';scenario.Items={};scenario.Enable='off';palette.Enable='off';
            set(box,'Enable','off');set(swatch,'Visible','off');info.Text='';detail.Text='';status.Text='';selectedRows=[];return
        end
        set(box,'Enable','on');scenario.Enable='on';palette.Enable='on';
        list.Items=cellstr(C.index(row)+"     "+C.chart_cn(row));
        list.ItemsData=cellstr(C.chart_id(row));list.Value=char(C.chart_id(row(1)));
        selectChart([],[]);
    end
    function selectChart(~,~)
        selectedRows=find(T.chart_id==string(list.Value));
        scenario.Items=cellstr(compose('%02d',T.scenario(selectedRows))+"   "+T.scenario_cn(selectedRows));
        pick=1;
        if startsWith(string(T.index(selectedRows(1))),"A"),pick=4;end
        if ismember(string(list.Value),["radar","radar_delta","parallel","radial_groups","ring_heatmap"]),pick=6;end
        if ismember(string(list.Value),["radar_facets","radar_target","radar_band"]),pick=4;end
        scenario.Value=scenario.Items{min(numel(selectedRows),pick)};displaySelection([],[]);
    end
    function displaySelection(~,~)
        if isempty(selectedRows),return;end
        idx=find(strcmp(scenario.Items,scenario.Value),1);
        current=selectedRows(idx);m=T(current,:);
        name.Text=m.index+"     "+m.chart_cn+"    /    "+m.chart_id;
        description.Text=m.application;
        picture.ImageSource=char(fullfile(root,m.matlab_preview));
        detail.Text="实例 "+compose('%02d',m.scenario)+"    ·    "+m.palette+"    ·    "+m.data;
        info.Text=m.data_note;showPalette([],[]);
    end
    function showPalette(~,~)
        if isempty(selectedRows),return;end
        m=T(current,:);
        pal=string(palette.Value);if pal=="auto",pal=m.palette;end
        ir=find(P.id==pal,1);n=P.count(ir);hex=string(P{ir,6:5+n});
        if ~ordered.Value,hex=hex(sscanf(P.series_order(ir),'%d'));end
        for it=1:numel(swatch)
            if it<=n
                swatch(it).Visible='on';swatch(it).UserData=char(hex(it));
                swatch(it).Tooltip=['复制 ' char(hex(it))];
                swatch(it).BackgroundColor=sscanf(char(extractAfter(hex(it),1)),'%2x%2x%2x',[1 3])/255;
            else
                swatch(it).Visible='off';
            end
        end
        arg={};
        if ordered.Value,arg{end+1}='''ordered'',true';end
        if ~strcmp(fontMenu.Value,'inheritFont'),arg{end+1}=['''font'',''' fontMenu.Value ''''];end
        opt='';if ~isempty(arg),opt=[',[],'''',struct(' strjoin(arg,',') ')'];end
        hint=m.matlab_figure;
        if ~isfile(fullfile(root,hint)),hint="可从脚本重建图窗";end
        status.Text=sprintf('plot_atlas(''%s'',%d,''%s''%s)     ·     %s',m.chart_id,m.scenario,palette.Value,opt,hint);
    end
    function copyColor(src,~)
        val=src.UserData;
        try
            clipboard('copy',val);status.Text=['已复制 ' val];
        catch
            status.Text=['HEX  ' val];
        end
    end
    function drawChart(useCsv)
        if isempty(selectedRows),return;end
        m=T(current,:);source=[];
        if useCsv
            [fname,folder]=uigetfile({'*.csv','含一行表头的数值 CSV'},'选择与本实例同结构的 CSV 文件');
            if isequal(fname,0),return;end
            source=fullfile(folder,fname);
        end
        try
            status.Text='正在读取数据和绘图…';drawnow;
            opts=struct('ordered',ordered.Value);
            if ~strcmp(fontMenu.Value,'inheritFont'),opts.font=fontMenu.Value;end
            if useCsv
                if ismember(m.chart_id,["bullet","diverging_bar"])
                    values=inputdlg({'请输入与数据同量纲的目标值（越高越好）'},'实际目标',[1 54]);
                    if isempty(values),showPalette([],[]);return;end
                    opts.reference=str2double(values{1});
                    assert(isfinite(opts.reference),'目标值需为有限实数。');
                elseif m.chart_id=="feature_importance"
                    values=inputdlg({'按列输入实际线性系数，以空格或英文逗号分开'},'模型系数',[1 54]);
                    if isempty(values),showPalette([],[]);return;end
                    opts.reference=str2double(regexp(strtrim(values{1}),'[,\s]+','split'));
                    assert(all(isfinite(opts.reference)),'请核对系数。');
                elseif ismember(m.chart_id,["radar","radar_target","radar_facets","parallel","metric_matrix","ring_heatmap","radial_groups"])
                    values=inputdlg({'评分须为同向 0–1 值。按数据行输入方案名称，以英文逗号分隔'},'指标与方案',[1 68]);
                    if isempty(values),showPalette([],[]);return;end
                    opts.names=strtrim(strsplit(values{1},','));
                elseif ismember(m.chart_id,["dumbbell","slope","butterfly","radar_delta"])
                    values=inputdlg({'第一行条件名','第二行条件名'},'两种条件',[1 46]);
                    if isempty(values),showPalette([],[]);return;end
                    opts.groups=values;
                elseif m.chart_id=="confusion"
                    values=inputdlg({'正类阈值（0–1）'},'分类阈值',[1 36]);
                    if isempty(values),showPalette([],[]);return;end
                    opts.threshold=str2double(values{1});
                end
            end
            fig=plot_atlas(m.chart_id,m.scenario,palette.Value,source,'',opts);
            status.Text='已打开独立图窗，可在图窗中编辑并另存。';figure(fig);
        catch ex
            showPalette([],[]);uialert(w,ex.message,'绘图未完成，请核对输入数据');
        end
    end
    function openSaved(~,~)
        if isempty(selectedRows),return;end
        try
            plot_atlas('fig',T.chart_id(current),T.scenario(current));
        catch ex
            uialert(w,ex.message,'打开 FIG 时出错');
        end
    end
    function editFile(~,~)
        if ~isempty(selectedRows),edit(char(fullfile(root,T.matlab_code(current))));end
    end
end
