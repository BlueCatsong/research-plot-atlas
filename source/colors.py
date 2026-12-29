"""User-supplied colour references. Hex strings, not compressed JPEG pixels, are authoritative.
'raw' preserves the reference order, 'colors' alternates hues for lines and categorical marks.
Heatmaps use a dedicated sequential or signed scale anchored to the reference stops.
"""
import re
from collections import Counter
PALETTES={}
def register(key,name,ref,values,order,seq,div=None,kind='分类'):
    raw=['#'+c for c in values.split()]
    assert all(re.fullmatch('#[0-9A-F]{6}',c) for c in raw)
    assert sorted(order)==list(range(1,len(raw)+1)),key
    def pick(a):
        return [raw[j-1] for j in a]
    P=pick(order)
    # Distinguish traces even when a source palette contains only six or eight colours.
    # For categorical colors preserve all original swatches before cycling the marker and dash encodings.
    PALETTES[key]=dict(cn=name,ref=ref,kind=kind,raw=raw,colors=P,order=order,
                       seq=pick(seq),div=pick(div) if div else [P[0],'#FFFFFF',P[1]])
register('tide','深红与靛蓝','01','A50026 D73027 F46D43 FDAE61 FEE090 E0F3F8 ABD9E9 74ADD1 4575B4 313695',
         [10,1,3,9,4,8,2,7,5,6],[6,7,8,9,10],list(range(1,11)),'发散')
register('prism','青蓝与橙黄','02','0ADFFF 1A9CFC 8488FD 2F3DFA FF5359 FD7E21 FFBB1A FFFF03',
         [4,5,2,6,3,7,1,8],[1,2,4],[4,2,1,8,7,6,5],'分类')
register('coral','珊瑚与海蓝','03a','D73221 E35235 E48070 FCB777 FDE699 FEF4AE 4573B4 6491C1 D2EDF2',
         [7,1,8,3,2,4,5,9,6],[9,8,7],[1,2,3,4,5,6,9,8,7],'分组')
register('mist','橙红与雾蓝','03b','D7312D F2724D FEE395 FEF9B7 ACD2E5 6090C1',
         [1,6,2,5,3,4],[4,5,6],[1,2,3,4,5,6],'发散')
register('wash','朱红与浅蓝','03c','D43325 E45238 EF764F FBB475 FFF2AD F4FAD4 4476B3 7DACD1 B8D7E9',
         [1,7,3,8,4,2,9,5,6],[9,8,7],[1,2,3,4,5,6,9,8,7],'分组')
register('ember','绛红与湖蓝','03d','AB2428 FB8275 F79015 DAA81C 115FA4 82C9FF',
         [5,1,3,6,2,4],[6,5],[1,2,3,4,6,5],'分类')
register('balance','绯红与深海蓝','04','B2182B D6604D F4A582 FDDBC7 D1E5F0 92C5DE 4393C3 2166AC',
         [1,8,2,7,3,6,4,5],[5,6,7,8],list(range(1,9)),'发散')
register('petal','六色 · 极浅','05a','E6DDEC D9E2F2 D8EBE7 FFF9E7 FBE7DA F8E2E3',
         [1,2,3,4,5,6],[4,5,6],[6,5,4,3,2,1],'填充')
register('pastel','六色 · 柔和','05b','BEA5CC 9BB2DE 99CBC1 FFF0C1 F4C09E EDB4B5',
         [1,2,3,4,5,6],[4,5,6],[6,5,4,3,2,1],'填充')
register('bloom','六色 · 明亮','05c','9E78B3 6589CC 6CB4A6 EFD37C EB945B DE7476',
         [2,6,3,1,5,4],[4,3,2],[6,5,4,3,2,1],'分类')
register('fusion','六色 · 浓郁','05d','795190 3961AD 499082 DBB336 D06925 CD3134',
         [2,6,3,5,1,4],[4,3,2],[6,5,4,3,2,1],'分类')
register('mineral','六色 · 深色','05e','543863 274377 326359 987C24 894920 8D2224',
         [2,6,3,4,1,5],[4,3,2],[6,5,4,3,2,1],'分类')
register('spectrum','蓝绿至暖红','06','3288BD 66C2A5 ABDDA4 E6F598 FEE08B FDAE61 F46D43 D53E4F',
         [1,8,2,7,6,3,5,4],[4,3,2,1],list(range(1,9)),'发散')
register('thermal','红黄灰蓝','07','B2182B E34A33 FDAE61 FEE391 F0F2F5 ABD9E9 4393C3 2166AC',
         [8,1,3,7,2,6,4,5],[5,6,7,8],list(range(1,9)),'发散')
assert len(PALETTES)==14 and sum(len(p['raw']) for p in PALETTES.values())==102
# Two rows from reference 5 form an optional 12-channel set.
register('duo','六色双排 · 12 路','05d+c',
         '795190 3961AD 499082 DBB336 D06925 CD3134 9E78B3 6589CC 6CB4A6 EFD37C EB945B DE7476',
         [2,6,3,5,1,4,9,12,8,7,11,10],[8,2],[6,5,10,9,8,2],'组合')
def style_for(k,s,c):
    idx=c['index'];cat=c['cat']
    qualitative='fusion balance ember bloom tide mineral coral spectrum thermal wash prism'.split()
    if k in ('end_label','relative_base','index_lines','phase_lines','async_lines') and s==4:return 'duo'
    if k in ('zoom_dual','multi_style','zoom_stack','multipeak','end_label','focus_context','tracking_board','phase_lines','interval_lines'):
        return dict(zoom_dual='balance fusion tide ember bloom prism',multi_style='fusion spectrum duo duo balance mineral',
                zoom_stack='fusion thermal ember balance mineral prism',multipeak='fusion balance ember bloom tide prism',
                end_label='ember fusion balance bloom tide prism',focus_context='thermal fusion prism balance mineral tide',
                tracking_board='ember balance fusion',phase_lines='balance thermal coral fusion spectrum ember',
                interval_lines='tide ember balance fusion bloom prism')[k].split()[s-1]
    if k in ('profile_ribbons','dose_response','paired_change','event_cycle','interval_compare'):
        return ['balance','fusion','ember','tide','bloom','thermal'][s-1]
    if k in ('gradient_profiles','gradient_boxes','trend_boxes','profile_events','field_comparison','anomaly_band','contour','scatter_zoom','corr_board'):
        return ['tide','balance','thermal','wash','spectrum','coral'][s-1]
    if k in ('calibration_grid','density_fit','density_scatter','frequency_fan'):
        return ['spectrum','tide','thermal','mist','wash','balance'][s-1]
    if k in ('bubble_pairs','class_bubble'):
        return ['prism','duo','tide','spectrum','thermal','balance'][s-1]
    if k=='bubble_fit':
        return ['prism','duo','bloom','spectrum','fusion','balance'][s-1]
    if k in ('raincloud','violin','box_jitter','split_cloud','grouped_bar','stacked_bar','box','pie','donut','waffle','stacked_area','paired_slope'):
        return ['fusion','pastel','balance','bloom','spectrum'][(idx+2*(s-1))%5]
    if k in ('area','treemap','marimekko','percent_stacked'):
        return ['bloom','petal','pastel'][s-1]
    if k in ('correlation','partial_corr','triangular_heatmap','clustermap','correlogram','lead_lag','map_slices','contour_surface','error_field','difference_fill','deviation_table','confusion_pair','residual_map','vector_field','vect_stream','response_surface'):
        return ['balance','tide','thermal','mist','coral','spectrum'][(idx+s-1)%6]
    if k in ('cwt','stft','spectrogram_ridge','spectral_board','surface','order_map','waterfall_spectrum','heatmap','matrix_heatmap','calendar_heatmap','hexbin','hist2d','confusion_matrix','density_contour','heatmap_annotated','matrix_tracks','hyperparam','simultaneous_rank','prob_superiority'):
        return ['balance','coral','thermal','mist','tide','wash'][(idx+s-1)%6]
    if k in ('event_raster','network','arc_links','chord','rank_trace','paired_sources','multi_ci','line_facet') and s>=2:
        return 'duo' if s==3 else 'tide'
    return qualitative[(idx*7+3*(s-1))%len(qualitative)]
