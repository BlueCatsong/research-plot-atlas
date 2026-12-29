"""Metadata, color keys and data contracts used by the two native backends."""
from pathlib import Path
import csv, collections, zlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'Research_Plot_Atlas_v4'
WORK=ROOT/'build'
from .colors import PALETTES,style_for
CATEGORIES={'I':'多源折线与放大','J':'统计估计与区间','K':'复杂组合与诊断'}
SOURCES={r['id']:r for r in csv.DictReader((HERE/'links.csv').open(encoding='utf-8-sig'))}
for row in """zoom|Matplotlib · inset axes|https://matplotlib.org/stable/gallery/subplots_axes_and_figures/zoom_inset_axes.html
lines|Matplotlib · markers|https://matplotlib.org/stable/gallery/lines_bars_and_markers/marker_reference.html
tiles|MathWorks · tiledlayout|https://www.mathworks.com/help/matlab/ref/tiledlayout.html
styles|MathWorks · line properties|https://www.mathworks.com/help/matlab/ref/matlab.graphics.chart.primitive.line-properties.html
stats|SciPy · statistics|https://docs.scipy.org/doc/scipy/reference/stats.html
boot|SciPy · bootstrap|https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
ml|scikit-learn · metrics|https://scikit-learn.org/stable/modules/model_evaluation.html
hist|Matplotlib · statistical plots|https://matplotlib.org/stable/gallery/statistics/index.html
zoommat|MathWorks · axes|https://www.mathworks.com/help/matlab/ref/axes.html
colmap|Matplotlib · color maps|https://matplotlib.org/stable/users/explain/colors/colormaps.html""".splitlines():
    k,n,u=row.split('|')
    SOURCES[k]=dict(id=k,source=n,url=u,how_used='Public documentation / further reading')
CHARTS={}
for r in csv.DictReader((HERE/'base.csv').open(encoding='utf-8-sig')):
    cat=r['category']
    CATEGORIES[cat]=r['category_cn']
    key=r['chart_id']
    CHARTS[key]=dict(key=key,cat=cat,cn=r['chart_cn'],en=r['chart_en'],use=r['application'],urls=r['reference_urls'].split('; '))
extra=(HERE/'reference.tsv').read_text(encoding='utf8').splitlines()
REFERENCE_KEYS={line.split('|')[0].split()[1] for line in extra}
for line in (HERE/'new.tsv').read_text(encoding='utf8').splitlines()+extra:
    cat,rest=line.split(' ',1);key,cn,en,use=rest.split('|')
    assert key not in CHARTS
    links={'A':'mpltypes tiles','B':'lines styles','C':'hist stats','D':'stats colmap','E':'ml skl','F':'signal matlab','G':'mpl matlab','H':'zoom tiles','I':'lines styles','J':'stats hist','K':'tiles mpl'}[cat]
    if any(x in key for x in ['zoom','dropout','log_tail']):links='zoom zoommat'
    if key in ['paired_boot','bootstrap_dist','shift_function','simultaneous_rank']:links='boot stats'
    if key in ['model_board','confusion_pair','learn_board']:links='ml tiles'
    CHARTS[key]=dict(key=key,cat=cat,cn=cn,en=en,use=use,urls=[SOURCES[l]['url'] for l in links.split()])
assert len(CHARTS)==256
CHARTS['umap'].update(use='用固定种子从六维合成特征计算 UMAP 嵌入，展示类间结构')
CHARTS['shap'].update(use='独立均值基线下线性模型的加性归因')
CHARTS['confidence_band'].update(use='重复实验逐点 95% t 区间')
CHARTS['dot_interval'].update(use='均值和逐组 95% t 置信区间')
CHARTS['significance'].update(use='两独立样本 Welch 双侧检验，在括号处标明实际 p 值')
CHARTS['fan_chart'].update(use='多次轨迹的中央 50%、80% 与 95% 样本范围')
for i,(k,v) in enumerate(CHARTS.items()):
    v['count']=6 if v['cat']=='I' or k in REFERENCE_KEYS else 3
    v['index']=i
    v['id']=v['cat']+f"{sum(1 for q in list(CHARTS.values())[:i+1] if q['cat']==v['cat']):02d}"
    v['tags']=[]
    if k=='event_cycle' or any(t in k for t in ['zoom','dropout','log_tail','roc_zoom','tracking_board','impact_board','spectrum_peaks']):v['tags'].append('局部放大')
    if v['cat']=='I' or k in ('multiline','marker_line','stacked_timeseries','horizon','ribbon_forecast','bode_multi','slope','confidence_band','roc','pr','parallel','stacked_timeseries','bode','time_dist','tracking_board','impact_board','robustness_board'):v['tags'].append('多源折线')
    if v['cat'] in 'CJ' or k in 'density_fit calibration_grid bubble_pairs trend_boxes dot_interval group_interval error_bar bland_altman cv_folds corr_board interval_lines multi_ci ecdf_band confidence_band'.split():v['tags'].append('统计图')
    if v['cat'] in 'K' or k in 'interval_compare event_cycle matrix_tracks zoom_stack joint marginal_box pairplot correlogram roc_zoom reliability_hist residual_map small_multiples spectrum_time_combo qq_residual bode_multi bode upset clustermap time_dist paired_boot relative_base align_peak line_facet slope_track'.split():v['tags'].append('多面板')
    if k in 'event_cycle frequency_fan calibration_grid anomaly_band profile_events field_comparison density_fit zoom_dual zoom_stack multipeak end_label threshold_window cross_lines line_gaps align_peak phase_lines dropout_zoom spectrogram_ridge step_specs bode_multi campbell scatter_zoom significance roc_zoom pr_iso ecdf_delta impact_board tracking_board spectrum_peaks map_slices residual_board learn_board corr_board relative_base log_tail'.split():v['tags'].append('局部标注')
    if k in 'interval_compare profile_ribbons dose_response paired_change interval_lines multi_ci confidence_band paired_boot shift_function mean_ci_raw ecdf_band bootstrap_dist meta_forest wilson_rate pi_ci forest dot_interval binned_scatter'.split():v['tags'].append('区间估计')
    if k in 'surface surface_mesh scatter3d trajectory3d waterfall_spectrum contour_surface'.split():v['tags'].append('三维')
    if k in ("""bubble density_scatter hexbin correlation triangular_heatmap bubble_corr matrix_heatmap
               density_contour hist2d confusion shap feature_corr hyperparam stft cwt phase surface
               contour quiver streamline error_field calendar_heatmap contour_surface residual_map
               prob_superiority simultaneous_rank spectral_board map_slices event_board deviation_table
               lead_lag lissajous partial_corr order_map spectrogram_ridge vect_stream gradient_profiles
               frequency_fan calibration_grid field_comparison profile_events density_fit anomaly_band""".split()):
        v['tags'].append('带色条')
    if k in ('profile_ribbons','dose_response','gradient_profiles','frequency_fan','interval_compare','gradient_boxes','paired_change','trend_boxes','calibration_grid','bubble_pairs','class_bubble','density_fit','anomaly_band','field_comparison','profile_events','event_cycle'):
        v['urls']=[SOURCES[l]['url'] for l in ('stats tiles' if v['cat']=='J' else 'lines zoom' if v['cat']=='I' else 'colmap tiles').split()]
SOURCES['nature']['how_used']='Further reading only. Official website responded HTTP 503 on 2026-12-25. No requirements inferred.'
for row in [('ieee-size','IEEE Author Center · Resolution and Size','resolution-and-size'),
            ('ieee-formats','IEEE Author Center · File Formatting','file-formatting')]:
    k,n,slug=row
    SOURCES[k]=dict(id=k,source=n,url='https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/'+slug+'/',how_used='Format, font and size guidance, checked 2026-12-25')
def seed(k,s):
    return zlib.crc32(f'Atlas-v2/{k}/{s}'.encode()) & 0x7fffffff
def palette(k,s):
    return style_for(k,s,CHARTS[k])
if __name__=='__main__':
    print(collections.Counter(r['cat'] for r in CHARTS.values()),sum(c['count'] for c in CHARTS.values()))
