"""Assemble small, readable and independent Python/MATLAB files from shared recipes."""
from .catalog import *
from pathlib import Path
import numpy as np
import io, re, json, textwrap, sys, hashlib, os
import black
SUP=HERE/'support'
def parse(files):
    recipes={}
    for file in sorted(files):
        content=file.read_text(encoding='utf8')
        if not content.strip():continue
        for section in re.split(r'^@@ ',content,flags=re.M)[1:]:
            keys,body=section.strip().split('\n',1)
            parts=re.split(r'^%%\s*$',body,flags=re.M)
            if len(parts)!=2:raise ValueError((file,keys,len(parts)))
            for k in keys.split():
                assert k not in recipes,(k,file)
                recipes[k]=[textwrap.dedent(v).strip() for v in parts]
    return recipes
def q(st):
    return "'"+st.replace("'","''")+"'"
def cell(st):
    return '{'+','.join(q(v) for v in st)+'}'
def store(p,v):
    if p.is_file() and p.read_bytes()==v.encode('utf8'):return
    p.write_text(v,encoding='utf8',newline='\n')
def helpers(code,book,i):
    nested,flat=[],[]
    used=set()
    while True:
        prior=len(used)
        for k,v in book.items():
            label=k.lstrip('^')
            if k in used or not v[i]:continue
            if re.search(r'\b'+label+r'\s*\(',code):
                (nested if i and k.startswith('^') else flat).append(v[i])
                used.add(k)
                code+='\n'+v[i]
        if len(used)==prior:break
    return '\n\n'.join(flat),textwrap.indent('\n\n'.join(nested),' '*4)
def generate(want, edition, *, output, updated):
    OUT, CHARTS = edition.OUT, edition.CHARTS
    if not (OUT/'data_dictionary.json').exists():
        raise FileNotFoundError('Missing data_dictionary.json')
    recipes=parse((HERE/'recipes').glob('*.plot'))
    support=parse(SUP.glob('*.hplot'))
    if updated:
        recipes.update(parse((edition.HERE/'recipes').glob('*.plot')))
        support.update(parse((edition.HERE/'support').glob('*.hplot')))
    metadata=json.loads((OUT/'data_dictionary.json').read_text(encoding='utf8'))
    for ext in ('python','matlab'): (output/ext).mkdir(exist_ok=True)
    rawpy=(SUP/'demo.pyt').read_text(encoding='utf8')
    rawm=(SUP/'demo.mt').read_text(encoding='utf8')
    if updated:
        rawpy,rawm=edition.prepare(rawpy,rawm)
    def hexcodes(v):
        return ''.join(x[1:] for x in v)
    mpl='\n'.join(f"        case '{k}', hex='{hexcodes(v['raw'])}'; order=[{' '.join(map(str,v['order']))}]; seq='{hexcodes(v['seq'])}'; diverging='{hexcodes(v['div'])}';" for k,v in PALETTES.items())
    ppl=repr({k:v['raw'] for k,v in PALETTES.items()})
    channels=repr({k:(v['order'],v['seq'],v['div']) for k,v in PALETTES.items()})
    for k in recipes:assert k in CHARTS,k
    wanted={k for k,v in CHARTS.items() if not want or k in want or v['cat'] in want}
    count=0
    for k,info in CHARTS.items():
        if k not in recipes or k not in wanted:continue
        body=recipes[k]
        data=metadata[k]
        scenarios='\n'.join(f"  {i+1:02d}  {row['name']}   /   {row['palette']}   ·   {row['note']}" for i,row in enumerate(data))
        multi='多面板' in info['tags'] or k in 'grouped_box raincloud split_cloud dual_axis slope_track drift_board small_multiples horizon stacked_timeseries step_specs'.split()
        size=(8.45,5.85) if multi else (7.35,4.64)
        if k in 'line_facet pairplot correlogram clustermap stack_timeseries stacked_timeseries'.split():size=(8.65,6.86)
        if k in 'polar polar_hist radar chord network pie donut sunburst ternary rad_box'.split():size=(6.0,5.32)
        if info['cat']=='I' and not multi:size=(8.2,4.92)
        if k in 'zoom_dual zoom_stack inset_zoom log_tail dropout_zoom'.split():size=(8.95,5.42)
        if k in 'model_board residual_board corr_board learn_board confusion_pair grouped_trade tracking_board ablation_board map_slices'.split():size=(9.05,6.3)
        if k in 'confusion_pair'.split():size=(10.3,4.1)
        serif=info['cat'] in ('A','B','I','F') or k in ('calibration_grid','density_fit','frequency_fan')
        if k in ('calibration_grid','profile_events','bubble_pairs','field_comparison','method_agreement','density_by_group','trend_boxes','joint_density_fit','bias_spread','feature_alignment'):
            size=(9.65,7.24)
        if k in ('gradient_profiles','profile_ribbons','frequency_fan','gradient_boxes','dose_response','interval_compare','paired_change','quantile_fan','density_fit','event_cycle'):
            size=(8.55,5.5)
        if edition and k in edition.SIZES:
            size=edition.SIZES[k]
            serif=False
        kw={'FONT':('Times New Roman' if serif else 'Arial'),'KEY':k,'COUNT':str(len(data)),'CN':info['cn'],'EN':info['en'],'USE':info['use'],'URL':'  ·  '.join(info['urls']),'SIZE':str(size)[1:-1],'MSIZE':' '.join(str(round(n*99)) for n in size)}
        def fill(code,i,more):
            common,nested=helpers(body[i],support,i)
            for key,val in dict(**kw,HELP=common,NEST=nested,**more).items():code=code.replace('@'+key+'@',val)
            return code
        contents=[(OUT/'data'/k/f'{s:02}.csv').read_text(encoding='utf8') for s in range(1,len(data)+1)]
        pybody=body[0]
        if k in {'field_comparison','tracking_board','paired_boot','step_specs','spectrum_peaks','spectral_board','hazard_steps','km_censored'}:
            pybody+="\n# Allow for the two adjacent tick labels at the lower-left corner.\nfor axis in f.axes:\n    if not hasattr(axis,'_colorbar'):axis.tick_params(axis='x',which='major',pad=6.5)"
        pysrc=fill(rawpy,0,dict(PALETTES=ppl,CHANNELS=channels,CASES=scenarios,META=repr(data),BODY=textwrap.indent(pybody,' '*8)))
        if '三维' in info['tags']:
            # Include XYZ labels explicitly. Axes3D omits some of them from its tight bounding box.
            pysrc=pysrc.replace('fig.savefig(target,facecolor=', """axes3 = [ax for ax in fig.axes if hasattr(ax, "zaxis")]
        extra = fig.get_default_bbox_extra_artists() + [v.label for ax in axes3 for v in (ax.xaxis,ax.yaxis,ax.zaxis)]
        fig.savefig(target,bbox_extra_artists=extra,facecolor=""")
        pysrc=pysrc.replace('@DATA@','"""DUMMY_DATA"""')
        try:
            pysrc=black.format_str(pysrc,mode=black.Mode(line_length=99,skip_source_first_line=False,magic_trailing_comma=True))
        except Exception as err:
            print('Bad Python',k)
            raise
        target=re.search('"""DUMMY_DATA"""',pysrc)
        assert target
        pysrc=pysrc.replace(target[0],',\n'.join('"""'+v+'"""' for v in contents))
        compile(pysrc,k+'.py','exec')
        store(output/'python'/f'atlas_{k}.py',pysrc)
        marr=[]
        for i,(row,val) in enumerate(zip(data,contents),1):
            arr=val.strip().split('\n')[1:]
            marr.append(f"    case {i}  % {row['name']}\n        h={cell(row['h'])};\n        xl={q(row['x'])}; yl={q(row['y'])}; pal={q(row['palette'])};\n        D=[\n"+'\n'.join('        '+line.replace(',',' ')+';' for line in arr)+'\n        ];')
        msrc=fill(rawm,1,dict(PALETTES=mpl,CASES='\n'.join('% '+x for x in scenarios.splitlines()),BODY=body[1],DATA='\n'.join(marr)))
        store(output/'matlab'/f'atlas_{k}.m',msrc)
        count+=1
    print('Built',count,'types. Missing',len(wanted-set(recipes)))
    if len(wanted-set(recipes))<40:print(' '.join(sorted(wanted-set(recipes))))
if __name__=='__main__':raise SystemExit('Use python -m source.rebuild --help')
