"""Fourth-edition chart metadata. Importing this module performs no writes."""
from pathlib import Path
import json,copy
from .. import catalog as base
HERE=Path(__file__).resolve().parent
ROOT=base.ROOT
OUT=base.OUT
CHARTS=copy.deepcopy(base.CHARTS)
SOURCES=copy.deepcopy(base.SOURCES)
SIZES={}
REF=json.loads((HERE/'reference.json').read_text(encoding='utf8'))
for ref,info in REF.items():
    uri=info['read']
    if 'raw.githubusercontent' in uri:
        name='/'.join(uri.split('/')[3:5])
        url='https://github.com/'+name
    else:
        name=uri.split('/')[2]+' / '+ref
        url=uri
    info.update(url=url,name=name)
USED={}
COMPARE=[]
for group in ('compare','expand'):
    file=HERE/f'{group}.tsv'
    if not file.is_file():continue
    for row in file.read_text(encoding='utf8').splitlines():
        if not row or row.startswith('#'):continue
        id,k,cn,en,use,sources,size,tags=row.split('|')
        if k in CHARTS:assert CHARTS[k]['id']==id
        else:
            assert not any(v['id']==id for v in CHARTS.values())
            CHARTS[k]=dict(key=k,id=id,index=len(CHARTS),cat=id[0],tags=[],count=6)
        item=CHARTS[k]
        if group=='compare':
            item['count']=6
            COMPARE.append(k)
        labels=(['类别对比'] if id[0]=='A' else [])+tags.split()
        item.update(cn=cn,en=en,use=use,tags=list(dict.fromkeys(labels+item['tags'])),urls=[REF[r]['url'] for r in sources.split()])
        USED[k]=sources.split()
        SIZES[k]=tuple(map(float,size.split()))
for r in dict.fromkeys(i for refs in USED.values() for i in refs):
    info=REF[r]
    if info['url'] not in [v['url'] for v in SOURCES.values()]:
        SOURCES['ref_'+r]=dict(id='ref_'+r,source=info['name'],url=info['url'],how_used='Visual method only. Independent MATLAB and Python implementation.')
BYID={v['id']:k for k,v in CHARTS.items()}
PICKS={k:4 for k in COMPARE}
PICKS.update(radar=6,radar_delta=6,radar_band=4,radar_facets=4,radar_target=5,radial_groups=6,ring_heatmap=6,group_interval=6,parallel=5,dumbbell=4,bar=4,grouped_bar=6,triangular_heatmap=2,bubble_corr=3,confusion=2,cv_folds=3,network=3,chord=2,arc_links=2,step_plot=3,interval_timeline=3,polar=3,campbell=2,fft=2,step_response=2,rank_trace=3,simultaneous_rank=3)
for k,n in PICKS.items():
    assert 1<=n<=CHARTS[k]['count']
    CHARTS[k]['pick']=n
for k,c in CHARTS.items():
    if c['cat']=='A' and k in base.CHARTS:c['alias']=base.CHARTS[k]['cn']
    if k in ['radar','radar_facets','radar_band','radar_delta','radar_target']:c['alias']='雷达图 雷达对比 蜘蛛图 多源对比 radar spider'
    if k in base.CHARTS and k in SIZES:
        c['alias']=' '.join(dict.fromkeys([c.get('alias',''),base.CHARTS[k]['cn'],base.CHARTS[k]['en']])).strip()

def prepare(py,mt):
    py=py.replace('threshold=None, grid=False','threshold=None, names=None, groups=None, reference=None, grid=False')
    mt=mt.replace('o.threshold=[];','o.threshold=[]; o.names={}; o.groups={}; o.reference=[];')
    return py,mt
def select(args):
    if not args:return list(SIZES)
    ids=[v.upper() for x in args for v in x.split(',')]
    return [k for k in SIZES if k.upper() in ids or CHARTS[k]['id'] in ids or CHARTS[k]['cat'] in ids]
