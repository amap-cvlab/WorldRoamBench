"""View-aware composite reporting over an explicit requested-case manifest."""
from ._protocol import PHYSICS_3D_PROTOCOL
from statistics import fmean
from .results import Result,summarize
_METRICS={'action':('action',None),'visual':('visual',None),'visual.video':('visual',None),
          'memory':('memory',None),'physics.fpv':('physics','mechanics'),
          'physics.tpv':('physics','mechanics'),'physics.optics':('physics','optics'),
          'physics.3d':('physics','3d')}
def aggregate_benchmark(results,manifest,*,controls=None):
    rows=[r if isinstance(r,Result) else Result(**r) for r in results]
    expected={};logical=set()
    for entry in manifest:
        key=(entry['case_id'],entry['metric']);view=entry['perspective']
        if key in expected:raise ValueError('Duplicate expected result')
        if entry['metric'] not in _METRICS:raise ValueError('Unsupported report metric')
        if view not in ('first_person','third_person'):raise ValueError('Unsupported report view')
        dimension,domain=_METRICS[entry['metric']]
        logical_key=(entry['case_id'],dimension)
        if logical_key in logical:raise ValueError('Multiple final scores for the same case/dimension')
        logical.add(logical_key);expected[key]=(view,dimension,domain)
    actual={(r.case_id,r.metric):r for r in rows}
    if len(actual)!=len(rows):raise ValueError('Duplicate result')
    if set(actual)-set(expected):raise ValueError('Unrequested result in report')
    summary=summarize(rows,expected=list(expected))
    protocols={r.provenance.get('protocol','physics-v7-roi2th') for r in rows
               if r.metric=='physics.3d' and r.status in ('scored','invalid')}
    if PHYSICS_3D_PROTOCOL in protocols and len(protocols)>1:
        raise ValueError('Cannot mix 3D protocols in one benchmark report')
    views={}
    for view in ('first_person','third_person'):
        keys=[key for key,value in expected.items() if value[0]==view]
        if not keys:continue
        selected=[actual[key] for key in keys if key in actual]
        coverage=summarize(selected,expected=keys)
        buckets={};domains={}
        for result in selected:
            if result.status!='scored':continue
            _,dim,domain=expected[(result.case_id,result.metric)]
            if domain:domains.setdefault(domain,[]).append(result.score)
            else:buckets.setdefault(dim,[]).append(result.score)
        domain_scores={name:fmean(values) for name,values in domains.items()}
        optics=[r for r in selected if r.metric=='physics.optics' and r.status=='scored']
        paper_optics=[r for r in optics if r.provenance.get('protocol')=='fpv-optics-0818-v2']
        if paper_optics:
            if len(paper_optics)!=len(optics) or view!='first_person':
                raise ValueError('Cannot mix optical protocols in one view/domain')
            from .eval_pipelines.optics_0818 import aggregate_0818
            domain_scores['optics']=aggregate_0818([(r.provenance['segment'],r.score) for r in optics])['score']
        dimensions={name:fmean(values) for name,values in buckets.items()}
        dimensions['physics']=fmean(domain_scores.values()) if domain_scores else None
        for name in ('action','visual','memory'):dimensions.setdefault(name,None)
        complete=coverage['complete']
        score=fmean(dimensions.values()) if complete and all(v is not None for v in dimensions.values()) else None
        control_report=None
        if view=='third_person':
            if controls is None:
                complete=False;score=None
                control_report={'complete':False,'reason':'Explicit control cohort required'}
            else:
                ids=controls['expected_case_ids'];values=controls['values']
                if not ids or len(ids)!=len(set(ids)):raise ValueError('A nonempty unique control cohort is required')
                if set(values)-set(ids):raise ValueError('Unexpected control case')
                if any(value not in (0,1) for value in values.values()):raise ValueError('Control decisions must be 0 or 1')
                control_complete=set(values)==set(ids)
                rate=sum(values.values())/len(ids) if control_complete else None
                control_report={'complete':control_complete,'expected':len(ids),'reported':len(values),
                                'passed':sum(values.values()),'rate':rate,
                                'cohort':controls.get('cohort','explicit_case_ids')}
                if not control_complete:complete=False;score=None
                elif score is not None:score*=rate
        views[view]={'score':score,'dimensions':dimensions,'physics_domains':domain_scores,
                     'coverage':coverage,'control':control_report,'complete':complete}
    profile=('wrb-fpv-optics0818-other-physics0925' if any(r.provenance.get('protocol')=='fpv-optics-0818-v2' for r in rows) else 'wrb-selected-0925')
    if PHYSICS_3D_PROTOCOL in protocols:profile+='-3d-initial-frame-v1'
    return {'schema_version':1,'scope':'declared_requested_cases','leaderboard_eligible':False,
            'profile':profile,'physics_3d_protocol':next(iter(protocols)) if len(protocols)==1 else None,'complete':summary['complete'] and all(v['complete'] for v in views.values()),
            'weights':dict.fromkeys(['action','visual','physics','memory'],.25),'views':views,
            'formula_reference':'https://arxiv.org/html/2606.31672v5#S3.SS6'}
