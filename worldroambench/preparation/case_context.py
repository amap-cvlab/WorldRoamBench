"""Create case-bound evaluator inputs from the external bank and Metainfo."""
import json,shutil,uuid
from pathlib import Path
from ..dataset import CaseBank
from ..artifacts import file_sha256
from ..eval_pipelines._physics_compass import keys_to_compass_action

def _duration_actions(schedule,n_steps):
    total=sum(max(1e-6,float(a.get('duration',1))) for a in schedule)
    keys=[]
    for action in schedule:
        count=max(1,int(round(float(action.get('duration',1))/total*n_steps)))
        keys.extend([action['keys']]*count)
    return keys

def prepare_case_context(base_bank,metainfo,case_id,destination,*,metric,n_steps=None,
                         alignment=None,actions_file=None):
    bank=CaseBank(base_bank,metainfo);case=bank.get(case_id)
    view='first_person' if case.perspective=='1st_data' else 'third_person'
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    if metric.startswith('physics.') and case.group!='physics':raise ValueError('Case is not Physics')
    if metric in ('action','visual','visual.video') and case.group!='action_vision':raise ValueError('Case is not Action/Vision')
    if metric=='memory' and case.group!='memory':raise ValueError('Case is not Memory')
    context={'case_id':case_id,'perspective':view,'metadata':case.metadata,'scene':case.scene,
             'legacy_scene_type':'Landscape' if case.scene=='Nature' else case.scene}
    labels=None;keys=None
    if metric=='physics.fpv':
        if view!='first_person':raise ValueError('FPV case required')
        annotation=case.evaluation
        if not annotation:
            raise ValueError('FPV mechanics requires complete Metainfo revision 20261009 or later')
        if not isinstance(n_steps,int) or n_steps<=0:raise ValueError('Native pose count n_steps is required')
        params={key:annotation[key] for key in ['case_class','source_generation','w_fraction','c_native']}
        if annotation['source_generation']=='v4':
            frames=annotation['frame_keys']
            keys=[frames[min(len(frames)-1,int(i*len(frames)/n_steps))] for i in range(n_steps)]
            params['first_keys']=annotation['first_keys']
            if annotation['case_class']=='A':params['expected_lateral_sign']=annotation['expected_lateral_sign']
        else:
            keys=_duration_actions(annotation['schedule'],n_steps)
            first=[]
            for action in annotation['schedule']:
                if not first:first=action['keys']
            params['first_keys']=first
        labels=['no_op' if item is None else keys_to_compass_action(item) for item in keys]
        context.update(actions=labels,params=params)
    elif metric in ('physics.tpv','physics.optics'):
        category=case.metadata.get('category') or case.metadata.get('taxonomy',{}).get('category') or case.metadata.get('taxonomy_category')
        if metric=='physics.tpv':
            details=case.source.get('details',{})
            annotations=Path(metainfo)/'provenance/physics_case_annotations.json'
            if details.get('source_suite')=='physics_v3' and annotations.exists():
                overrides=json.loads(annotations.read_text())['values'].get('CAT_OVERRIDE',{})
                legacy_id=details.get('old_name') or details.get('source','').split('/')[-1]
                category=overrides.get(legacy_id,category)
            category={'terrain_deformation':'deformation'}.get(category,category)
            if category not in {'clipping','collision','deformation','gravity','terrain_following'}:
                raise ValueError('Unsupported TPV mechanics category')
            context.update(category=category,description=case.metadata.get('description',''))
        else:
            if category not in {'reflection','occlusion','shadow'}:raise ValueError('Unsupported optics category')
            context['category']=category
            if view=='first_person':
                suite=case.source.get('details',{}).get('source_suite')
                segment={'physics_v4':'v4_new','physics_v3':'v3_reuse'}.get(suite)
                if segment:context['optics_segment']=segment
    elif metric in ('action','memory'):
        if actions_file:
            source=json.loads(Path(actions_file).read_text())
            if not isinstance(source.get('actions'),list) or any('duration' in a for a in source['actions']):
                raise ValueError('Legacy per-frame actions required; choose explicit alignment for schedules')
            keys=[a['keys'] for a in source['actions']]
            alignment='legacy_per_frame_v1'
        else:
            if alignment!='duration_round_v1' or not isinstance(n_steps,int) or n_steps<=0:
                raise ValueError('Declare duration_round_v1 and n_steps, or provide legacy per-frame actions')
            keys=_duration_actions(case.schedule,n_steps)
        labels=[keys_to_compass_action(item) for item in keys]
    elif metric not in ('visual','visual.video','physics.3d'):
        raise ValueError('Unknown case-context metric')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    (staging/'context.json').write_text(json.dumps(context,indent=2,ensure_ascii=False))
    shutil.copyfile(case.first_frame,staging/'first_frame.png')
    shutil.copyfile(case.assets/'metadata.json',staging/'metadata.json')
    if (case.assets/'subject_mask.png').exists():shutil.copyfile(case.assets/'subject_mask.png',staging/'subject_mask.png')
    if (case.assets/'gt_bank').is_dir():(staging/'gt_bank').symlink_to(case.assets/'gt_bank',target_is_directory=True)
    if labels is not None:
        (staging/'actions.json').write_text(json.dumps({'schema_version':1,'kind':'action_labels',
            'case_id':case_id,'perspective':view,'alignment':alignment or 'physics_native_v4',
            'labels':labels,'actions':[{'action_id':i,'keys':item or []} for i,item in enumerate(keys)]},indent=2))
    artifact={'schema_version':1,'kind':'case_context','case_id':case_id,'metric':metric,
              'bank_catalog_sha256':file_sha256(Path(metainfo)/'cases.json'),
              'files':{p.name:file_sha256(p) for p in staging.iterdir() if p.is_file()}}
    (staging/'artifact.json').write_text(json.dumps(artifact,indent=2))
    staging.rename(destination)
    return artifact
