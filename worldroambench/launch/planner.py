"""Build a fixed-protocol run plan from a numbered video submission."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from ..configuration import validate_fields
from ..dataset import CaseBank
from ..submission import scan_submission, submission_id


def build_plan(deployment_file, submission_dir, output_dir, *, mode='end-to-end', cases=None):
    path=Path(deployment_file).resolve();d=json.loads(path.read_text())
    validate_fields(d,('schema_version','assets','weights','runtimes','platform','vlm','artifacts_dir','cache_index'),context='deployment')
    if d.get('schema_version')!=1:raise ValueError('Unsupported deployment schema')
    if mode not in ('end-to-end','evaluate-only'):raise ValueError('Unsupported evaluation mode')
    def resolve(value):
        p=Path(value);return str((p if p.is_absolute() else path.parent/p).resolve())
    validate_fields(d['assets'],('base_bank','metainfo','visual_weights'),context='deployment assets')
    validate_fields(d.get('vlm',{}),('base_url',),context='deployment VLM')
    validate_fields(d.get('runtimes',{}),('models','megasam','vipe','memory'),context='deployment runtimes')
    validate_fields(d.get('weights',{}),('megasam','dav3','hf_cache','torch_cache','segformer','sam2','torch_home','ptv3'),context='deployment weights')
    assets={k:resolve(v) for k,v in d['assets'].items()}
    bank=CaseBank(assets['base_bank'],assets['metainfo'])
    by_id={submission_id(cid):cid for cid in bank.case_ids()}
    if len(by_id)!=len(bank.case_ids()):raise ValueError('Catalog contains ambiguous numbered IDs')
    videos=scan_submission(submission_dir)
    selected=sorted({submission_id(c) for c in cases} if cases else set(videos))
    if not selected:raise ValueError('No submission videos selected')
    for key in selected:
        if key not in by_id:raise ValueError('Unknown catalog ID: '+key)
        if key not in videos:raise ValueError('Missing submission video: '+key)
    needs_memory = any(by_id[key].startswith('memory/') for key in selected)
    if mode == 'end-to-end' and needs_memory:
        if d.get('platform','cuda') == 'rocm':
            raise ValueError('Full Memory preparation is not supported on ROCm: PTv3 requires CUDA 12.4 / PyTorch 2.6. Use prepared Memory artifacts for evaluate-only.')
        if not d.get('runtimes',{}).get('memory') or not d.get('weights',{}).get('ptv3'):
            raise ValueError('Memory preparation requires runtimes.memory and weights.ptv3; run setup.sh --profile all first.')
        for value in [d['runtimes']['memory'],d['weights']['ptv3']]:
            if not Path(resolve(value)).is_file():raise FileNotFoundError(resolve(value))
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    def save(p,value):
        p.parent.mkdir(parents=True,exist_ok=True);text=json.dumps(value,indent=2)
        if p.exists() and p.read_text()!=text:raise FileExistsError('Use a fresh output directory: '+str(p))
        p.write_text(text)
    if mode=='evaluate-only' and d.get('cache_index'):
        index_path=Path(resolve(d['cache_index']));index=json.loads(index_path.read_text())
        if index.get('schema_version')!=1:raise ValueError('Unsupported cache index')
        jobs=[]
        for source in index['jobs']:
            if source['case_id'] not in by_id.values():raise ValueError('Cache index contains an unknown case')
            key=submission_id(source['case_id'])
            if key not in selected:continue
            job=deepcopy(source)
            job['inputs']={k:str((Path(v) if Path(v).is_absolute() else index_path.parent/v).resolve()) for k,v in job['inputs'].items()}
            job['inputs']['video']=videos[key];jobs.append(job)
        absent=set(selected)-{submission_id(j['case_id']) for j in jobs}
        if absent:raise ValueError('Cache index has no jobs for: '+', '.join(sorted(absent)))
        plan=dict(schema_version=1,mode=mode,output_dir=str(out/'evaluation'),assets=assets,jobs=jobs,preparations=[])
        save(out/'run.json',plan);return out/'run.json'
    if mode=='evaluate-only' and not d.get('artifacts_dir'):raise ValueError('evaluate-only requires artifacts_dir or cache_index')
    artifact_root=Path(resolve(d['artifacts_dir'])) if mode=='evaluate-only' else out/'artifacts'
    weights={k:resolve(v) for k,v in d.get('weights',{}).items()}
    # Preserve venv executable symlinks: resolving them selects the base environment.
    runtimes={k:str((Path(v) if Path(v).is_absolute() else path.parent/v).absolute())
              for k,v in d.get('runtimes',{}).items()}
    runtime=lambda name:runtimes.get(name,sys.executable)
    backend_root=Path(__file__).resolve().parents[2]/'third_party'
    vipe_tree=backend_root/'vipe'
    platform=d.get('platform','cuda')
    if platform not in ('cuda','rocm'):raise ValueError('platform must be cuda or rocm')
    endpoint=d.get('vlm',{}).get('base_url')
    jobs=[];preps=[]
    for key in selected:
        cid=by_id[key];case=bank.get(cid);video=videos[key];work=artifact_root/key
        view='first_person' if case.perspective=='1st_data' else 'third_person'
        context=work/'context'
        def prep(name,kind,inputs,destination,config=None,env='models'):
            if mode!='end-to-end':return
            recipe=out/'recipes'/key/(name+'.json')
            inputs={k:str(v) for k,v in inputs.items()}
            save(recipe,dict(schema_version=1,kind=kind,inputs=inputs,output=str(destination),config=config or {}))
            preps.append(dict(name=key+'-'+name,case_id=cid,argv=[runtime(env),'-m','worldroambench','prepare','--config',str(recipe)],
                inputs=dict({k:v for k,v in inputs.items() if k!='runtime_cache'},recipe=str(recipe)),outputs=[str(destination)],timeout_seconds=7200))
        def job(metric,inputs,config=None):
            jobs.append(dict(case_id=cid,metric=metric,inputs=dict(video=video,**{k:str(v) for k,v in inputs.items()}),config=config or {}))
        def make_pose():
            pose=work/'pose'
            prep('pose','pose.megasam_dav3',dict(video=video,source_tree=backend_root/('mega-sam-rocm' if platform=='rocm' else 'mega-sam'),
                megasam_checkpoint=weights['megasam'],dav3_weights=weights['dav3'],dav3_source=backend_root/'depth-anything-3'),pose,env='megasam')
            return pose
        def make_context(metric,geometry=None):
            inputs=dict(base_bank=assets['base_bank'],metainfo=assets['metainfo'],video=video)
            if geometry:inputs['geometry']=str(geometry)
            config=dict(case_id=cid,metric=metric)
            if metric in ('action','memory'):config['alignment']='duration_round_v1'
            prep('context','case.context',inputs,context,config)
        def vlm_config(**extra):
            if not endpoint:raise ValueError('Deployment vlm.base_url is required for '+cid)
            return dict(execution_mode='live',base_url=endpoint,**extra)
        if case.group=='action_vision':
            pose=make_pose();make_context('action',pose/'dense_geometry')
            visual=work/'visual';prep('visual','visual.scores',dict(video=video,weights=assets['visual_weights']),visual)
            job('action',dict(geometry=pose/'dense_geometry',actions=context/'actions.json'),dict(pose_source='megasam_dav3',perspective=view))
            job('visual',dict(scores=visual/'scores.json'))
        elif case.group=='memory':
            vipe=work/'vipe'
            prep('vipe','pose.vipe',dict(video=video,source_tree=vipe_tree,hf_cache=weights['hf_cache'],torch_cache=weights['torch_cache'],runtime_cache=work/'runtime-cache'),vipe,env='vipe')
            make_context('memory',vipe/'geometry')
            native=vipe/'pose'/(Path(video).stem+'.npz');turning=work/'turning.json'
            prep('turning','memory.turning_point',dict(pose=native,actions=context/'actions.json',video=video),turning)
            inputs=dict(vipe_directory=vipe,video=video,turning_point=turning,segformer_weights=weights['segformer'],ptv3_checkpoint=weights.get('ptv3',''))
            final=dict(scene=work/'scene');config=dict(perspective=view)
            if view=='third_person':
                masks=work/'scene-masks';subject_mask=context/'subject_mask.png'
                prep('masks','memory.scene_masks',dict(pose=native,turning_point=turning,video=video,subject_mask=subject_mask,checkpoint=weights['sam2']),masks)
                inputs.update(subject_mask=subject_mask,subject_masks_directory=masks)
                prep('control','memory.control',dict(video=video,subject_mask=subject_mask,checkpoint=weights['sam2']),work/'control')
                prep('subject','memory.subject_crops',dict(video=video,subject_mask=subject_mask,checkpoint=weights['sam2']),work/'subject')
                final.update(control=work/'control/control.json',subject_crops=work/'subject');config.update(vlm_config())
            prep('scene','memory.scene',inputs,work/'scene',dict(scene_type='Landscape' if case.scene=='Nature' else case.scene,perspective=view),env='memory')
            job('memory',final,config)
        else:
            category=case.metadata.get('category') or case.metadata.get('taxonomy',{}).get('category') or case.metadata.get('taxonomy_category')
            if (case.assets/'gt_bank').is_dir():
                job('physics.3d',dict(gt_bank=case.assets/'gt_bank',weights=weights['torch_home']),dict(evidence_dir=str(out/'evidence'/key)))
                continue
            metric='physics.optics' if category in ('reflection','occlusion','shadow') else ('physics.fpv' if view=='first_person' else 'physics.tpv')
            pose=make_pose() if metric=='physics.fpv' else None
            make_context(metric,pose/'geometry' if pose else None)
            inputs=dict(context=context/'context.json')
            if metric=='physics.fpv':
                review=work/'review';prep('review','physics.fpv_review',dict(video=video),review)
                inputs.update(geometry=pose/'geometry',review_frames=review)
            elif metric=='physics.optics':inputs['case_assets']=context
            if view=='third_person':
                control=work/'control';prep('control','physics.control',dict(video=video,subject_mask=context/'subject_mask.png',checkpoint=weights['sam2']),control,dict(case_id=cid))
                inputs['control']=control/'control.json'
            config=vlm_config()
            if metric=='physics.tpv':config['evidence_dir']=str(out/'evidence'/key)
            job(metric,inputs,config)
    plan=dict(schema_version=1,mode=mode,output_dir=str(out/'evaluation'),assets=assets,jobs=jobs,preparations=preps)
    save(out/'run.json',plan)
    save(out/'cache-index.json',dict(schema_version=1,jobs=jobs))
    save(out/'scope.json',dict(case_ids=[by_id[x] for x in selected],cases=len(selected),jobs=len(jobs),preparations=len(preps),mode=mode))
    return out/'run.json'
