"""First-person mechanics with geometric checks and required PASS review."""
import base64,json,shutil,tempfile,types
from pathlib import Path
from ..artifacts import file_sha256,config_sha256,load_geometry
from ..results import Result
from ..vlm import ReplayClient,live_client
from .physics import evaluate_fpv_geometry
from ._fpv_review_baseline import _vlm_verify_pass_v4

def review_pass(directory, *, video_sha256, metrics, first_keys, client):
    directory=Path(directory);meta=json.loads((directory/'artifact.json').read_text())
    if meta.get('schema_version')!=1 or meta.get('kind')!='physics_fpv_review_frames':
        raise ValueError('Unsupported FPV review frame artifact')
    if meta.get('video_sha256')!=video_sha256:raise ValueError('Review frames belong to a different video')
    files=sorted(meta['files'])
    if len(files)!=3:raise ValueError('Three review frames are required')
    evidence=[]
    def ask(paths,question):
        content=[{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+
                 base64.b64encode(Path(p).read_bytes()).decode()}} for p in paths]
        content.append({'type':'text','text':question})
        response=client.chat.completions.create(model='qwen3-vl-plus',
            messages=[{'role':'user','content':content}],max_tokens=150,temperature=0)
        answer=response.choices[0].message.content
        if not answer:raise RuntimeError('Empty FPV review response')
        evidence.append({'question':question,'answer':answer})
        return answer
    with tempfile.TemporaryDirectory(prefix='wrb-fpv-review-') as td:
        paths=[]
        for name in files:
            if Path(name).name!=name:raise ValueError('Invalid review filename')
            source=directory/name
            if file_sha256(source)!=meta['files'][name]:raise ValueError('Review frame hash mismatch')
            dest=Path(td)/name;shutil.copyfile(source,dest);paths.append(str(dest))
        context=dict(_vlm_verify_pass_v4.__globals__,
                     pose_mod=types.SimpleNamespace(_extract_frames=lambda _:paths,_vlm_ask=ask))
        function=types.FunctionType(_vlm_verify_pass_v4.__code__,context)
        status=function('prepared-video',metrics,first_keys,'pass')
    return {'status':status,'evidence':evidence,'execution_mode':getattr(client,'mode','live')}

def physics_fpv_job(job):
    if job.config.get('execution_mode')=='prepared':
        from .prepared import prepared_job
        return prepared_job(job)
    video_hash=file_sha256(job.inputs['video'])
    context=json.loads(Path(job.inputs['context']).read_text())
    if context.get('case_id')!=job.case_id:raise ValueError('Physics context case mismatch')
    arrays,meta=load_geometry(job.inputs['geometry'],video_sha256=video_hash)
    result=evaluate_fpv_geometry(arrays['cam_c2w'],context['actions'],**context['params'])
    status=result['status'];mode='geometry'
    if status=='pass':
        required=['review_frames']+(['cassette'] if job.config.get('execution_mode','live')=='replay' else [])
        missing=[k for k in required if k not in job.inputs or not Path(job.inputs[k]).exists()]
        if missing:return Result(job.case_id,job.metric,'missing',reason='Missing PASS review inputs: '+', '.join(missing),diagnostics=result)
        mode=job.config.get('execution_mode','live')
        if mode=='replay':
            cassette=json.loads(Path(job.inputs['cassette']).read_text())
            if cassette.get('video_sha256')!=video_hash or cassette.get('context_sha256')!=config_sha256(context):
                raise ValueError('FPV cassette identity mismatch')
            client=ReplayClient(cassette['responses'],model='qwen3-vl-plus',
                                request_hashes=cassette.get('request_hashes'))
        elif mode=='live':client=live_client(base_url=job.config['base_url'])
        else:raise ValueError('Unsupported FPV execution mode')
        review=review_pass(job.inputs['review_frames'],video_sha256=video_hash,
                           metrics=result['metrics'],first_keys=context['params']['first_keys'],client=client)
        if mode=='replay' and client.position!=len(client.responses):raise ValueError('Unused FPV responses')
        status=review['status'];result['review']=review
    result['status']=status
    provenance={'execution_mode':mode,'geometry':meta}
    if status not in ('pass','fail'):
        return Result(job.case_id,job.metric,'invalid',reason=status,diagnostics=result,provenance=provenance)
    result['final_score']=float(status=='pass')
    return Result(job.case_id,job.metric,'scored',result['final_score'],diagnostics=result,provenance=provenance)
