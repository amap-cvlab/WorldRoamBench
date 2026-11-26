"""Physics TPV execution with explicit validity and replay identity."""
import json,math
from pathlib import Path
from ..artifacts import file_sha256,config_sha256
from ..results import Result
from ..vlm import ReplayClient,live_client
from .tpv import evaluate_tpv

def tpv_job(job):
    control=json.loads(Path(job.inputs['control']).read_text())
    rate=control['control_rate']
    if not math.isfinite(rate) or not 0<=rate<=1:raise ValueError('Invalid control rate')
    if control.get('video_sha256')!=file_sha256(job.inputs['video']):raise ValueError('Control video mismatch')
    if control.get('case_id')!=job.case_id:raise ValueError('Control result case mismatch')
    if rate<.9:return Result(job.case_id,job.metric,'invalid',reason='control_rate_below_0.9',diagnostics=control)
    context=json.loads(Path(job.inputs['context']).read_text())
    if context['case_id']!=job.case_id:raise ValueError('Context case mismatch')
    mode=job.config.get('execution_mode','live')
    model='qwen3-vl-plus'
    if mode=='replay':
        if 'cassette' not in job.inputs or not Path(job.inputs['cassette']).exists():
            return Result(job.case_id,job.metric,'missing',reason='Missing replay cassette')
        cassette=json.loads(Path(job.inputs['cassette']).read_text())
        if cassette['video_sha256']!=file_sha256(job.inputs['video']):raise ValueError('Cassette video mismatch')
        if cassette['context_sha256']!=config_sha256(context):raise ValueError('Cassette context mismatch')
        client=ReplayClient(cassette['responses'],model=model)
    else:
        client=live_client(base_url=job.config['base_url'])
    result=evaluate_tpv(job.inputs['video'],job.config['evidence_dir'],
        category=context['category'],description=context['description'],client=client,
        execution_mode=mode,model=model,max_tool_calls=3,max_seconds=60.)
    if mode=='replay' and client.position!=len(client.responses):
        raise ValueError('Unused replay responses: execution diverged from the recorded trace')
    if result['verdict']=='INVALID':
        return Result(job.case_id,job.metric,'invalid',reason=result['reason'],diagnostics=result,
                      provenance={'execution_mode':mode})
    return Result(job.case_id,job.metric,'scored',float(result['score']),diagnostics=result,
                  provenance={'execution_mode':mode,'control_rate':rate})
