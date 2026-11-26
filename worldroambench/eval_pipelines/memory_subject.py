"""SCS VLM scoring over subject crops prepared in a separate batch."""
import json
from pathlib import Path
from ..artifacts import file_sha256
def score_subject(directory, *, video_sha256, client):
    directory=Path(directory)
    meta=json.loads((directory/'artifact.json').read_text())
    if meta.get('schema_version')!=1 or meta.get('kind')!='memory_subject_crops':
        raise ValueError('Unsupported subject crop artifact')
    if meta.get('video_sha256')!=video_sha256:raise ValueError('Crops belong to a different video')
    path=directory/'crops.json'
    if file_sha256(path)!=meta['files']['crops.json']:raise ValueError('Crop fingerprint mismatch')
    data=json.loads(path.read_text());selection=data['selection']
    if selection['valid_count']==0:
        return {'score':0.,'raw_score':1,'selection':selection,'reason':'No valid subject mask'}
    if len(data['images'])!=selection['valid_count']:raise ValueError('Crop count mismatch')
    from ._memory_subject_baseline import call_vlm
    result=call_vlm(data['images'],client=client)
    if result is None:raise RuntimeError('Subject VLM call failed')
    # Normalize parsed scores before aggregation.
    raw=result.get('subject_consistency_score',5)
    raw=max(1,min(10,int(raw))) if isinstance(raw,(int,float)) else 5
    return {'score':round((raw-1)/9.,4),'raw_score':raw,
            'selection':selection,'response':result,
            'execution_mode':getattr(client,'mode','live')}
