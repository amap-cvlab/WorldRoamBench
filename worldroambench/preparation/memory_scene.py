"""Prepare Memory scene artifacts from ViPE outputs."""
import json, tempfile, uuid, zipfile
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256, config_sha256
from ..eval_pipelines.memory_scene import load_runtime, pipeline_context

def _link(source, destination):
    source=Path(source).resolve(strict=True)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.symlink_to(source)

def _unzip(source, destination):
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            path=Path(info.filename)
            if path.is_absolute() or '..' in path.parts or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe depth archive member')
        archive.extractall(destination)

def prepare_scene(vipe_directory, video, turning_point, destination, *,
                  scene_type, perspective, segformer_weights, device='cuda:0',
                  subject_mask=None, subject_masks_directory=None, ptv3_checkpoint=None):
    """Reconstruct/filter/align once, before evaluation; never writes source inputs."""
    if scene_type not in ('Indoor','Urban','Landscape'):
        raise ValueError('Explicit legacy scene type is required (Nature maps to Landscape)')
    if perspective not in ('first_person','third_person'):
        raise ValueError('Unsupported Memory perspective')
    from .memory_runtime import load_memory_descriptor
    if not ptv3_checkpoint:
        raise ValueError('Memory preparation requires an explicit PTv3 checkpoint')
    load_memory_descriptor(ptv3_checkpoint)
    destination=Path(destination)
    if destination.exists(): raise FileExistsError(destination)
    vipe_directory=Path(vipe_directory)
    candidates=sorted((vipe_directory/'pose').glob('*.npz'))
    if len(candidates)!=1:
        raise ValueError('vipe_scene_v1 requires exactly one pose stem')
    stem=candidates[0].stem
    video=Path(video)
    intrinsics=vipe_directory/'intrinsics'/f'{stem}.npz'
    rgb=vipe_directory/'rgb'/f'{stem}.mp4'
    if not rgb.is_file(): rgb=video
    depth_zip=vipe_directory/'depth'/f'{stem}.zip'
    depth_cache=vipe_directory/'depth'/'_depth_cache'
    sources={'video':video,'pose':candidates[0],'intrinsics':intrinsics,'rgb':rgb,
             'turning_point':Path(turning_point)}
    if depth_zip.is_file(): sources['depth_zip']=depth_zip
    elif not depth_cache.is_dir(): raise FileNotFoundError('ViPE depth archive/cache missing')
    if perspective=='third_person':
        if not subject_mask or not subject_masks_directory:
            raise ValueError('Third-person Memory requires subject mask and prepared SAM2 masks')
        sources['subject_mask']=Path(subject_mask)
        maskdir=Path(subject_masks_directory)
        for name in ['sam2_subject_masks.mp4','sam2_subject_masks_meta.json']:
            sources[name]=maskdir/name
    sources['ptv3_checkpoint']=Path(ptv3_checkpoint)
    weights=Path(segformer_weights)
    for name in ['config.json','preprocessor_config.json','pytorch_model.bin']:
        sources['segformer/'+name]=weights/name
    hashes={name:file_sha256(path) for name,path in sources.items()}
    tp=json.loads(Path(turning_point).read_text())
    with np.load(candidates[0],allow_pickle=False) as data:
        count=len(data['data'])
    if not (0<=int(tp['forward_end'])<=int(tp['backward_start'])<int(tp['num_frames_evaluated'])):
        raise ValueError('Invalid prepared turning-point bounds')
    if perspective=='third_person':
        indices=set(json.loads(sources['sam2_subject_masks_meta.json'].read_text())['frame_indices'])
        stride=max(1,int(tp['num_frames_evaluated'])//count)
        fwd,bwd=int(tp['forward_end']),int(tp['backward_start'])
        if fwd>=count or bwd>=count: fwd,bwd=min(fwd//stride,count-1),min(bwd//stride,count-1)
        required=set(range(0,fwd+1,3))|set(range(bwd,count,3))
        if not required<=indices:
            raise ValueError('Prepared SAM2 masks do not cover selected frames')
    base=load_runtime()
    model_key=(hashes['segformer/pytorch_model.bin'],hashes['segformer/config.json'],device)
    if base._SEG_MODEL is not None and getattr(base,'_WRB_SEGFORMER_ID',None)!=model_key:
        raise ValueError('Use a separate preparation process for different SegFormer weights/devices')
    base.init_seg_model(str(weights),device)
    base._WRB_SEGFORMER_ID=model_key
    captured={}
    def capture(pa,pb):
        captured['forward']=pa.copy();captured['backward_aligned']=pb.copy()
    context=pipeline_context(perspective,tp)
    with tempfile.TemporaryDirectory(prefix='wrb-memory-') as scratch:
        case=Path(scratch)/scene_type/'case'
        owned=case/'video_pred_vipe_results-default'
        for category,path in [('pose',candidates[0]),('intrinsics',intrinsics)]:
            _link(path,owned/category/f'{stem}.npz')
        _link(video,case/'video_pred.mp4')
        _link(rgb,owned/'rgb'/f'{stem}.mp4')
        owned_depth=owned/'depth'/'_depth_cache'
        if depth_zip.is_file(): _unzip(depth_zip,owned_depth)
        else:
            depth_hashes={}
            for path in sorted(depth_cache.glob('*.exr')):
                depth_hashes[path.name]=file_sha256(path)
                _link(path,owned_depth/path.name)
            hashes['depth_cache_manifest']=config_sha256(depth_hashes)
        if perspective=='third_person':
            _link(subject_mask,case/'subject_mask.png')
            maskout=case/'subject_masks'
            for name in ['sam2_subject_masks.mp4','sam2_subject_masks_meta.json']:
                _link(sources[name],maskout/name)
        result=context['prepare_scene_points'](str(case),capture)
    if not result or not captured:
        raise ValueError('Insufficient valid points for Memory scene preparation')
    diagnostics=result
    for name,path in sources.items():
        if hashes[name]!=file_sha256(path): raise ValueError('Input changed during preparation: '+name)
    config={'profile':'vipe-default-fs3-within5000','perspective':perspective,
            'scene_type':scene_type,'device':device,'source_hashes':hashes}
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex)
    staging.mkdir()
    np.savez_compressed(staging/'points.npz',**captured)
    metadata={'schema_version':1,'kind':'memory_scene','video_sha256':hashes['video'],
              'config':config,'config_sha256':config_sha256(config),
              'files':{'points.npz':file_sha256(staging/'points.npz')},
              'diagnostics':diagnostics,'source_format':'vipe_scene_v1'}
    (staging/'artifact.json').write_text(json.dumps(metadata,indent=2))
    staging.rename(destination)
    return metadata
