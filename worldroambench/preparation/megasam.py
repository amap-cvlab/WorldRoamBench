"""MegaSAM+DAv3 preparation with a private tracking workspace for each video."""
import json,os,sys,tempfile,types,uuid,subprocess
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256,import_geometry
from .geometry import prepare as prepare_dense

def prepare_megasam(video,destination,*,source_tree,megasam_checkpoint,dav3_weights,
                    dav3_source=None,device='0'):
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError(destination)
    source_tree=Path(source_tree).resolve()
    if not (source_tree/'camera_tracking_scripts/test_demo.py').exists():
        raise ValueError('Expected the pinned MegaSAM backend tree')
    video=Path(video).resolve();checkpoint=Path(megasam_checkpoint).resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    dav3_weights=Path(dav3_weights).resolve()
    if not (dav3_weights/'config.json').is_file():raise ValueError('Explicit local DAv3 weights required')
    import torch
    import open3d
    if dav3_source:sys.path.insert(0,str(Path(dav3_source).resolve()))
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.dont_write_bytecode=True
    from . import _megasam_inference_baseline as baseline
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    with tempfile.TemporaryDirectory(prefix='wrb-megasam-') as td:
        work=Path(td);backend=work/'backend';backend.mkdir()
        for child in source_tree.iterdir():
            if child.name not in {'.git','outputs','_megasam_tmp','checkpoints','build','__pycache__'}:
                (backend/child.name).symlink_to(child,target_is_directory=child.is_dir())
        (backend/'outputs').mkdir()
        weights=work/'weights';weights.mkdir()
        context=dict(baseline.__dict__,PROJECT_ROOT=work,MEGASAM_ROOT=backend,
                     WEIGHTS_DIR=weights,DA_CKPT=weights/'unused-da1.pth',
                     MEGASAM_CKPT=checkpoint,DA3_MODEL_PATH=str(dav3_weights))
        for name,value in list(context.items()):
            if isinstance(value,types.FunctionType) and value.__module__==baseline.__name__:
                context[name]=types.FunctionType(value.__code__,context,value.__name__,
                                                 value.__defaults__,value.__closure__)
        driver=str(Path(__file__).with_name('backend_driver.py').resolve())
        environment=context['setup_env'](str(device))
        check=subprocess.run([sys.executable,driver,str(backend/'camera_tracking_scripts/test_demo.py'),'--help'],
                             cwd=backend,env=environment,capture_output=True,text=True)
        if check.returncode:
            raise RuntimeError('Tracking environment preflight failed: '+check.stderr[-2500:])
        def run_backend(argv,**kwargs):
            if argv[0]==sys.executable and str(argv[1]).endswith('.py'):
                argv=[argv[0],driver]+list(argv[1:])
            return subprocess.run(argv,**kwargs)
        context['subprocess']=types.SimpleNamespace(**dict(vars(subprocess),run=run_backend))
        from .megasam_depth_cache import cached_depth
        raw_depth=context['run_dav3_depth']
        identity={'video_sha256':file_sha256(video),'stride':4,'device':str(device),
                  'torch':torch.__version__,'hip':torch.version.hip,
                  'implementation_sha256':file_sha256(baseline.__file__),
                  'model_config_sha256':file_sha256(dav3_weights/'config.json'),
                  'weight_files':{p.name:{'path':str(p.resolve()),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
                      for p in dav3_weights.iterdir() if p.suffix in ('.safetensors','.bin')}}
        context['run_dav3_depth']=lambda frames,mono,metric,dev: cached_depth(
            raw_depth,frames,mono,metric,dev,cache_root=destination.parent/'.dav3-cache',identity=identity)
        context['run_single'](video,staging/'native.npz',device=str(device),depth_backend='dav3')
    with np.load(staging/'native.npz',allow_pickle=False) as raw:
        poses=raw['cam_c2w'];stride=int(raw['stride'])
        indices=np.arange(len(poses))*stride
    video_hash=file_sha256(video)
    profile={'backend':'megasam_dav3','stride':stride,
             'megasam_checkpoint_sha256':file_sha256(checkpoint),
             'dav3_config_sha256':file_sha256(dav3_weights/'config.json')}
    import_geometry(staging/'native.npz',staging/'geometry',format='megasam_npz_v1',
        pose_source='megasam_dav3',video_sha256=video_hash,frame_indices=indices,config=profile)
    prepare_dense(staging/'native.npz',video,staging/'dense_geometry')
    meta={'schema_version':1,'kind':'megasam_inference','video_sha256':video_hash,'config':profile,
          'source_entry_sha256':file_sha256(source_tree/'camera_tracking_scripts/test_demo.py'),
          'files':{str(p.relative_to(staging)):file_sha256(p) for p in staging.rglob('*') if p.is_file()}}
    (staging/'artifact.json').write_text(json.dumps(meta,indent=2))
    staging.rename(destination)
    return meta
