"""ViPE default inference in an explicit preparation process."""
import json,os,shutil,sys,uuid
from pathlib import Path
import numpy as np
from ..artifacts import file_sha256,import_geometry

def cache_view(source,destination):
    """Own cache metadata; only immutable pretrained weight files are linked."""
    source=Path(source).resolve();destination=Path(destination)
    if not source.is_dir():raise FileNotFoundError(source)
    from concurrent.futures import ThreadPoolExecutor
    items=[];seen=set()
    for raw,dirs,files in os.walk(source,followlinks=True):
        base=Path(raw);real=base.resolve()
        if real in seen:
            dirs[:]=[];continue
        seen.add(real)
        dirs[:]=[name for name in dirs if name not in ('.locks','__pycache__')]
        for name in files:items.append(base/name)
    def copy(path):
        if not path.is_file():return
        relative=path.relative_to(source);target=destination/relative
        if target.exists() or target.is_symlink():return
        target.parent.mkdir(parents=True,exist_ok=True)
        if path.suffix in ('.pt','.pth','.bin','.safetensors','.npy') or path.stat().st_size>1024*1024:
            target.symlink_to(path.resolve())
        else:shutil.copyfile(path,target)
    with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(copy,items))

def prepare_vipe(video,destination,*,source_tree,hf_cache,torch_cache,runtime_cache,
                 save_visualization=False):
    from .vipe_runtime import verify_build, REVISION
    native_extension=verify_build(source_tree)
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError(destination)
    source_tree=Path(source_tree).resolve();runtime_cache=Path(runtime_cache).resolve()
    if not (source_tree/'configs/pipeline/default.yaml').exists():
        raise ValueError('Expected the pinned ViPE source/config tree')
    cache_view(hf_cache,runtime_cache/'huggingface')
    cache_view(torch_cache,runtime_cache/'torch')
    os.environ['HF_HOME']=str(runtime_cache/'huggingface')
    os.environ['TORCH_HOME']=str(runtime_cache/'torch')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ.setdefault('XFORMERS_IGNORE_FLASH_VERSION_CHECK','1')
    sys.dont_write_bytecode=True
    import torch
    # Import Open3D before cv2 for ABI compatibility.
    import open3d
    sys.path.insert(0,str(source_tree))
    import vipe, vipe_ext
    if Path(vipe.__file__).resolve()!=source_tree/'vipe/__init__.py' or Path(vipe_ext.__file__).resolve()!=native_extension:
        raise RuntimeError('Loaded ViPE modules differ from the pinned runtime.')
    from vipe.config.parse import parse_untyped_config
    from vipe.pipeline import make_pipeline
    from vipe.streams.raw_mp4_stream import RawMp4Stream
    from omegaconf import OmegaConf
    config=parse_untyped_config(config_name='default',
        hydra_args=['pipeline=default','streams.base_path=/tmp'],config_dir=str(source_tree/'configs'))
    pipeline=config.pipeline
    pipeline.output.save_artifacts=True
    pipeline.output.save_viz=bool(save_visualization)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex)
    staging.mkdir(parents=True)
    pipeline.output.path=str(staging)
    engine=make_pipeline(pipeline)
    engine.out_path=staging
    engine.run(RawMp4Stream(Path(video).resolve()))
    poses=sorted((staging/'pose').glob('*.npz'))
    if len(poses)!=1:raise RuntimeError('ViPE did not produce one pose stream')
    with np.load(poses[0],allow_pickle=False) as data:
        frames=data['inds'] if 'inds' in data else np.arange(len(data['data']))
    intrinsics=staging/'intrinsics'/poses[0].name
    if not intrinsics.exists():raise RuntimeError('ViPE intrinsics missing')
    if not list((staging/'depth').glob('*.zip')):raise RuntimeError('ViPE depth archive missing')
    video_hash=file_sha256(video)
    import_geometry(poses[0],staging/'geometry',format='vipe_pose_npz_v1',pose_source='default',
        video_sha256=video_hash,frame_indices=frames,config={'backend':'vipe','pipeline':'default'},
        intrinsics_path=intrinsics)
    meta={'schema_version':1,'kind':'vipe_inference','source_format':'vipe_scene_v1','revision':REVISION,
          'video_sha256':video_hash,'pipeline':'default','save_visualization':bool(save_visualization),
          'config':OmegaConf.to_container(pipeline,resolve=True),
          'source_entry_sha256':file_sha256(source_tree/'vipe/pipeline/default.py'),
          'files':{str(p.relative_to(staging)):file_sha256(p) for p in staging.rglob('*') if p.is_file()}}
    (staging/'artifact.json').write_text(json.dumps(meta,indent=2))
    staging.rename(destination)
    return meta
