"""Reuse successful DAv3 depth work when the later tracker fails."""
import json,uuid
from pathlib import Path
from ..artifacts import config_sha256,file_sha256

def cached_depth(infer,frames,mono,metric,device,*,cache_root,identity):
    key=config_sha256(identity);cache=Path(cache_root)/key
    marker=cache/'artifact.json'
    if marker.exists():
        meta=json.loads(marker.read_text())
        for name,digest in meta['files'].items():
            if file_sha256(cache/name)!=digest:raise ValueError('DAv3 cache content mismatch')
        print('[CACHE] Reusing verified DAv3 depth',flush=True)
    else:
        work=cache.with_name(cache.name+'.partial-'+uuid.uuid4().hex)
        work.mkdir(parents=True)
        infer(frames,work/'mono',work/'metric',device)
        files={str(p.relative_to(work)):file_sha256(p) for p in work.rglob('*') if p.is_file()}
        if not files:raise RuntimeError('DAv3 produced no depth files')
        meta={'schema_version':1,'kind':'dav3_depth','identity':identity,'files':files}
        (work/'artifact.json').write_text(json.dumps(meta,indent=2))
        work.rename(cache)
    for category,destination in [('mono',Path(mono)),('metric',Path(metric))]:
        destination.mkdir(parents=True,exist_ok=True)
        for source in (cache/category).iterdir():
            if source.is_file():(destination/source.name).symlink_to(source.resolve())
