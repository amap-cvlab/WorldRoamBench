"""Prepare first-person mechanics review frames."""
import json,shutil,uuid
from pathlib import Path
from ..artifacts import file_sha256
from ..eval_pipelines._fpv_review_baseline import _extract_frames
def prepare_review_frames(video,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    frames=_extract_frames(str(video))
    if len(frames)!=3:raise ValueError('Could not extract all three FPV review frames')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=destination.with_name(destination.name+'.partial-'+uuid.uuid4().hex);staging.mkdir()
    try:
        for index,source in enumerate(frames):shutil.copyfile(source,staging/f'{index}.jpg')
        metadata={'schema_version':1,'kind':'physics_fpv_review_frames','video_sha256':file_sha256(video),
                  'profile':'v4-start-mid-penultimate','files':{p.name:file_sha256(p) for p in staging.glob('*.jpg')}}
        (staging/'artifact.json').write_text(json.dumps(metadata,indent=2))
        staging.rename(destination)
    finally:
        for source in frames:
            p=Path(source)
            if p.is_file():p.unlink()
        for parent in {Path(p).parent for p in frames}:
            if parent.name.startswith('vlm_frames_') and parent.is_dir() and not any(parent.iterdir()):parent.rmdir()
    return metadata
