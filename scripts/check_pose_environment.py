#!/usr/bin/env python3
"""Check a pose environment without loading weights or running inference."""
import argparse,importlib,json,os,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['vipe','megasam'],required=True)
    args=p.parse_args()
    import torch
    import open3d
    source=Path(os.environ['WRB_NATIVE_SOURCE']).resolve()
    if args.backend=='vipe':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from worldroambench.preparation.vipe_runtime import verify_build
        verify_build(source)
        sys.path.insert(0,str(source))
        names=['vipe_ext','vipe.pipeline.default']
    else:
        for path in [source/'base',source/'base/droid_slam',source/'base/thirdparty/lietorch',
                     source/'UniDepth',source/'Depth-Anything',
                     Path(__file__).resolve().parents[1]/'third_party/depth-anything-3']:
            sys.path.insert(0,str(path))
        names=['droid_backends','lietorch','depth_anything_3.api']
    result={'backend':args.backend,'python':sys.executable,'torch':torch.__version__,
            'hip':torch.version.hip,'cuda':torch.version.cuda,'modules':{},'errors':{}}
    for name in names:
        try:
            module=importlib.import_module(name)
            result['modules'][name]=str(getattr(module,'__file__','loaded'))
        except Exception as error:
            result['errors'][name]=type(error).__name__+': '+str(error)
    print(json.dumps(result,indent=2))
    return 1 if result['errors'] else 0
if __name__=='__main__':raise SystemExit(main())
