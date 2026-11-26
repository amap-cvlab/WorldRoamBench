#!/usr/bin/env python3
"""Read-only dependency and ABI checks; no downloads, weights or service requests."""
import argparse, importlib, importlib.util, json, os, shutil, sys
def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=['core','models'],default='core')
    args=parser.parse_args(argv)
    required=['numpy','scipy','PIL','cv2','openai']
    if args.profile=='models':
        # Import Open3D before torchvision/cv2 for ABI compatibility.
        required=['torch','open3d','torchvision']+required+[
            'OpenEXR','transformers','av','clip','pyiqa','lpips','sam2','hydra','iopath','timm','decord']
    modules={};errors={}
    for name in required:
        try:
            module=importlib.import_module(name)
            modules[name]=getattr(module,'__version__','imported')
        except Exception as error:errors[name]=type(error).__name__+': '+str(error)
    details={'python':sys.executable,'version':sys.version.split()[0],
             'profile':args.profile,'modules':modules,'errors':errors,
             'commands':{name:shutil.which(name) for name in ['ffmpeg','ffprobe','git']}}
    if 'torch' in modules:
        import torch
        details['gpu']={'available':torch.cuda.is_available(),'hip':torch.version.hip,
                        'cuda':torch.version.cuda}
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
        details['torch_smoke']=float((torch.ones(2,device=device)+1).sum().cpu())==4.
    if 'open3d' in modules:
        import open3d,numpy
        points=open3d.geometry.PointCloud(open3d.utility.Vector3dVector(numpy.zeros((2,3))))
        details['open3d_numpy_abi']=len(points.points)==2
    if 'sam2' in modules:
        details['sam2_native_extension']=importlib.util.find_spec('sam2._C') is not None
    details['notes']=[
        'PTv3 coarse alignment and pose backends have separate dependency/checkpoint requirements.',
        'This checks the active environment; it does not certify a fresh installation or Docker build.',
    ]
    print(json.dumps(details,indent=2))
    return 1 if errors or not all(details['commands'].values()) else 0
if __name__=='__main__':raise SystemExit(main())
