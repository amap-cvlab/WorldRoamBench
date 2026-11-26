"""Bootstrap backend scripts with the active platform PyTorch before extra dependencies."""
import os,runpy,sys
from pathlib import Path
import torch
import open3d
sys.dont_write_bytecode=True
script=Path(sys.argv[1]).resolve()
sys.argv=[str(script)]+sys.argv[2:]
sys.path.insert(0,str(script.parent))
runpy.run_path(str(script),run_name='__main__')
