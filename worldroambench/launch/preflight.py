"""Check required worker capabilities before starting preparation."""
import json
from pathlib import Path
import subprocess


def check_preparation_runtimes(preparations):
    checked = set()
    for prep in preparations:
        argv = prep.argv
        if len(argv) < 6 or argv[1:5] != ['-m', 'worldroambench', 'prepare', '--config']:
            continue
        recipe_path = Path(argv[5])
        recipe = json.loads(recipe_path.read_text())
        if recipe.get('kind') != 'memory.scene':
            continue
        checkpoint = recipe['inputs'].get('ptv3_checkpoint')
        if not checkpoint:
            raise ValueError('Memory preparation requires ptv3_checkpoint')
        checkpoint = Path(checkpoint)
        if not checkpoint.is_absolute():
            checkpoint = recipe_path.parent / checkpoint
        key = (argv[0], str(checkpoint))
        if key in checked:
            continue
        result = subprocess.run([argv[0], '-m', 'worldroambench.preparation.memory_runtime',
                                 '--checkpoint', str(checkpoint)], capture_output=True, text=True, timeout=300)
        if result.returncode:
            raise RuntimeError('Memory runtime preflight failed: ' + result.stderr[-2000:])
        checked.add(key)
