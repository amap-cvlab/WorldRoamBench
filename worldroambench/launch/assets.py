"""Bind deployment-owned assets to metric jobs without extra submission options."""
from copy import deepcopy
import json
from pathlib import Path

from ..configuration import validate_fields


def bind_assets(config, config_dir):
    config = deepcopy(config)
    assets = config.get('assets', {})
    validate_fields(assets, ('base_bank', 'metainfo', 'visual_weights'), context='assets')
    jobs = [j for j in config['jobs'] if j['metric'] == 'physics.3d']
    if not jobs:
        return config

    def resolve(value, parent=config_dir):
        path = Path(value)
        return str((path if path.is_absolute() else Path(parent)/path).resolve())

    context_inputs = {}
    visual_weights = {resolve(j['inputs']['weights']) for j in config['jobs']
                      if j['metric'] == 'visual.video' and 'weights' in j['inputs']}
    if config['mode'] == 'end-to-end':
        for prep in config.get('preparations', []):
            argv = prep.get('argv', [])
            if len(argv) < 6 or argv[1:5] != ['-m', 'worldroambench', 'prepare', '--config']:
                continue
            path = Path(resolve(argv[5]))
            recipe = json.loads(path.read_text())
            if recipe.get('kind') == 'case.context':
                case_id = recipe['config']['case_id']
                pair = tuple(resolve(recipe['inputs'][key], path.parent)
                             for key in ('base_bank', 'metainfo'))
                if case_id in context_inputs and context_inputs[case_id] != pair:
                    raise ValueError('Ambiguous case-context assets: '+case_id)
                context_inputs[case_id] = pair
            elif recipe.get('kind') == 'visual.scores':
                visual_weights.add(resolve(recipe['inputs']['weights'], path.parent))
    for job in jobs:
        inputs = job['inputs']
        if 'first_frame' not in inputs:
            pair = context_inputs.get(job['case_id'])
            if 'base_bank' in assets and 'metainfo' in assets:
                pair = (resolve(assets['base_bank']), resolve(assets['metainfo']))
            if pair:
                from ..dataset import CaseBank
                inputs['first_frame'] = str(CaseBank(*pair).get(job['case_id']).first_frame)
        if 'musiq_weights' not in inputs:
            if 'visual_weights' in assets:
                inputs['musiq_weights'] = resolve(assets['visual_weights'])
            elif len(visual_weights) == 1:
                inputs['musiq_weights'] = next(iter(visual_weights))
            elif len(visual_weights) > 1:
                raise ValueError('Ambiguous MUSIQ weights; set deployment assets.visual_weights')
    return config
