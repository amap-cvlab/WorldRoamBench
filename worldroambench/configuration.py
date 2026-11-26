"""Public configuration fields; protocol tuning is deliberately not configurable."""

METRIC_FIELDS = {
    'action': ('pose_source', 'perspective'),
    'visual': (),
    'visual.video': ('device', 'batch_size'),
    'physics.fpv': ('execution_mode', 'base_url'),
    'physics.tpv': ('execution_mode', 'base_url', 'evidence_dir'),
    'physics.optics': ('execution_mode', 'base_url', 'optics_segment'),
    'physics.3d': ('evidence_dir', 'execution_mode'),
    'memory': ('perspective', 'device', 'execution_mode', 'base_url'),
}

PREPARATION_FIELDS = {
    'physics.optics_0818': (),
    'visual.scores': ('device', 'batch_size'),
    'case.context': ('case_id', 'metric', 'n_steps', 'alignment'),
    'pose.megasam_dav3': ('device',),
    'pose.vipe': ('save_visualization',),
    'geometry.align_megasam': ('pose_source',),
    'memory.turning_point': (),
    'memory.scene': ('scene_type', 'perspective', 'device'),
    'memory.scene_masks': ('device',),
    'memory.subject_crops': ('device',),
    'memory.control': ('device',),
    'physics.control': ('case_id', 'device'),
    'physics.fpv_review': (),
}


def validate_fields(config, allowed, *, context):
    """Reject unsupported configuration fields before execution."""
    if not isinstance(config, dict):
        raise ValueError(f'{context} must be a JSON object')
    unknown = set(config) - set(allowed)
    if unknown:
        fields = ', '.join(sorted(map(str, unknown)))
        raise ValueError(f'Unsupported {context} fields: {fields}. '
                         'Protocol parameters are fixed by the framework.')
    return config


def preparation_config(kind, config):
    if kind not in PREPARATION_FIELDS:
        raise ValueError('Unsupported preparation kind: ' + str(kind))
    return validate_fields(config, PREPARATION_FIELDS[kind], context=f'{kind} config')
