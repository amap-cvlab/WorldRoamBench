"""Single-run third-person mechanics evaluation."""
from ._tpv_purpose import purpose_for


def evaluate_tpv(video, output, *, category, description, client,
                 execution_mode, model='qwen3-vl-plus', max_tool_calls=3,
                 max_seconds=60., use_clipping_critic=False):
    if category not in ('clipping','collision','deformation','gravity','terrain_following'):
        raise ValueError(f'Unsupported mechanics category: {category}')
    if execution_mode not in ('live','replay'):
        raise ValueError('Explicit live/replay mode is required')
    if execution_mode == 'live' and getattr(client, 'mode', None) == 'replay':
        raise ValueError('Replay cannot be presented as live evaluation')
    from ._tpv_agent_baseline import TPVMechanicsAgent
    agent=TPVMechanicsAgent(client, model, max_tool_calls=max_tool_calls,
                           max_seconds=max_seconds, use_clipping_critic=use_clipping_critic)
    purpose=purpose_for({'category':category,'meta':{'description':description}})
    result=agent.evaluate(video,purpose,output,category=category)
    result.update(execution_mode=execution_mode,model=model,protocol='tpv-agent-0924-single-run')
    return result
