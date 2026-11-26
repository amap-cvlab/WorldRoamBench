"""All preparation precedes all scoring; scores never trigger preparation."""
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid
from typing import Callable

from ..artifacts import config_sha256, file_sha256
from ..results import Result, summarize
from ..configuration import validate_fields


@dataclass(frozen=True)
class Job:
    case_id: str
    metric: str
    inputs: dict[str, str]
    config: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Preparation:
    name: str
    argv: list[str]
    outputs: list[str]
    inputs: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = 3600


@dataclass(frozen=True)
class Evaluator:
    requires: tuple[str, ...]
    evaluate: Callable[[Job], Result]
    version: str
    allowed_config: tuple[str, ...] | None = None
    input_sets: tuple[tuple[str, ...], ...] = ()


def _redact(text):
    return re.sub(r'(sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+)', '<REDACTED>', str(text))


def _write_json(path, value):
    temp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def _input_identity(inputs):
    identity = {}
    for name, raw in sorted(inputs.items()):
        p = Path(raw)
        if p.is_file():
            identity[name] = {'path': str(p.resolve()), 'sha256': file_sha256(p)}
        elif p.is_dir():
            identity[name] = {'path': str(p.resolve()), 'files': {
                str(f.relative_to(p)): file_sha256(f) for f in sorted(p.rglob('*')) if f.is_file()}}
        else:
            identity[name] = {'path': str(p.absolute()), 'missing': True}
    return identity


def _implementation_identity():
    root = Path(__file__).resolve().parents[1]
    return config_sha256({str(p.relative_to(root)): file_sha256(p) for p in sorted(root.rglob('*.py'))})


def run(jobs, output_dir, *, mode, evaluators, preparations=()):
    """Execute a single locked run, preserving successes across compatible retries."""
    jobs, preparations = list(jobs), list(preparations)
    if mode not in ('end-to-end', 'evaluate-only'):
        raise ValueError('mode must be end-to-end or evaluate-only')
    keys = [(j.case_id, j.metric) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate case/metric jobs')
    if any(j.metric not in evaluators for j in jobs):
        raise ValueError('Unregistered evaluator')
    for job in jobs:
        allowed = evaluators[job.metric].allowed_config
        if allowed is not None:
            validate_fields(job.config, allowed, context=f"{job.metric} config")
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()) and not (root/'run_manifest.json').exists():
        raise ValueError('Refusing to reuse an unrecognized nonempty output directory')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(jobs, root, mode, evaluators, preparations)


def _run_preparation(argv, timeout, log_path):
    import os,signal
    if timeout<=0:raise ValueError('Preparation timeout must be positive')
    process=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             text=True,start_new_session=True)
    stdout=stderr=''
    timed_out=False
    try:
        stdout,stderr=process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out=True
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:stdout,stderr=process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            stdout,stderr=process.communicate()
    log_path.write_text(_redact(stdout)+'\n--- stderr ---\n'+_redact(stderr))
    if timed_out:
        raise TimeoutError(f'Preparation timed out after {timeout}s; its process group was stopped; log: {log_path}')
    return subprocess.CompletedProcess(argv,process.returncode,stdout,stderr)

def _run_locked(jobs, root, mode, evaluators, preparations):
    impl = _implementation_identity()
    _write_json(root/'run_manifest.json', {'schema_version': 1, 'mode': mode,
                'implementation_sha256': impl, 'expected': [(j.case_id, j.metric) for j in jobs]})
    cache = root/'cache'; cache.mkdir(exist_ok=True)
    prepare_cache = root/'preparation'; prepare_cache.mkdir(exist_ok=True)
    prep_results = []
    if mode == 'end-to-end':
        seen = set()
        for prep in preparations:
            key = config_sha256({'argv': prep.argv, 'inputs': _input_identity(prep.inputs),
                                 'outputs': prep.outputs, 'implementation': impl})
            if key in seen:
                continue
            seen.add(key)
            marker = prepare_cache/(key+'.json')
            outputs = {str(i): p for i, p in enumerate(prep.outputs)}
            try:
                if not prep.outputs or not prep.argv:
                    raise ValueError('Preparation requires a command and explicit outputs')
                if marker.exists():
                    previous = json.loads(marker.read_text())
                    if previous.get('outputs') == _input_identity(outputs):
                        prep_results.append({'name': prep.name, 'status': 'reused'})
                        continue
                if any(Path(p).exists() for p in prep.outputs):
                    raise ValueError('Unverified existing preparation output; select a fresh output path')
                completed = _run_preparation(prep.argv,prep.timeout_seconds,prepare_cache/(key+'.log'))
                if completed.returncode:
                    raise RuntimeError('Preparation exited '+str(completed.returncode)+': '
                                       + _redact(completed.stderr[-2000:]))
                if not all(Path(p).exists() for p in prep.outputs):
                    raise RuntimeError('Preparation did not produce its declared outputs')
                _write_json(marker, {'outputs': _input_identity(outputs)})
                prep_results.append({'name': prep.name, 'status': 'prepared'})
            except Exception as exc:
                prep_results.append({'name': prep.name, 'status': 'failed', 'reason': _redact(exc)})
    # This barrier is deliberate: no evaluator runs inside the preparation loop.
    results = []; reused = 0
    for job in jobs:
        evaluator = evaluators[job.metric]
        try:
            absent = [name for name in evaluator.requires
                      if name not in job.inputs or not Path(job.inputs[name]).exists()]
            groups=evaluator.input_sets
            if groups:
                groups=tuple(g for g in groups if ('evidence' in g)==(job.config.get('execution_mode')=='prepared'))
            if evaluator.input_sets and not any(all(k in job.inputs and Path(job.inputs[k]).exists() for k in group) for group in groups):
                absent.append('one of '+str(evaluator.input_sets))
            if absent:
                results.append(Result(job.case_id, job.metric, 'missing', reason='Missing: '+', '.join(absent)))
                continue
            identity = _input_identity(job.inputs)
            key = config_sha256({'case_id': job.case_id, 'metric': job.metric, 'config': job.config,
                                 'inputs': identity, 'protocol': evaluator.version, 'implementation': impl})
            path = cache/(key+'.json')
            if path.exists():
                previous = json.loads(path.read_text())
                if previous.get('fingerprint') == key and previous['result']['status'] in ('scored', 'invalid'):
                    result = Result(**previous['result'])
                    if (result.case_id, result.metric) != (job.case_id, job.metric):
                        raise ValueError('Cached result identity mismatch')
                    results.append(result); reused += 1
                    continue
            result = evaluator.evaluate(job)
            if (result.case_id, result.metric) != (job.case_id, job.metric):
                raise ValueError('Evaluator returned a different case or metric')
            if identity != _input_identity(job.inputs):
                raise RuntimeError('Inputs changed while evaluating')
            _write_json(path, {'fingerprint': key, 'result': result.to_dict()})
            results.append(result)
        except Exception as exc:
            results.append(Result(job.case_id, job.metric, 'failed', reason=_redact(exc)))
    report = summarize(results, expected=[(j.case_id, j.metric) for j in jobs])
    report.update(mode=mode, reused_results=reused, preparation=prep_results,
                  implementation_sha256=impl)
    if any(r['status'] == 'failed' for r in prep_results):
        report['complete'] = False
    _write_json(root/'summary.json', report)
    return report
