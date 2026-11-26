"""Command line entry for staged evaluation."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from .runner import Job, Preparation, run
from ..configuration import validate_fields

def main(argv=None):
    parser=argparse.ArgumentParser(prog='wrb')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('evaluate');p.add_argument('--config',required=True);p.add_argument('--submission-dir',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--mode',choices=['end-to-end','evaluate-only'],default='end-to-end');p.add_argument('--cases',nargs='+');p.add_argument('--plan-only',action='store_true')
    p=sub.add_parser('run');p.add_argument('--config',required=True)
    p.add_argument('--submission-dir', help='Video root containing 0000–1005 case directories')
    p.add_argument('--output-dir', help='Override the run output directory')
    p=sub.add_parser('prepare');p.add_argument('--config',required=True)
    p.add_argument('--submission-dir')
    p.add_argument('--case-id')
    p=sub.add_parser('doctor');p.add_argument('--profile',choices=['core','models'],default='core')
    p=sub.add_parser('aggregate');p.add_argument('--summary',action='append',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('validate-bank');p.add_argument('--base',required=True);p.add_argument('--metainfo',required=True);p.add_argument('--sample',type=int,default=3)
    args=parser.parse_args(argv)
    try:
        if args.command=='evaluate':
            from .planner import build_plan
            plan=build_plan(args.config,args.submission_dir,args.output_dir,mode=args.mode,cases=args.cases)
            if args.plan_only:
                print(json.dumps({'run_config':str(plan)}));return 0
            return main(['run','--config',str(plan),'--submission-dir',args.submission_dir])
        if args.command=='prepare':
            from ..preparation.recipes import prepare_from_config
            result=prepare_from_config(args.config,submission_dir=args.submission_dir,case_id=args.case_id)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0
        if args.command=='doctor':
            from ..environment import main as check_environment
            return check_environment(['--profile',args.profile])
        if args.command=='aggregate':
            from ..reporting import aggregate_benchmark
            from ..artifacts import file_sha256
            from .runner import _write_json
            manifest=json.loads(Path(args.manifest).read_text())
            if manifest.get('schema_version')!=1:raise ValueError('Unsupported report manifest')
            rows=[]
            for source in args.summary:rows.extend(json.loads(Path(source).read_text())['results'])
            report=aggregate_benchmark(rows,manifest['cases'],controls=manifest.get('controls'))
            report['inputs']={str(Path(source).resolve()):file_sha256(source) for source in args.summary+[args.manifest]}
            output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True);_write_json(output,report)
            print(json.dumps({'output':str(output),'complete':report['complete'],'leaderboard_eligible':False}))
            return 0 if report['complete'] else 2
        if args.command=='validate-bank':
            from ..dataset import CaseBank
            bank=CaseBank(args.base,args.metainfo)
            ids=bank.case_ids()
            for key in ids[:args.sample]:bank.get(key)
            print(json.dumps({'cases':len(ids),'sample_validated':min(len(ids),args.sample)}))
            return 0
        path=Path(args.config).resolve()
        config=json.loads(path.read_text())
        validate_fields(config, ('schema_version','mode','output_dir','jobs','preparations','assets'), context='run')
        for job in config.get('jobs',[]):
            validate_fields(job, ('case_id','metric','inputs','config'), context='job')
        for prep in config.get('preparations',[]):
            validate_fields(prep, ('name','argv','outputs','inputs','timeout_seconds','case_id'), context='preparation command')
        if config.get('schema_version')!=1:raise ValueError('Unsupported run configuration version')
        from .assets import bind_assets
        config=bind_assets(config,path.parent)
        if args.submission_dir:
            from ..submission import bind_submission
            config=bind_submission(config,args.submission_dir,path.parent)
        if args.output_dir:
            config['output_dir']=str(Path(args.output_dir).resolve())
        def resolve(p):
            p=Path(p);return str(p if p.is_absolute() else path.parent/p)
        from ..eval_pipelines.registry import registry
        jobs=[Job(j['case_id'],j['metric'],{k:resolve(v) for k,v in j['inputs'].items()},j.get('config',{})) for j in config['jobs']]
        preparations=[Preparation(p['name'],p['argv'],[resolve(x) for x in p['outputs']],
                      {k:resolve(v) for k,v in p.get('inputs',{}).items()},p.get('timeout_seconds',3600))
                      for p in config.get('preparations',[])]
        if config['mode']=='end-to-end':
            from .preflight import check_preparation_runtimes
            check_preparation_runtimes(preparations)
        report=run(jobs,resolve(config['output_dir']),mode=config['mode'],evaluators=registry(),preparations=preparations)
        print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2))
        return 0 if report['complete'] else 2
    except Exception as error:
        from .runner import _redact
        print(_redact(error),file=sys.stderr)
        return 1
