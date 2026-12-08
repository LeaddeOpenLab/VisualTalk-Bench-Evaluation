"""Validate official tasks and MP4 submissions; run existing evaluation stages."""
import argparse
import json
from pathlib import Path
import sys
from .dataset import load_suite, resolve_suite, download_assets
from .submission import validate
from .runner import evaluate, settings, runtime_options


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    def dataset_args(p):
        p.add_argument('--suite',default='official-100',choices=['official-100','example'])
        p.add_argument('--dataset',type=Path,help='directory containing cases/oracles/manifest/protocol')
    data=commands.add_parser('dataset');actions=data.add_subparsers(dest='action',required=True)
    check=actions.add_parser('validate');dataset_args(check)
    download=actions.add_parser('download');dataset_args(download);download.add_argument('--base-url')
    tasks=commands.add_parser('tasks',help='export ready-to-use generation inputs')
    actions=tasks.add_subparsers(dest='action',required=True)
    export=actions.add_parser('export');dataset_args(export)
    export.add_argument('--output',required=True,type=Path)
    check=commands.add_parser('validate');dataset_args(check)
    check.add_argument('--submission',required=True,type=Path);check.add_argument('--allow-partial',action='store_true')
    check.add_argument('--output',type=Path,help='JSON validation report')
    run=commands.add_parser('evaluate');dataset_args(run)
    inputs=run.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--submission',type=Path,help='JSONL for arbitrary video filenames')
    inputs.add_argument('--videos-dir',type=Path,help='scan <case_id>/<scene_id>.mp4')
    run.add_argument('--model-id',help='with --videos-dir; defaults to directory name')
    run.add_argument('--output',required=True,type=Path)
    run.add_argument('--allow-partial',action='store_true');run.add_argument('--resume',action='store_true')
    run.add_argument('--workers',type=int);run.add_argument('--language',choices=['auto','zh','en'])
    run.add_argument('--config',type=Path,help='YAML/JSON config file (default: config.yaml when present)')
    smoke=commands.add_parser('smoke',help='synthetic videos; no real model scoring')
    smoke.add_argument('--output',type=Path,required=True);smoke.add_argument('--dataset',type=Path)
    args=parser.parse_args(argv)
    try:
        if args.command=='smoke':
            from .smoke import run as smoke_run
            value=smoke_run(args.output,args.dataset)
        else:
            root=resolve_suite(args.suite,args.dataset)
            suite=load_suite(root,verify_assets=not (args.command=='dataset' and args.action=='download'))
            if suite['manifest']['suite']!=args.suite:raise ValueError('--suite does not match dataset identity')
            if args.command=='dataset':
                value=download_assets(root,args.base_url) if args.action=='download' else {
                    'status':'passed','suite':args.suite,**suite['manifest']['counts'],'verified_assets':len(suite['assets']),
                    'dataset_fingerprint':suite['fingerprint']}
            elif args.command=='tasks':
                from .tasks import export_tasks
                value=export_tasks(suite,args.output)
            elif args.command=='validate':
                value=validate(suite,args.submission,allow_partial=args.allow_partial)
                if args.output:
                    from presentation_bench.execution import save
                    save(args.output,value)
                value={k:v for k,v in value.items() if k!='rows'}
            else:
                config_path = args.config or (
                    Path('config.yaml') if Path('config.yaml').is_file() else None)
                options = runtime_options(config_path)
                workers = args.workers if args.workers is not None else options.get('workers', 1)
                if not 1<=workers<=8:raise ValueError('--workers must be 1..8')
                value=evaluate(suite,args.submission,args.output,settings(config_path),allow_partial=args.allow_partial,
                    language=args.language,resume=args.resume,workers=workers,
                    videos_dir=args.videos_dir,model_id=args.model_id,
                    stage_retries=options.get('stage_retries',3))
        print(json.dumps(value,ensure_ascii=False,indent=2))
        return 1 if value.get('status') in ('failed','validation_failed') else 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print('visualtalkbench: '+str(exc),file=sys.stderr);return 2
    except KeyboardInterrupt:
        print('Interrupted; resume the same output with --resume.',file=sys.stderr);return 130


if __name__=='__main__':raise SystemExit(main())
