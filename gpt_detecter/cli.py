# -*- coding: utf-8 -*-
import argparse, json, sys
from .detector import detect_record, artifact_json

def _load_json(path):
    if path == '-':
        return json.load(sys.stdin)
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def cmd_detect(args):
    if args.json:
        data = _load_json(args.json)
        records = data if isinstance(data, list) else [data]
        results = [detect_record(r, model=args.model, threshold=args.threshold, include_all_features=args.include_all_features) for r in records]
        out = results if isinstance(data, list) else results[0]
    else:
        if args.code_file:
            with open(args.code_file, encoding='utf-8') as f:
                code = f.read()
        elif args.code is not None:
            code = args.code
        elif args.stdin:
            data = _load_json('-')
            records = data if isinstance(data, list) else [data]
            results = [detect_record(r, model=args.model, threshold=args.threshold, include_all_features=args.include_all_features) for r in records]
            print(json.dumps(results if isinstance(data, list) else results[0], ensure_ascii=False, indent=2))
            return 0
        else:
            raise SystemExit('provide --json, --stdin, --code-file or --code')
        rec = {'code': code, 'description': args.description or '', 'assistant_text': args.assistant_text or '', 'assistant_reasoning': args.assistant_reasoning or '', 'assistant_output_tokens': args.assistant_output_tokens or 0}
        out = detect_record(rec, model=args.model, threshold=args.threshold, include_all_features=args.include_all_features)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0

def cmd_info(args):
    metrics = artifact_json('astra_metrics.json')
    lib = artifact_json('astra_feature_library.json')
    print(json.dumps({'version': metrics.get('version'), 'target': metrics.get('target'), 'dataset': metrics.get('dataset'), 'models': metrics.get('models'), 'primary_feature_set': metrics.get('primary_feature_set'), 'top_features': lib.get('univariate_top', [])[:12], 'qualified_n': lib.get('qualified_n'), 'degraded_n': lib.get('degraded_n')}, ensure_ascii=False, indent=2))
    return 0

def main(argv=None):
    p = argparse.ArgumentParser(prog='gpt-detecter', description='Estimate qualified GPT-6.3-Astra-style DSH run_code calls (actual tool-call count n>=5) from calibrated code style features.')
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('detect', help='score one record or a JSON batch')
    g = d.add_argument_group('input')
    g.add_argument('--json', help='JSON file with a record or list of records; - reads stdin')
    g.add_argument('--stdin', action='store_true', help='read JSON record/list from stdin')
    g.add_argument('--code-file', help='read run_code source from a text file')
    g.add_argument('--code', help='run_code source text')
    g.add_argument('--description', default='', help='run_code description')
    g.add_argument('--assistant-text', default='')
    g.add_argument('--assistant-reasoning', default='')
    g.add_argument('--assistant-output-tokens', type=int, default=0)
    d.add_argument('--model', choices=['auto','code_only','full_style'], default='auto')
    d.add_argument('--threshold', type=float, default=0.5, help='p_degraded threshold, default 0.5')
    d.add_argument('--include-all-features', action='store_true')
    d.set_defaults(func=cmd_detect)
    i = sub.add_parser('info', help='show validation metrics and feature fingerprint library summary')
    i.set_defaults(func=cmd_info)
    args = p.parse_args(argv)
    return args.func(args)

if __name__ == '__main__':
    raise SystemExit(main())
