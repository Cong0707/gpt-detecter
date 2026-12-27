# -*- coding: utf-8 -*-
"""Feature extraction for DSH run_code style fingerprints.

The feature formulas match the training extraction pass exactly. Only code
and description are required for the default fast model; assistant text and
usage fields are optional and used by the full-style model.
"""
import re

CODE_FEATURES = ['code_len','code_nonspace_len','code_lines','code_max_line','code_avg_line','desc_len','desc_words','desc_cn_chars','desc_verb_count','code_cn_chars','code_backticks','code_semicolons','static_tool_calls','unique_tools','tool_read','tool_glob','tool_grep','tool_pwsh','tool_timeline','tool_get_goal','tool_jobs','tool_write','tool_inspect_calls','helper_defs','async_count','await_count','promise_all','for_loops','while_loops','map_count','foreach_count','filter_count','slice_count','join_count','split_count','json_ops','object_keys','array_from','question_marks','colon_count','quote_double','quote_single']
ASSIST_FEATURES = ['assistant_text_len','assistant_reasoning_len','assistant_reasoning_blocks','assistant_tool_blocks','assistant_output_tokens']
FULL_FEATURES = CODE_FEATURES + ASSIST_FEATURES

def extract_features(code, desc='', assistant_text='', assistant_reasoning='', assistant_tool_blocks=0, assistant_output_tokens=0, assistant_reasoning_blocks=None):
    code = str(code or '')
    desc = str(desc or '')
    lines = code.splitlines()
    line_lens = [len(x) for x in lines]
    names = {}
    for m in re.finditer(r'tools\.([A-Za-z_$][A-Za-z0-9_$]*)\s*\(', code):
        k = m.group(1)
        names[k] = names.get(k, 0) + 1
    defs = len(re.findall(r'(?:^|[;,\n])\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>', code)) + len(re.findall(r'\bfunction\s+[A-Za-z_$][\w$]*\s*\(', code))
    return {
      'code_len': len(code),
      'code_nonspace_len': len(re.sub(r'\s+', '', code)),
      'code_lines': len(lines),
      'code_max_line': max(line_lens) if line_lens else 0,
      'code_avg_line': int(sum(line_lens)/len(line_lens)+0.5) if line_lens else 0,
      'desc_len': len(desc),
      'desc_words': len(desc.split()),
      'desc_cn_chars': len(re.findall(r'[\u4e00-\u9fff]', desc)),
      'desc_verb_count': len(re.findall(r'确认|核对|查看|定位|检查|验证|读取|查找|调查|分析|排查|核实|追溯', desc)),
      'code_cn_chars': len(re.findall(r'[\u4e00-\u9fff]', code)),
      'code_backticks': code.count(chr(96)),
      'code_semicolons': code.count(';'),
      'static_tool_calls': sum(names.values()),
      'unique_tools': len(names),
      'tool_read': names.get('read', 0),
      'tool_glob': names.get('glob', 0),
      'tool_grep': names.get('grep', 0),
      'tool_pwsh': names.get('pwsh', 0),
      'tool_timeline': names.get('timeline_read',0)+names.get('timeline_tasks',0)+names.get('timeline_tree',0)+names.get('timeline_report',0),
      'tool_get_goal': names.get('get_goal', 0),
      'tool_jobs': names.get('job_list',0)+names.get('job_output',0)+names.get('job_kill',0),
      'tool_write': names.get('write',0)+names.get('edit',0)+names.get('apply_patch',0),
      'tool_inspect_calls': len(re.findall(r'\binspect\s*\(', code)),
      'helper_defs': defs,
      'async_count': len(re.findall(r'\basync\b', code)),
      'await_count': len(re.findall(r'\bawait\b', code)),
      'promise_all': len(re.findall(r'Promise\.all(?:Settled)?\s*\(', code)),
      'for_loops': len(re.findall(r'\bfor\s*\(', code)),
      'while_loops': len(re.findall(r'\bwhile\s*\(', code)),
      'map_count': len(re.findall(r'\.map\s*\(', code)),
      'foreach_count': len(re.findall(r'\.forEach\s*\(', code)),
      'filter_count': len(re.findall(r'\.filter\s*\(', code)),
      'slice_count': len(re.findall(r'\.slice\s*\(', code)),
      'join_count': len(re.findall(r'\.join\s*\(', code)),
      'split_count': len(re.findall(r'\.split\s*\(', code)),
      'json_ops': len(re.findall(r'JSON\.(?:stringify|parse)\s*\(', code)),
      'object_keys': len(re.findall(r'Object\.(?:keys|values|entries|fromEntries)\s*\(', code)),
      'array_from': len(re.findall(r'Array\.from\s*\(', code)),
      'question_marks': code.count('?'),
      'colon_count': code.count(':'),
      'quote_double': code.count('"'),
      'quote_single': code.count("'"),
      'assistant_text_len': len(str(assistant_text or '')),
      'assistant_reasoning_len': len(str(assistant_reasoning or '')),
      'assistant_reasoning_blocks': (int(assistant_reasoning_blocks) if assistant_reasoning_blocks is not None else (1 if assistant_reasoning else 0)),
      'assistant_tool_blocks': int(assistant_tool_blocks or 0),
      'assistant_output_tokens': int(assistant_output_tokens or 0),
    }
