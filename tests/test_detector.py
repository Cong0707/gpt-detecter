import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gpt_detecter import detect_record, extract_features


class TestFeatures(unittest.TestCase):
    def test_basic_counts(self):
        code = "const a=await tools.read({file_path:'x'});const b=await Promise.all([tools.glob({path:'a'}),tools.grep({pattern:'b',path:'a'})]);inspect(a,b);"
        f = extract_features(code, '核对文件：读取并验证')
        self.assertEqual(f['static_tool_calls'], 3)
        self.assertEqual(f['tool_read'], 1)
        self.assertEqual(f['tool_glob'], 1)
        self.assertEqual(f['tool_grep'], 1)
        self.assertEqual(f['unique_tools'], 3)
        self.assertEqual(f['promise_all'], 1)
        self.assertEqual(f['await_count'], 2)
        self.assertEqual(f['tool_inspect_calls'], 1)
        self.assertEqual(f['desc_len'], len('核对文件：读取并验证'))


class TestSyntheticExamples(unittest.TestCase):
    def _load(self, name):
        with open(os.path.join(ROOT, 'examples', name), encoding='utf-8') as f:
            return json.load(f)

    def test_examples_are_marked_synthetic(self):
        for name in ('synthetic_full_power_like.json', 'synthetic_degraded_like.json'):
            self.assertTrue(self._load(name).get('synthetic'), name)

    def test_full_power_like_is_qualified(self):
        r = detect_record(self._load('synthetic_full_power_like.json'))
        self.assertFalse(r['is_degraded'], r)
        self.assertEqual(r['prediction'], 'qualified')
        self.assertGreater(r['p_qualified'], 0.8, r)

    def test_degraded_like_is_degraded(self):
        r = detect_record(self._load('synthetic_degraded_like.json'))
        self.assertTrue(r['is_degraded'], r)
        self.assertEqual(r['prediction'], 'degraded')
        self.assertGreater(r['p_degraded'], 0.8, r)

    def test_cli_json(self):
        p = subprocess.run(
            [sys.executable, '-m', 'gpt_detecter', 'detect', '--json',
             os.path.join(ROOT, 'examples', 'synthetic_degraded_like.json')],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertTrue(out['is_degraded'])
        self.assertIn('p_qualified', out)

    def test_cli_info(self):
        p = subprocess.run([sys.executable, '-m', 'gpt_detecter', 'info'], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        info = json.loads(p.stdout)
        self.assertEqual(info['version'], '0.2.0')
        self.assertIn('n >= 5', info['target'])


if __name__ == '__main__':
    unittest.main()
