# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""SuperBench Executor test."""

import argparse
import json
import os
import shlex
import unittest
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml
from omegaconf import OmegaConf

from superbench.benchmarks import ReturnCode
from superbench.executor import SuperBenchExecutor


class ExecutorTestCase(unittest.TestCase):
    """A class for executor test cases.

    Args:
        unittest.TestCase (unittest.TestCase): TestCase class.
    """
    def setUp(self):
        """Hook method for setting up the test fixture before exercising it."""
        default_config_file = Path(__file__).parent / '../../superbench/config/default.yaml'
        with default_config_file.open() as fp:
            self.default_config = OmegaConf.create(yaml.load(fp, Loader=yaml.SafeLoader))
        self.sb_output_dir = tempfile.mkdtemp()

        self.executor = SuperBenchExecutor(self.default_config, self.sb_output_dir)

    def tearDown(self):
        """Hook method for deconstructing the test fixture after testing it."""
        shutil.rmtree(self.sb_output_dir)

    def test_set_logger(self):
        """Test log file exists."""
        expected_log_file = Path(self.executor._sb_output_dir) / 'sb-exec.log'
        self.assertTrue(expected_log_file.is_file())

    def test_get_enabled_benchmarks_enable_none(self):
        """Test enabled benchmarks when superbench.enable is none."""
        benchmarks = self.default_config.superbench.benchmarks
        expected_enabled_benchmarks = [x for x in benchmarks if 'enable' in benchmarks[x] and benchmarks[x]['enable']]
        self.assertListEqual(self.executor._sb_enabled, expected_enabled_benchmarks)

    def test_get_enabled_benchmarks_enable_str(self):
        """Test enabled benchmarks when superbench.enable is string."""
        self.executor._sb_config.superbench.enable = 'benchmark_alpha'
        expected_enabled_benchmarks = ['benchmark_alpha']
        self.assertListEqual(self.executor._SuperBenchExecutor__get_enabled_benchmarks(), expected_enabled_benchmarks)

    def test_get_enabled_benchmarks_enable_list(self):
        """Test enabled benchmarks when superbench.enable is list."""
        self.executor._sb_config.superbench.enable = ['benchmark_alpha', 'benchmark_beta']
        expected_enabled_benchmarks = ['benchmark_alpha', 'benchmark_beta']
        self.assertListEqual(self.executor._SuperBenchExecutor__get_enabled_benchmarks(), expected_enabled_benchmarks)

    @mock.patch('pathlib.Path.is_char_device')
    def test_get_platform(self, mock_is_char_device):
        """Test get platform."""
        mock_is_char_device.return_value = True
        self.assertEqual(self.executor._SuperBenchExecutor__get_platform().value, 'CUDA')

    def test_get_arguments(self):
        """Test benchmarks arguments."""
        test_cases = [
            {
                'parameters': None,
                'expected_args': '',
            },
            {
                'parameters': {
                    'duration': 0,
                    'num_warmup': 16,
                    'num_steps': 128,
                    'batch_size': 16,
                    'precision': ['float32', 'float16'],
                    'model_action': ['train', 'inference'],
                },
                'expected_args': (
                    '--duration 0 --num_warmup 16 --num_steps 128 --batch_size 16 '
                    '--precision float32 float16 --model_action train inference'
                ),
            },
        ]
        for test_case in test_cases:
            with self.subTest(msg='Testing with case', test_case=test_case):
                self.assertEqual(
                    self.executor._SuperBenchExecutor__get_arguments(test_case['parameters']),
                    test_case['expected_args']
                )

    def test_get_arguments_numeric_lists(self):
        """Round-trip supported list values through plain dict and real ListConfig."""
        parameters = {
            'msg_size': [8, 16], 'ratios': [0.5, 2.0], 'labels': ['a', 'b'],
            'enabled': True, 'disabled': False, 'unset': None, 'empty': [],
        }
        parser = argparse.ArgumentParser()
        parser.add_argument('--msg_size', nargs='+', type=int)
        parser.add_argument('--ratios', nargs='+', type=float)
        parser.add_argument('--labels', nargs='+')
        parser.add_argument('--enabled', action='store_true')
        parser.add_argument('--disabled', action='store_true')
        parser.add_argument('--unset')
        parser.add_argument('--empty', nargs='*')
        for config in (parameters, OmegaConf.create(parameters)):
            with self.subTest(config_type=type(config).__name__):
                arguments = self.executor._SuperBenchExecutor__get_arguments(config)
                parsed = parser.parse_args(shlex.split(arguments))
                self.assertEqual(vars(parsed), parameters)

    def test_get_arguments_rejects_unsupported_list_values(self):
        """Keep nested, null and boolean list elements from becoming string arguments."""
        for values in ([['nested']], [{'nested': 1}], [None], [True]):
            for config in ({'values': values}, OmegaConf.create({'values': values})):
                with self.subTest(values=values, config_type=type(config).__name__):
                    with self.assertRaises(TypeError):
                        self.executor._SuperBenchExecutor__get_arguments(config)

    def test_create_benchmark_dir(self):
        """Test __create_benchmark_dir."""
        foo_path = Path(self.sb_output_dir, 'benchmarks', 'foo', 'rank0')
        self.executor._SuperBenchExecutor__create_benchmark_dir('foo')
        self.assertTrue(foo_path.is_dir())
        self.assertFalse(any(foo_path.iterdir()))

        (foo_path / 'bar.txt').touch()
        self.executor._SuperBenchExecutor__create_benchmark_dir('foo')
        self.assertTrue(foo_path.is_dir())
        self.assertFalse(any(foo_path.iterdir()))
        self.assertFalse((foo_path / 'bar.txt').is_file())
        self.assertTrue(foo_path.with_name('rank0.bak1').is_dir())
        self.assertTrue((foo_path.with_name('rank0.bak1') / 'bar.txt').is_file())

        (foo_path / 'bar.json').touch()
        self.executor._SuperBenchExecutor__create_benchmark_dir('foo')
        self.assertTrue(foo_path.is_dir())
        self.assertFalse(any(foo_path.iterdir()))
        self.assertFalse((foo_path / 'bar.json').is_file())
        self.assertTrue(foo_path.with_name('rank0.bak2').is_dir())
        self.assertTrue((foo_path.with_name('rank0.bak2') / 'bar.json').is_file())

    def test_write_benchmark_results(self):
        """Test __write_benchmark_results."""
        foobar_path = Path(self.sb_output_dir, 'benchmarks', 'foobar', 'rank0')
        foobar_results_path = foobar_path / 'results.json'
        self.executor._SuperBenchExecutor__create_benchmark_dir('foobar')
        foobar_results = {
            'sum': 1,
            'avg': 1.1,
        }
        self.executor._SuperBenchExecutor__write_benchmark_results('foobar', foobar_results)
        self.assertTrue(foobar_results_path.is_file())
        with foobar_results_path.open(mode='r') as f:
            self.assertDictEqual(json.load(f), foobar_results)

    def test_exec_empty_benchmarks(self):
        """Test execute empty benchmarks, nothing should happen."""
        self.executor._sb_enabled = []
        self.executor.exec()

    @mock.patch('superbench.benchmarks.BenchmarkRegistry.launch_benchmark')
    def test_exec_benchmark_configuration_scope(self, mock_launch_benchmark):
        """Restore the caller's configuration identity after success or failure."""
        configuration = 'model-benchmarks:experiment/fp16'
        for previous_name in [None, 'outer-configuration']:
            for should_fail in [False, True]:
                with self.subTest(previous_name=previous_name, should_fail=should_fail):
                    with mock.patch.dict(os.environ, {}, clear=True):
                        if previous_name is not None:
                            os.environ['SB_BENCHMARK_CONFIG_NAME'] = previous_name

                        def launch(context):
                            self.assertIs(context, mock.sentinel.context)
                            self.assertEqual(os.environ['SB_BENCHMARK_CONFIG_NAME'], configuration)
                            if should_fail:
                                raise RuntimeError('Test benchmark failure.')
                            return SimpleNamespace(
                                name='mnist', return_code=ReturnCode.SUCCESS, result={}, serialized_result='{}'
                            )

                        mock_launch_benchmark.side_effect = launch
                        result = self.executor._SuperBenchExecutor__exec_benchmark(
                            configuration + '/pytorch-mnist', mock.sentinel.context, configuration
                        )
                        if should_fail:
                            self.assertIsNone(result)
                        else:
                            self.assertEqual(result['name'], configuration + '/pytorch-mnist')
                        self.assertEqual(os.environ.get('SB_BENCHMARK_CONFIG_NAME'), previous_name)

    @mock.patch('superbench.benchmarks.BenchmarkRegistry.launch_benchmark')
    def test_exec_default_benchmarks(self, mock_launch_benchmark):
        """Test execute default benchmarks, mock exec function.

        Args:
            mock_launch_benchmark (function): Mocked BenchmarkRegistry.launch_benchmark function in __exec_benchmark.
        """
        mock_launch_benchmark.return_value = OmegaConf.create(
            {
                'name': 'foobar',
                'return_code': ReturnCode.SUCCESS,
                'result': {
                    'return_code': [0],
                    'metric1': [-1.0],
                    'metric2': [1.0]
                },
                'serialized_result': json.dumps({
                    'name': 'foobar',
                    'return_code': 0,
                }),
            }
        )
        self.executor.exec()

        self.assertTrue(Path(self.sb_output_dir, 'benchmarks').is_dir())
        for benchmark_name in self.executor._sb_enabled:
            p = Path(self.sb_output_dir, 'benchmarks', benchmark_name, 'rank0')
            self.assertTrue(p.is_dir())
            self.assertTrue((p / 'results.json').is_file())
            with (p / 'results.json').open() as f:
                results = json.load(f)
                self.assertTrue(len(results) > 0)
                for result in results:
                    self.assertIn(benchmark_name, result['name'])
