# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for ROCm 6.4 Dockerfile build configuration."""

import os
import shlex
import subprocess
import unittest
from pathlib import Path


class Rocm64DockerfileTestCase(unittest.TestCase):
    """Test ROCm 6.4 architecture routing without building an image."""
    @classmethod
    def setUpClass(cls):
        """Load the Dockerfile and extract its architecture-routing shell blocks."""
        repo_root = Path(__file__).resolve().parents[1]
        cls.dockerfile = (repo_root / 'dockerfile' / 'rocm6.4.x.dockerfile').read_text(encoding='utf-8')
        cls.hipblaslt_script = cls._extract_script(
            'hipblaslt_architectures=$(printf',
            '    cd hipBLASLt && "$@"',
            'printf \'%s\\n\' "$@"\n',
        )
        cls.transformer_engine_script = cls._extract_script(
            'transformer_engine_architectures=$(printf',
            '    git clone --recursive https://github.com/ROCm/TransformerEngine.git',
            'printf \'%s\\n\' "$transformer_engine_architectures" "$nvte_fused_attn_aotriton"\n',
        )

    @classmethod
    def _extract_script(cls, start_marker, end_marker, result_command):
        """Extract an executable shell block between two Dockerfile markers."""
        start = cls.dockerfile.index(start_marker)
        end = cls.dockerfile.index(end_marker, start)
        return cls.dockerfile[start:end] + result_command

    def _run_script(self, script, targets):
        """Run an extracted routing block for the requested targets."""
        env = os.environ.copy()
        env.update({'AMDGPU_TARGETS': targets, 'NUM_MAKE_JOBS': '64'})
        result = subprocess.run(
            ['/bin/sh', '-c', script],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            env=env,
        )
        return result.stdout.splitlines()

    def test_architecture_routing(self):
        """Test default, lower, mixed, and whitespace-normalized target routing."""
        configurations = (
            (
                'gfx942',
                ['./install.sh', '-dc', '-j', '64', '-a', 'gfx942', '--logic-yaml-filter', 'aquavanjaram/gfx942/**/*'],
                ['gfx942', '1'],
            ),
            (
                'gfx90a',
                ['./install.sh', '-dc', '-j', '64', '-a', 'gfx90a', '--logic-yaml-filter', 'aldebaran/**/*'],
                ['gfx90a', '0'],
            ),
            (
                'gfx908',
                ['./install.sh', '-dc', '-j', '64', '-a', 'gfx908', '--logic-yaml-filter', 'arcturus/**/*'],
                ['gfx908', '0'],
            ),
            (
                'gfx908 gfx90a gfx942',
                ['./install.sh', '-dc', '-j', '64', '-a', 'gfx908;gfx90a;gfx942'],
                ['gfx908;gfx90a;gfx942', '0'],
            ),
            (
                '  gfx908   gfx90a\tgfx942  ',
                ['./install.sh', '-dc', '-j', '64', '-a', 'gfx908;gfx90a;gfx942'],
                ['gfx908;gfx90a;gfx942', '0'],
            ),
        )

        for targets, expected_hipblaslt, expected_transformer_engine in configurations:
            with self.subTest(targets=targets):
                self.assertEqual(expected_hipblaslt, self._run_script(self.hipblaslt_script, targets))
                self.assertEqual(
                    expected_transformer_engine,
                    self._run_script(self.transformer_engine_script, targets),
                )

    def test_transformer_engine_receives_routed_configuration(self):
        """Test that TransformerEngine receives the computed architecture settings."""
        self.assertIn('ARG AMDGPU_TARGETS="gfx942"', self.dockerfile)
        self.assertIn('NVTE_FUSED_ATTN_AOTRITON="${nvte_fused_attn_aotriton}"', self.dockerfile)
        self.assertIn('NVTE_ROCM_ARCH="${transformer_engine_architectures}"', self.dockerfile)

    def test_mlc_checksum_verification(self):
        """Test MLC integrity, executable installation, and cleanup."""
        mlc_url = 'https://downloadmirror.intel.com/926327/mlc_v3.13.tgz'
        mlc_sha256 = 'a8537e8ff3fad626d75a383fabc224ccc4cc98a0111c9989f7fb26b639f12019'
        mlc_marker = '# Install Intel MLC'
        self.assertIn(mlc_marker, self.dockerfile)
        mlc_start = self.dockerfile.index(mlc_marker) + len(mlc_marker)
        mlc_install = self.dockerfile[mlc_start:].split('\n\n', 1)[0]
        mlc_lexer = shlex.shlex((mlc_install + '\n').replace('\\\n', ' '), posix=True, punctuation_chars='|&;')
        mlc_lexer.wordchars += ':'
        mlc_tokens = list(mlc_lexer)
        expected_commands = [
            ['wget', '-q', mlc_url, '-O', 'mlc.tgz', '&&'],
            ['echo', '{}  mlc.tgz'.format(mlc_sha256), '|', 'sha256sum', '-c', '-', '&&'],
            ['tar', 'xzf', 'mlc.tgz', 'Linux/mlc', '&&'],
            ['install', '-m', '755', './Linux/mlc', '/usr/local/bin/', '&&'],
            ['rm', '-rf', './Linux', 'mlc.tgz'],
        ]
        command_cursor = 0
        for expected_command in expected_commands:
            matches = [
                token_index for token_index in range(command_cursor,
                                                     len(mlc_tokens) - len(expected_command) + 1)
                if mlc_tokens[token_index:token_index + len(expected_command)] == expected_command
            ]
            self.assertTrue(matches, 'Missing or out-of-order MLC command: {}'.format(' '.join(expected_command)))
            command_cursor = matches[0] + len(expected_command)
        self.assertEqual(self.dockerfile.count(mlc_url), 1)
        self.assertEqual(self.dockerfile.count(mlc_sha256), 1)

    def test_rocm_build_refreshes_package_index(self):
        """Test APT metadata is refreshed before installing ROCm dependencies."""
        build_command = 'RUN apt-get update && \\\n    make RCCL_HOME=/opt/rccl/build/ '
        self.assertIn(build_command, self.dockerfile)
        self.assertEqual(self.dockerfile.count('make RCCL_HOME='), 1)

    @classmethod
    def _run_layers(cls):
        """Return logical RUN instruction bodies with line continuations joined."""
        logical_lines = []
        current = []
        for raw_line in cls.dockerfile.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            if raw_line.endswith('\\'):
                current.append(raw_line[:-1].strip())
            else:
                current.append(stripped)
                logical_lines.append(' '.join(current))
                current = []
        return [line[4:].strip() for line in logical_lines if line.startswith('RUN ')]

    def test_same_layer_build_tree_and_cache_cleanup(self):
        """Test large ROCm build trees and package caches are cleaned in the same RUN layer."""
        run_layers = self._run_layers()

        rccl_layers = [layer for layer in run_layers if 'ROCmSoftwarePlatform/rccl.git' in layer]
        self.assertEqual(len(rccl_layers), 1)
        self.assertIn('test -f /opt/rccl/build/librccl.so', rccl_layers[0])
        self.assertIn('/opt/rccl/.git', rccl_layers[0])
        self.assertIn('/opt/rccl/build/CMakeFiles', rccl_layers[0])

        hipblaslt_layers = [layer for layer in run_layers if 'ROCmSoftwarePlatform/hipBLASLt.git' in layer]
        self.assertEqual(len(hipblaslt_layers), 1)
        self.assertLess(
            hipblaslt_layers[0].index('build/release/hipblaslt-install/lib/*'),
            hipblaslt_layers[0].index('rm -rf hipBLASLt'),
        )
        self.assertFalse(any(layer.startswith('cp -r /opt/superbench/third_party/hipBLASLt') for layer in run_layers))

        te_layers = [layer for layer in run_layers if 'ROCm/TransformerEngine.git' in layer]
        self.assertEqual(len(te_layers), 1)
        self.assertLess(
            te_layers[0].index('python3 setup.py install'),
            te_layers[0].index('rm -rf /opt/superbench/TransformerEngine'),
        )
        self.assertLess(
            te_layers[0].index('rm -rf /opt/superbench/TransformerEngine'),
            te_layers[0].index('import transformer_engine.pytorch'),
        )

        for layer in run_layers:
            if 'pip install' in layer:
                self.assertIn('--no-cache-dir', layer)
        self.assertTrue(any('conda clean --all -y' in layer for layer in run_layers))


if __name__ == '__main__':
    unittest.main()
