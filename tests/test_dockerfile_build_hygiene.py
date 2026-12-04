# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for Dockerfile CLI-only installation and build cleanup hygiene."""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

DOCKER_CLI_AARCH64_SHA256 = '866fd254309313bf714eb8116f8ea058ada51401d2d183e7670b00bef2f2d941'
DOCKER_CLI_X86_64_SHA256 = '27f08878ebbe062e4cf32f2b7c14f7a40b0fb93b92570fcd750c75de77a2fcaa'
MULTIARCH_DOCKERFILES = (
    'cuda12.9.dockerfile',
    'cuda13.0.dockerfile',
    'cuda13.4.dockerfile',
    'cuda13.5.dockerfile',
)
X86_64_DOCKERFILES = (
    'cuda11.1.1.dockerfile',
    'rocm6.3.x.dockerfile',
    'rocm6.4.x.dockerfile',
)


class DockerfileBuildHygieneTestCase(unittest.TestCase):
    """Test CLI-only Docker packaging, CMake cleanup, and DeepSpeed torch constraints."""

    @classmethod
    def setUpClass(cls):
        """Resolve repository paths used by build-hygiene tests."""
        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.dockerfile_dir = cls.repo_root / 'dockerfile'

    def test_docker_cli_checksum_and_archive_member(self):
        """Test active Dockerfiles verify docker-cli 29.10.1 and avoid full daemon tarballs."""
        all_dockerfiles = MULTIARCH_DOCKERFILES + X86_64_DOCKERFILES
        for name in all_dockerfiles:
            content = (self.dockerfile_dir / name).read_text(encoding='utf-8')
            with self.subTest(dockerfile=name):
                self.assertIn('DOCKER_VERSION=29.10.1', content)
                self.assertIn('PIP_NO_CACHE_DIR=1', content)
                self.assertNotIn('docker-${DOCKER_VERSION}.tgz', content)
                self.assertIn(
                    'tar --extract --file docker-cli.tgz --strip-components 1 --directory /usr/local/bin/ bin/docker',
                    content,
                )
                self.assertIn('rm -f docker-cli.tgz', content)
                self.assertIn(DOCKER_CLI_X86_64_SHA256, content)
                if name in MULTIARCH_DOCKERFILES:
                    self.assertIn(DOCKER_CLI_AARCH64_SHA256, content)
                if name.startswith('cuda'):
                    self.assertIn('plugins/efa_metrics/nic_sampler', content)

    def test_ucx_source_builds_clean_tmp(self):
        """Test source-built UCX layers remove /tmp/ucx-* artifacts in the same RUN."""
        for name in ('cuda12.9.dockerfile', 'cuda13.0.dockerfile'):
            content = (self.dockerfile_dir / name).read_text(encoding='utf-8')
            with self.subTest(dockerfile=name):
                self.assertIn('rm -rf /tmp/ucx-${UCX_VERSION}*', content)

    def test_micro_benchmark_build_cleans_build_root(self):
        """Test build.sh installs micro-benchmarks and deletes transient CMake build trees."""
        build_script = self.repo_root / 'superbench' / 'benchmarks' / 'build.sh'
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            bin_dir = tmp_path / 'bin'
            work_dir = tmp_path / 'work'
            proj_dir = work_dir / 'micro_benchmarks' / 'sample_bench'
            out_dir = tmp_path / 'out'
            log_file = tmp_path / 'cmake.log'
            bin_dir.mkdir()
            proj_dir.mkdir(parents=True)
            out_dir.mkdir()
            (proj_dir / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.18)\n', encoding='utf-8')

            mock_cmake = bin_dir / 'cmake'
            mock_cmake.write_text(
                '#!/bin/sh\n'
                'printf "%s\\n" "$*" >> "$MOCK_CMAKE_LOG"\n'
                'if [ "$1" = "--build" ]; then\n'
                '  touch "$2/object.o"\n'
                'fi\n',
                encoding='utf-8',
            )
            mock_cmake.chmod(mock_cmake.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env['PATH'] = '{}:{}'.format(bin_dir, env.get('PATH', ''))
            env['SB_MICRO_PATH'] = str(out_dir)
            env['MOCK_CMAKE_LOG'] = str(log_file)
            subprocess.run(['/bin/bash', str(build_script)], cwd=str(work_dir), env=env, check=True)

            self.assertFalse((proj_dir / 'build').exists())
            logged_calls = log_file.read_text(encoding='utf-8')
            self.assertIn('--install micro_benchmarks/sample_bench//build', logged_calls)

    def _extract_megatron_deepspeed_recipe(self) -> str:
        """Extract the shell command for megatron_deepspeed from third_party/Makefile."""
        lines = (self.repo_root / 'third_party' / 'Makefile').read_text(encoding='utf-8').splitlines()
        start = lines.index('megatron_deepspeed:') + 1
        recipe_lines = []
        for line in lines[start:]:
            if not line.startswith('\t'):
                break
            recipe_lines.append(line[1:].replace('$$', '$'))
        return '\n'.join(recipe_lines)

    def _run_megatron_deepspeed_recipe(self, freeze_output: str) -> Tuple[subprocess.CompletedProcess, str]:
        """Execute the megatron_deepspeed shell recipe with mocked apt and python."""
        recipe = self._extract_megatron_deepspeed_recipe()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            bin_dir = tmp_path / 'bin'
            megatron_dir = tmp_path / 'Megatron'
            log_file = tmp_path / 'pip.log'
            bin_dir.mkdir()
            megatron_dir.mkdir()
            requirements = (self.repo_root / 'third_party' / 'Megatron' / 'requirements.txt').read_text(
                encoding='utf-8'
            )
            self.assertNotIn('wandb', requirements)
            (megatron_dir / 'requirements.txt').write_text(requirements, encoding='utf-8')

            mock_apt = bin_dir / 'apt'
            mock_apt.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
            mock_apt.chmod(mock_apt.stat().st_mode | stat.S_IXUSR)

            mock_python = bin_dir / 'python'
            mock_python.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = "-m" ] && [ "$2" = "pip" ] && [ "$3" = "list" ]; then\n'
                '  printf "%s" "$MOCK_PIP_FREEZE"\n'
                '  exit 0\n'
                'fi\n'
                'constraint=""\n'
                'prev=""\n'
                'for arg in "$@"; do\n'
                '  if [ "$prev" = "-c" ]; then constraint=$(cat "$arg"); fi\n'
                '  prev="$arg"\n'
                'done\n'
                'printf "ARGS:%s|CONSTRAINT:%s\\n" "$*" "$constraint" >> "$MOCK_PIP_LOG"\n',
                encoding='utf-8',
            )
            mock_python.chmod(mock_python.stat().st_mode | stat.S_IXUSR)

            env = os.environ.copy()
            env['PATH'] = '{}:{}'.format(bin_dir, env.get('PATH', ''))
            env['MOCK_PIP_FREEZE'] = freeze_output
            env['MOCK_PIP_LOG'] = str(log_file)
            result = subprocess.run(
                ['/bin/sh', '-c', recipe],
                cwd=str(tmp_path),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
            )
            pip_log = log_file.read_text(encoding='utf-8') if log_file.exists() else ''
            return result, pip_log

    def test_megatron_deepspeed_constrains_torch_versions(self):
        """Test DeepSpeed selection and torch pinning across PyTorch 1.x, 2.x, and missing torch."""
        torch1, torch1_log = self._run_megatron_deepspeed_recipe('numpy==1.19.5\ntorch==1.8.0a0+1606899\n')
        self.assertEqual(torch1.returncode, 0, torch1.stderr)
        self.assertIn('DeepSpeed<0.19.1|CONSTRAINT:torch==1.8.0a0+1606899', torch1_log)

        torch2, torch2_log = self._run_megatron_deepspeed_recipe('torch==2.8.0a0+34c6371d24.nv25.08\n')
        self.assertEqual(torch2.returncode, 0, torch2.stderr)
        self.assertIn('DeepSpeed|CONSTRAINT:torch==2.8.0a0+34c6371d24.nv25.08', torch2_log)

        missing, missing_log = self._run_megatron_deepspeed_recipe('numpy==1.26.4\n')
        self.assertNotEqual(missing.returncode, 0)
        self.assertEqual(missing_log, '')


if __name__ == '__main__':
    unittest.main()
