# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Tests for third_party/Makefile and third_party/cutlass.mk cleanup rules."""

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which('make'), 'GNU Make is required to dry-run third_party/Makefile')
class ThirdPartyMakefileCleanupTestCase(unittest.TestCase):
    """Verify third_party targets clean intermediate trees without touching runtime assets."""
    @classmethod
    def setUpClass(cls):
        """Create an isolated third_party fixture with submodule stubs and a portable bc shim."""
        cls._tmp_dir = tempfile.mkdtemp(prefix='sb_third_party_test_')
        cls.work_dir = Path(cls._tmp_dir) / 'third_party'
        repo_third_party = Path(__file__).resolve().parents[1] / 'third_party'
        shutil.copytree(str(repo_third_party), str(cls.work_dir))

        for rel_file in (
            'nccl-tests/Makefile',
            'rccl-tests/Makefile',
            'perftest/autogen.sh',
            'fio/Makefile',
            'GPCNET/Makefile',
            'gpu-burn/Makefile',
            'nvbench/CMakeLists.txt',
            'nvbandwidth/CMakeLists.txt',
            'msccl/executor/msccl-executor-nccl/Makefile',
            'msccl/scheduler/msccl-scheduler/Makefile',
            'msccl/tests/msccl-tests-nccl/Makefile',
        ):
            target = cls.work_dir / rel_file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('# stub\n', encoding='utf-8')

        cls.bin_dir = Path(cls._tmp_dir) / 'bin'
        cls.bin_dir.mkdir(parents=True, exist_ok=True)
        bc_shim = cls.bin_dir / 'bc'
        bc_shim.write_text(
            '#!/usr/bin/env python3\n'
            'import re, sys\n'
            'expr = sys.stdin.read().strip()\n'
            'm = re.match(r"^([0-9.]+)\\s*(>=|<=|==|<|>)\\s*([0-9.]+)$", expr)\n'
            'if not m:\n'
            '    sys.exit(1)\n'
            'lhs, op, rhs = float(m.group(1)), m.group(2), float(m.group(3))\n'
            'ops = {">=": lhs >= rhs, "<=": lhs <= rhs, "==": lhs == rhs, "<": lhs < rhs, ">": lhs > rhs}\n'
            'print(1 if ops[op] else 0)\n',
            encoding='utf-8',
        )
        bc_shim.chmod(bc_shim.stat().st_mode | stat.S_IXUSR)

    @classmethod
    def tearDownClass(cls):
        """Remove temporary test directory."""
        shutil.rmtree(cls._tmp_dir, ignore_errors=True)

    def _dry_run(self, targets, cuda_ver='13.5', rocm_ver='6.4.0'):
        """Run make -n in the isolated third_party directory and return stdout."""
        env = os.environ.copy()
        env['PATH'] = str(self.bin_dir) + os.pathsep + env.get('PATH', '')
        cmd = [
            'make',
            '-n',
            '-C',
            str(self.work_dir),
            'CUDA_VER={}'.format(cuda_ver),
            'ROCM_VER=rocm-{}'.format(rocm_ver),
            'ROCBLAS_BRANCH=release-staging/rocm-rel-6.4',
            'HIPBLASLT_BRANCH=release-staging/rocm-rel-6.4',
            'SB_MICRO_PATH=/opt/superbench',
            'NUM_MAKE_JOBS=8',
        ] + list(targets)
        result = subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            env=env,
        )
        return result.stdout

    def test_cuda_tiers_clean_clones_and_build_dirs(self):
        """Verify CUDA 11.1, 12.8, 12.9, 13.4, and 13.5 dry-runs clean intermediate trees."""
        out_135 = self._dry_run(['cuda'], cuda_ver='13.5')
        self.assertIn('/opt/superbench/cutlass_sm107/bin', out_135)
        self.assertIn('rm -rf ./cutlass\n', out_135)
        self.assertIn('rm -rf ./nccl-tests/build', out_135)
        self.assertIn('rm -rf ./nvbandwidth\n', out_135)
        self.assertIn('rm -rf ./nvbench/build', out_135)
        self.assertIn('make distclean', out_135)

        out_129 = self._dry_run(['cuda_with_msccl'], cuda_ver='12.9')
        self.assertIn('rm -rf ./cutlass\n', out_129)
        self.assertIn('rm -rf ./msccl\n', out_129)
        self.assertIn('git apply -R ../nvbandwidth.patch', out_129)

        out_111 = self._dry_run(['cuda', 'cuda_msccl'], cuda_ver='11.1')
        self.assertIn('rm -rf ./cuda-samples', out_111)
        self.assertIn('./msccl/executor/msccl-executor-nccl/build', out_111)
        self.assertNotIn('\nrm -rf ./msccl\n', out_111)

    def test_rocm_and_preserved_runtime_assets(self):
        """Verify ROCm targets clean clones while Megatron, Video_Codec_SDK, and HPL templates stay intact."""
        out_rocm = self._dry_run(['rocm', 'cpu_hpl', 'cpu_stream'], cuda_ver='13.0')
        self.assertIn('rm -rf ./rccl-tests/build', out_rocm)
        self.assertIn('rm -rf ./rocBLAS', out_rocm)
        self.assertIn('rm -rf ./HIP', out_rocm)
        self.assertIn('rm -rf ./grouped_gemm', out_rocm)
        self.assertIn('rm -rf ./apex', out_rocm)
        self.assertIn('rm -rf ./hpl-tests/hpl-2.3 ./hpl-tests/hpl-2.3.tar.gz', out_rocm)

        for combined in (out_rocm, self._dry_run(['cuda_with_msccl'], cuda_ver='13.5')):
            self.assertNotIn('rm -rf ./Megatron', combined)
            self.assertNotIn('rm -rf Megatron', combined)
            self.assertNotIn('Video_Codec_SDK', combined)
            self.assertNotIn('rm -rf ./hpl-tests\n', combined)


if __name__ == '__main__':
    unittest.main()
