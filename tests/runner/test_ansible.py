# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""SuperBench Ansible Client test."""

import json
import os
import shutil
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from superbench.common.utils import LazyImport

AnsibleClient = LazyImport('superbench.runner.ansible', 'AnsibleClient')


@unittest.skipUnless(os.name == 'posix', 'Makefile postinstall requires POSIX.')
class AnsiblePostinstallTestCase(unittest.TestCase):
    """Test the shared Makefile entry point without contacting Galaxy."""
    @staticmethod
    def _run_postinstall(root, codes, galaxy_version, python_minor='12'):
        """Run make postinstall against local CLI stubs."""
        attempts = root / 'attempts'
        waits = root / 'waits'
        status_codes = root / 'codes'
        status_codes.write_text('\n'.join(map(str, codes)) + '\n')
        waits.touch()
        scripts = {
            'python3':
            'printf "3.{}\\n"\n'.format(python_minor),
            'timeout': (
                'printf "%s\\n" "$*" >> "$INSTALL_ATTEMPTS"\n'
                'while [ "$#" -gt 0 ] && [ "$1" != ansible-galaxy ]; do shift; done\n'
                'exec "$@"\n'
            ),
            'ansible-galaxy': (
                'if [ "${1:-}" = --version ]; then\n'
                '    printf "%s\\n" "$GALAXY_VERSION"\n'
                '    exit 0\n'
                'fi\n'
                'attempt=$(wc -l < "$INSTALL_ATTEMPTS")\n'
                'exit "$(sed -n "${attempt}p" "$INSTALL_CODES")"\n'
            ),
            'sleep':
            'printf "%s\\n" "$1" >> "$INSTALL_WAITS"\n',
        }
        for name, body in scripts.items():
            script = root / name
            script.write_text('#!/bin/sh\nset -eu\n' + body)
            script.chmod(0o755)
        py_bin = os.path.dirname(os.path.abspath(sys.executable))
        env = dict(
            os.environ,
            PATH=os.pathsep.join([str(root), py_bin, os.environ.get('PATH', '')]),
            GALAXY_VERSION=galaxy_version,
            INSTALL_ATTEMPTS=str(attempts),
            INSTALL_WAITS=str(waits),
            INSTALL_CODES=str(status_codes),
        )
        result = subprocess.run(
            ['make', '--no-print-directory', 'postinstall'],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return result, attempts.read_text().splitlines(), waits.read_text().splitlines()

    def test_bounded_collection_retries(self):
        """Bound installation attempts and timeout, stopping on success."""
        for codes in [[0], [1, 0], [1, 1, 0], [17, 17, 17]]:
            with self.subTest(codes=codes), tempfile.TemporaryDirectory() as directory:
                result, commands, waits = self._run_postinstall(Path(directory), codes, 'ansible-galaxy [core 2.19.15]')
                self.assertEqual(result.returncode == 0, codes[-1] == 0, result.stdout)
                self.assertEqual(len(commands), len(codes), result.stdout)
                self.assertEqual(commands, [commands[0]] * len(codes))
                self.assertEqual(
                    commands[0],
                    '-k 30 300 ansible-galaxy collection install '
                    'ansible.posix:2.2.2 ansible.utils:6.1.1 community.crypto:3.5.1',
                )
                self.assertEqual(waits, ['10', '20'][:len(codes) - 1])
                if codes[-1]:
                    self.assertIn('attempt 3/3 failed (exit {}).'.format(codes[-1]), result.stdout)

    def test_profile_follows_galaxy_runtime(self):
        """Select collection pins from ansible-galaxy even when PATH python3 differs."""
        cases = [
            ('ansible-galaxy 2.10.17', '12', 'ansible.posix:1.5.4 ansible.utils:2.12.0 community.crypto:2.16.0'),
            ('ansible-galaxy [core 2.19.15]', '8', 'ansible.posix:2.2.2 ansible.utils:6.1.1 community.crypto:3.5.1'),
        ]
        for galaxy_version, py_minor, expected_collections in cases:
            with self.subTest(galaxy_version=galaxy_version), tempfile.TemporaryDirectory() as directory:
                result, commands, _ = self._run_postinstall(Path(directory), [0], galaxy_version, py_minor)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertEqual(
                    commands,
                    ['-k 30 300 ansible-galaxy collection install ' + expected_collections],
                )


class AnsibleClientTestCase(unittest.TestCase):
    """A class for ansible client test cases."""
    def setUp(self):
        """Hook method for setting up the test fixture before exercising it."""
        fd, self.host_file = tempfile.mkstemp()
        os.write(
            fd, (
                'all:\n'
                '  hosts:\n'
                '    10.0.0.10:\n'
                '    10.0.0.11:\n'
                '    10.0.0.12:\n'
                '    10.0.0.13:\n'
                '    10.0.0.14:\n'
            ).encode()
        )
        os.close(fd)

        self.ansible_client = AnsibleClient(
            OmegaConf.create({
                'host_file': self.host_file,
                'host_username': 'user',
                'host_password': 'pass',
            })
        )
        _, self.test_mpi_host_file = tempfile.mkstemp()

    def tearDown(self):
        """Hook method for deconstructing the test fixture after testing it."""
        Path(self.host_file).unlink()
        Path(self.test_mpi_host_file).unlink()

    def test_init_config(self):
        """Test initial config of client."""
        self.assertDictEqual(
            self.ansible_client._config, {
                'host_pattern': 'all',
                'cmdline': f'--forks 5 --inventory {self.host_file} --user user --ask-pass --ask-become-pass',
                'passwords': {
                    'password': 'pass',
                    'passphrase': 'pass',
                },
            }
        )

    def test_update_mpi_config(self):
        """Test update_mpi_config of client."""
        self.assertDictEqual(
            self.ansible_client.update_mpi_config(self.ansible_client._config), {
                **self.ansible_client._config,
                'host_pattern': '10.0.0.10',
            }
        )

    def test_update_mpi_config_for_different_inventory(self):
        """Test update_mpi_config of client for different inventory."""
        # Test for out-of-order
        with open(self.test_mpi_host_file, 'w') as fd:
            fd.write('all:\n  hosts:\n    10.0.0.12:\n    10.0.0.11:\n    10.0.0.10:\n    10.0.0.13:\n    10.0.0.14:\n')
        mess_hosts = AnsibleClient(
            OmegaConf.create(
                {
                    'host_file': self.test_mpi_host_file,
                    'host_username': 'user',
                    'host_password': 'pass',
                }
            )
        )
        self.assertDictEqual(
            mess_hosts.update_mpi_config(mess_hosts._config), {
                **mess_hosts._config,
                'host_pattern': '10.0.0.10',
            }
        )
        # Test for localhost
        with open(self.test_mpi_host_file, 'w') as fd:
            fd.write('all:\n  hosts:\n    localhost:\n')
        localhost = AnsibleClient(
            OmegaConf.create(
                {
                    'host_file': self.test_mpi_host_file,
                    'host_username': 'user',
                    'host_password': 'pass',
                }
            )
        )
        self.assertDictEqual(
            localhost.update_mpi_config(localhost._config), {
                **localhost._config,
                'host_pattern': 'localhost',
            }
        )
        # Test for no host
        with open(self.test_mpi_host_file, 'w') as fd:
            fd.write('all:\n  hosts:\n')
        no_hosts = AnsibleClient(
            OmegaConf.create(
                {
                    'host_file': self.test_mpi_host_file,
                    'host_username': 'user',
                    'host_password': 'pass',
                }
            )
        )
        self.assertDictEqual(
            no_hosts.update_mpi_config(no_hosts._config), {
                **no_hosts._config,
                'host_pattern': 'all[0]',
            }
        )

    def test_get_shell_config(self):
        """Test get_shell_config of client."""
        cmd = 'ls -la'
        self.assertDictEqual(
            self.ansible_client.get_shell_config(cmd), {
                'host_pattern': 'all',
                'cmdline': f'--forks 5 --inventory {self.host_file} --user user --ask-pass --ask-become-pass',
                'passwords': {
                    'password': 'pass',
                    'passphrase': 'pass',
                },
                'module': 'shell',
                'module_args': cmd,
            }
        )

    def test_get_playbook_config(self):
        """Test get_playbook_config of client."""
        self.assertDictEqual(
            self.ansible_client.get_playbook_config('play', {'foo': 'bar'}), {
                'host_pattern': 'all',
                'cmdline': f'--forks 5 --inventory {self.host_file} --user user --ask-pass --ask-become-pass',
                'passwords': {
                    'password': 'pass',
                    'passphrase': 'pass',
                },
                'extravars': {
                    'foo': 'bar',
                },
                'playbook': str(self.ansible_client._playbook_path / 'play'),
            }
        )

    @unittest.skipUnless(os.name == 'posix', 'Ansible runner execution requires POSIX.')
    def test_local_execution_and_failure_count(self):
        """Exercise the real runner and preserve nonzero command failures."""
        client = AnsibleClient(OmegaConf.create({'host_list': 'localhost'}))
        with tempfile.TemporaryDirectory(prefix='sb-ansible-client-') as directory:
            py_bin = os.path.dirname(os.path.abspath(sys.executable))
            env = {
                'ANSIBLE_LOCAL_TEMP': str(Path(directory) / 'local'),
                'ANSIBLE_REMOTE_TEMP': str(Path(directory) / 'remote'),
                'PATH': py_bin + os.pathsep + os.environ.get('PATH', ''),
            }
            for command, expected in [('printf sb-ansible-smoke', 0), ('exit 7', 2)]:
                config = client.get_shell_config(command)
                config['extravars'] = {'ansible_python_interpreter': sys.executable}
                config['envvars'] = env
                self.assertEqual(client.run(config), expected)
        self.assertEqual(client.failure_count, 1)

    @staticmethod
    def _collection_env(root):
        """Build isolated Ansible environment, adding a minimal rsync fallback if absent."""
        bin_path = os.path.dirname(os.path.abspath(sys.executable)) + os.pathsep + os.environ.get('PATH', '')
        env = {
            'ANSIBLE_LOCAL_TEMP': str(root / 'local'),
            'ANSIBLE_REMOTE_TEMP': str(root / 'remote'),
            'PATH': bin_path,
        }
        if shutil.which('rsync', path=bin_path) is None:
            shim_dir = root / 'bin'
            shim_dir.mkdir()
            shim = shim_dir / 'rsync'
            shim.write_text(
                '#!{}\nimport os, shutil, sys\n'
                'src, dst = sys.argv[-2], sys.argv[-1]\n'
                'os.makedirs(dst, exist_ok=True)\n'
                'for name in os.listdir(src):\n'
                '    if "--exclude=" + name not in sys.argv:\n'
                '        shutil.copy2(os.path.join(src, name), os.path.join(dst, name))\n'.format(sys.executable)
            )
            shim.chmod(0o755)
            env['PATH'] = str(shim_dir) + os.pathsep + env['PATH']
        return env

    @unittest.skipUnless(os.name == 'posix', 'Ansible collections require POSIX.')
    def test_local_collection_operations(self):
        """Exercise key generation idempotency, index_of, and fetch_results.yaml."""
        client = AnsibleClient(OmegaConf.create({'host_list': 'localhost'}))
        with tempfile.TemporaryDirectory(prefix='sb-ansible-collections-') as directory:
            root = Path(directory)
            (root / 'source' / 'nodes').mkdir(parents=True)
            (root / 'received' / 'nodes').mkdir(parents=True)
            (root / 'source' / 'results.json').write_text('{"result": 42}')
            (root / 'source' / 'nodes' / 'excluded').write_text('excluded')
            env = self._collection_env(root)

            playbook = root / 'collection_smoke.yaml'
            playbook.write_text(
                '- hosts: all\n'
                '  gather_facts: false\n'
                '  tasks:\n'
                '    - community.crypto.openssh_keypair:\n'
                '        path: "{{ key_path }}"\n'
                '        type: ed25519\n'
                '        comment: superbench\n'
                '        force: false\n'
                '      register: first_key\n'
                '      no_log: true\n'
                '    - community.crypto.openssh_keypair:\n'
                '        path: "{{ key_path }}"\n'
                '        type: ed25519\n'
                '        comment: superbench\n'
                '        force: false\n'
                '      register: second_key\n'
                '      no_log: true\n'
                '    - assert:\n'
                '        that:\n'
                '          - first_key is changed\n'
                '          - second_key is not changed\n'
                '          - first_key.public_key == second_key.public_key\n'
                "          - lookup('ansible.utils.index_of', ['n2', 'n0', 'n1'] | sort, 'eq', 'n1') | int == 1\n"
            )
            smoke_cfg = client.get_playbook_config(
                str(playbook), {
                    'ansible_python_interpreter': sys.executable,
                    'key_path': str(root / 'id_ed25519'),
                }
            )
            smoke_cfg['playbook'] = str(playbook)
            smoke_cfg['envvars'] = env
            self.assertEqual(client.run(smoke_cfg), 0)

            fetch_cfg = client.get_playbook_config(
                'fetch_results.yaml', {
                    'ansible_python_interpreter': sys.executable,
                    'sb_output_dir': str(root / 'source'),
                    'absolute_output_dir': str(root / 'received'),
                }
            )
            fetch_cfg['envvars'] = env
            self.assertEqual(client.run(fetch_cfg), 0)

            fetched = list((root / 'received' / 'nodes').glob('*/results.json'))
            self.assertEqual(len(fetched), 1)
            self.assertEqual(json.loads(fetched[0].read_text()), {'result': 42})
            self.assertFalse((fetched[0].parent / 'nodes').exists())
