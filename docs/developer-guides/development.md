---
id: development
---

# Development

If you want to develop new feature, please follow below steps to set up development environment.

We suggest you to use [Visual Studio Code](https://vscode.github.com/) and install the recommended extensions for this project.
You can also develop online with [GitHub Codespaces](https://github.com/codespaces).

## Check Environment

Follow [System Requirements](../getting-started/installation.mdx).

## Set Up

```bash
git clone --recurse-submodules -j8 https://github.com/microsoft/superbenchmark
cd superbenchmark

python3 -m pip install -c requirements/ansible.txt -e .[develop]
make postinstall
```

Use a clean Python environment without the bundled `ansible` distribution.
The Linux control environment needs GNU `timeout`, `openssh-client` and `rsync`.

### Ansible Dependencies

`requirements/ansible.txt` pins the Ansible engine, `ansible-runner`, and
`Jinja2` for each supported Python runtime, while `Makefile` (`make postinstall`)
selects the matching legacy or modern collection pins from the active
`ansible-galaxy` runtime with bounded retries. Active GPU Dockerfiles install
this layer before copying the repository so source-only edits reuse the cached
layer. When updating versions, keep `requirements/ansible.txt`, `setup.py`, and
`Makefile` aligned and run `python3 -m pytest -q tests/runner/test_ansible.py`
across legacy and modern Python runtimes.

## Lint and Test

Format code using yapf.
```bash
python3 setup.py format
```

Check code style with mypy and flake8
```bash
python3 setup.py lint
```

Run unit tests.
```bash
python3 setup.py test
```

## Submit a Pull Request

Please install `pre-commit` before `git commit` to run all pre-checks.

```bash
pre-commit install --install-hooks
```

Open a pull request to main branch on GitHub.
