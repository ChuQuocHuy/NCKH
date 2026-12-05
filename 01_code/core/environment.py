"""Installed metadata check and isolated, offline pip dry-run; never installs packages."""
import importlib.metadata as metadata
import os
import platform
import subprocess
import sys
import venv
from core.runtime import HOME, new_run, offline, on_e, read_json, write_json


def _normalize_pkg_name(name):
    return name.lower().replace('_', '-')


def _collect_dependency_errors(selected, distributions, current, marker_env):
    from packaging.requirements import Requirement
    pending, dependencies, checked = list(selected), [], set()
    while pending:
        name = pending.pop()
        if name in checked:
            continue
        checked.add(name)
        dist = distributions.get(name)
        if dist is None:
            continue
        for text in dist.requires or []:
            req = Requirement(text)
            if req.marker and not req.marker.evaluate(marker_env):
                continue
            child = _normalize_pkg_name(req.name)
            version = current.get(child)
            if version is None or (req.specifier and not req.specifier.contains(version, prereleases=True)):
                dependencies.append({'package': dist.metadata['Name'], 'requires': text, 'installed': version})
            selected.add(child)
            pending.append(child)
    return dependencies


def check_environment(profile='full'):
    from packaging.markers import default_environment
    if profile not in {'data', 'gui', 'full'}:
        raise ValueError('Environment profile must be data/gui/full')
    lock = read_json(HOME / 'config/environment.lock.json')
    distributions = {_normalize_pkg_name(d.metadata['Name']): d for d in metadata.distributions()}
    current = {name: dist.version for name, dist in distributions.items()}
    expected = {_normalize_pkg_name(name): version for name, version in lock['packages'].items()}
    selected = set(expected) if profile == 'full' else {_normalize_pkg_name(n) for n in lock['required_profiles']['data']}
    if profile == 'gui':
        selected.update(_normalize_pkg_name(n) for n in lock['required_profiles']['review_gui'])
    marker_env = {**default_environment(), 'extra': ''}
    dependencies = _collect_dependency_errors(selected, distributions, current, marker_env)
    mismatches = [
        {'package': name, 'expected': expected.get(name), 'actual': current.get(name)}
        for name in sorted(selected) if name not in expected or current.get(name) != expected[name]
    ]
    python_ok = (
        platform.python_version() == lock['python']
        and sys.platform == 'win32'
        and platform.machine().upper() in {'AMD64', 'X86_64'}
    )
    cpu_ok = None
    if profile == 'full':
        with offline():
            import torch
            import torchvision
        cpu_ok = (
            torch.version.cuda is None
            and str(torch.__version__) == lock['torch_runtime']
            and str(torchvision.__version__) == lock['torchvision_runtime']
        )
    return {
        'metadata_passed': python_ok and not mismatches and not dependencies and cpu_ok is not False,
        'profile': profile, 'cpu_build_verified': cpu_ok, 'python_ok': python_ok,
        'python': platform.python_version(), 'executable': sys.executable, 'base_prefix': sys.base_prefix,
        'version_mismatches': mismatches, 'dependency_errors': dependencies, 'packages_checked': len(selected),
        'installed_environment_modified': False, 'offline_recreation_verified': False,
    }


def isolated_recreation_check(wheelhouse=None):
    run = new_run('environment_check')
    target = run / 'isolated_env'
    venv.EnvBuilder(with_pip=False, symlinks=False, clear=False).create(target)
    wheels = on_e(wheelhouse) if wheelhouse else HOME / '.runtime/cache/wheelhouse'
    if not wheels.is_dir():
        wheels.mkdir(parents=True, exist_ok=False)
    python = target / 'Scripts/python.exe'
    probe_cmd = [str(python), '-B', '-c', "import importlib.util, json; print(json.dumps({'no_host_pillow': importlib.util.find_spec('PIL') is None}))"]
    probe = subprocess.run(probe_cmd, cwd=HOME, capture_output=True, text=True, encoding='utf-8', timeout=30)
    command = [
        sys.executable, '-B', '-m', 'pip', '--python', str(python), '--disable-pip-version-check',
        'install', '--dry-run', '--ignore-installed', '--no-index', '--only-binary=:all:',
        '--find-links', str(wheels), '-r', str(HOME / 'config/deps/requirements-lock-win-py313.txt'),
        '--report', str(run / 'resolver.json'), '--no-cache-dir',
    ]
    result = subprocess.run(
        command, cwd=HOME, env=os.environ.copy(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', timeout=120,
    )
    with (run / 'resolver.log').open('x', encoding='utf-8') as f:
        f.write(result.stdout)
    report = {
        'command': command, 'exit_code': result.returncode,
        'offline_wheel_resolution_passed': result.returncode == 0,
        'isolated_environment': str(target), 'isolation_probe': probe.stdout,
        'isolation_probe_exit': probe.returncode, 'original_venv_modified': False,
        'packages_installed': False, 'network_enabled': False,
        'limitation': 'Dry-run resolves wheel availability only; it does not install or validate a newly installed runtime',
    }
    write_json(run / 'result.json', report)
    return run, report
