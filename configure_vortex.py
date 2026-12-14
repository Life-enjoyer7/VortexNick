#!/usr/bin/env python3
import argparse
import os
import re
import subprocess
import sys
_raw_jobs = os.environ.get('VORTEX_MAKE_JOBS', '').strip()
MAKE_JOBS = max(1, min(os.cpu_count() or 1, 8))
if _raw_jobs:
    try:
        MAKE_JOBS = max(1, int(_raw_jobs))
    except ValueError:
        pass

def run(cmd: str, cwd: str | None=None) -> None:
    r = subprocess.run(cmd, shell=True, executable='/bin/bash', cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f'\n[configure_vortex.py] FAILED: {cmd}\n')
        sys.stderr.write('--- stdout ---\n')
        sys.stderr.write(r.stdout or '')
        sys.stderr.write('--- stderr ---\n')
        sys.stderr.write(r.stderr or '')
        sys.exit(1)

def set_toml_params(toml_path: str, params: dict) -> None:
    with open(toml_path, encoding='utf-8') as f:
        content = f.read()
    for key, value in params.items():
        pattern = f'^{re.escape(key)}\\s*=\\s*.*$'
        new_line = f'{key} = {value}'
        content, n = re.subn(pattern, new_line, content, flags=re.M)
        if n != 1:
            sys.stderr.write(f"[configure_vortex.py] WARNING: '{key}' matched {n} times (expected 1) — правка toml может быть некорректной.\n")
    with open(toml_path, 'w', encoding='utf-8') as f:
        f.write(content)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vortex-dir', required=True, help='path to Vortex source root')
    parser.add_argument('--cores', type=int, required=True)
    parser.add_argument('--warps', type=int, required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--clusters', type=int, required=True)
    parser.add_argument('--l1-kib', type=int, required=True, help='L1 (icache+dcache) size, KiB')
    parser.add_argument('--l2-mib', type=int, required=True, help='L2 size, MiB')
    parser.add_argument('--l3-mib', type=int, required=True, help='L3 size, MiB')
    parser.add_argument('--driver', default='simx', help='simx | rtl | rtlsim')
    args = parser.parse_args()
    backend = 'rtlsim' if args.driver == 'rtl' else args.driver
    vortex_dir = os.path.abspath(args.vortex_dir)
    build_dir = os.path.join(vortex_dir, 'build')
    toml_path = os.path.join(vortex_dir, 'VX_config.toml')
    if not os.path.isdir(build_dir):
        sys.stderr.write(f'[configure_vortex.py] build dir not found: {build_dir}\n')
        sys.exit(1)
    if not os.path.isfile(toml_path):
        sys.stderr.write(f'[configure_vortex.py] toml not found: {toml_path}\n')
        sys.exit(1)
    l1_bytes = args.l1_kib * 1024
    l2_bytes = args.l2_mib * 1024 * 1024
    l3_bytes = args.l3_mib * 1024 * 1024
    params = {'VX_CFG_NUM_CLUSTERS': str(args.clusters), 'VX_CFG_NUM_CORES': str(args.cores), 'VX_CFG_NUM_WARPS': str(args.warps), 'VX_CFG_NUM_THREADS': str(args.threads), 'VX_CFG_ICACHE_SIZE': str(l1_bytes), 'VX_CFG_DCACHE_SIZE': str(l1_bytes), 'VX_CFG_L2_SIZE': str(l2_bytes), 'VX_CFG_L3_SIZE': str(l3_bytes), 'VX_CFG_L3_ENABLE': 'true'}
    with open(toml_path, encoding='utf-8') as f:
        original_toml = f.read()
    try:
        set_toml_params(toml_path, params)
        run('../configure', cwd=build_dir)
        sim_make = os.path.join(build_dir, 'sim', backend)
        runtime_make = os.path.join(build_dir, 'sw', 'runtime', backend)
        stub_make = os.path.join(build_dir, 'sw', 'runtime', 'stub')
        kernel_make = os.path.join(build_dir, 'sw', 'kernel')
        runtime_destdir = os.path.join(build_dir, 'sw', 'runtime')
        model_name = 'librtlsim.so' if backend == 'rtlsim' else 'libsimx.so'
        model_target = os.path.join(runtime_destdir, model_name)
        steps = [f'make -C "{stub_make}" DESTDIR="{runtime_destdir}" -s -j{MAKE_JOBS}', f'make -C "{sim_make}" DESTDIR="{runtime_destdir}" "{model_target}" PERF=1 -s -j{MAKE_JOBS}', f'make -C "{runtime_make}" DESTDIR="{runtime_destdir}" PERF=1 -s -j{MAKE_JOBS}', f'make -C "{kernel_make}" -s -j{MAKE_JOBS}']
        for cmd in steps:
            run(cmd)
    finally:
        with open(toml_path, 'w', encoding='utf-8') as f:
            f.write(original_toml)
    print(f'export VORTEX_NUM_THREADS="{args.threads}"')
    print(f'export VORTEX_DRIVER="{backend}"')
if __name__ == '__main__':
    main()
