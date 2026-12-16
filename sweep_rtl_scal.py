#!/usr/bin/env python3
import argparse
import os
import re
import signal
import subprocess
import sys
import time
import optuna
from filelock import FileLock
from optuna.samplers import GridSampler
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.WARNING)
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
VORTEX_DIR = os.path.expanduser('~/coursework/vortex3')
SPLA_DIR = os.path.expanduser('~/coursework/spla')
MTX = os.path.expanduser('~/coursework/minnesota/minnesota.mtx')
STORAGE = f'sqlite:///{os.path.join(WORK_DIR, 'study.db')}'
LOCK = os.path.join(WORK_DIR, 'rtl_scal.lock')
CORES, CLUSTERS, L1_KIB, L3_MIB = (4, 2, 32, 16)
THREADS_HW = 8
WGS = 8
WAVE = 8
SOURCE_V = 0
TIMEOUT_S = 12 * 3600
BUILD_THREADS = 4
WARPS_VALUES = [2, 4, 8, 16, 32]
L2_BY_WARPS = {2: 1, 4: 1, 8: 4, 16: 4, 32: 4}
ALGO = 'bfs'
DRIVER = 'rtl'
MTX_BASE = 'minnesota'
LOGS_DIR = os.path.join(WORK_DIR, 'log_rtl_scal')
INVARIANT = {'kind': None, 'value': None}
PERF_RE = re.compile('PERF: instrs=\\d+, cycles=(\\d+)')
NTRINS_RE = re.compile('-\\s*ntrins\\s+(-?\\d+)')
ITER_RE = re.compile('iter[:\\s]+(\\d+)[,\\s]+error[:\\s]+([0-9.eE+-]+)')
BFS_RE = re.compile('iter[:\\s]+(\\d+)[,\\s]+front[:\\s]+(\\d+)[,\\s]+discovered[:\\s]+(\\d+)')

def log_path(warps):
    return os.path.join(LOGS_DIR, f'logs_{MTX_BASE}_w{warps}_t8_l2_{L2_BY_WARPS[warps]}.txt')

def run_env():
    env = os.environ.copy()
    for k in ('PRJ', 'VORTEX_PREFIX', 'LLVM_PREFIX', 'POCL_PREFIX', 'VORTEX_HOME'):
        env.pop(k, None)
    env['TOOLDIR'] = os.path.expanduser('~/coursework/vortex3-tools')
    env['XLEN'] = '64'
    env['CCACHE_DIR'] = os.path.expanduser('~/coursework/.ccache')
    env['THREADS'] = str(BUILD_THREADS)
    env['VORTEX_WGS'] = str(WGS)
    return env

def parse(out, rc):
    attrs = {}
    m = PERF_RE.search(out)
    cycles = int(m.group(1)) if m else None
    attrs['cycles'] = cycles
    if 'VERIFY:' in out or 'Assertion' in out or 'CHECK acc' not in out:
        attrs['verdict'] = 'broken'
        return attrs
    if rc != 0:
        attrs['verdict'] = 'failed'
        return attrs
    if cycles is None or cycles <= 0:
        attrs['verdict'] = 'failed'
        return attrs
    if ALGO == 'tc':
        m = NTRINS_RE.search(out)
        attrs['ntrins'] = int(m.group(1)) if m else None
        inv = ('ntrins', attrs['ntrins'])
    elif ALGO == 'bfs':
        lv = BFS_RE.findall(out)
        attrs['n_levels'] = len(lv)
        attrs['discovered_final'] = int(lv[-1][2]) if lv else None
        inv = ('levels_discovered', (len(lv), attrs['discovered_final']))
    elif ALGO == 'sssp':
        attrs['verified'] = True
        inv = ('verified', True)
    else:
        groups, cur, prev = ([], [], -1)
        for mm in ITER_RE.finditer(out):
            i = int(mm.group(1))
            if i <= prev:
                groups.append(cur)
                cur = []
            cur.append(float(mm.group(2)))
            prev = i
        if cur:
            groups.append(cur)
        bumps = sum((1 for g in groups for a, b in zip(g, g[1:]) if a > 1e-15 and b / a > 0.95))
        attrs['n_iters'] = len(groups[0]) if groups else 0
        attrs['n_bumps'] = bumps
        inv = ('pr_clean', bumps == 0 and attrs['n_iters'] >= 2)
    if INVARIANT['value'] is None:
        INVARIANT['kind'], INVARIANT['value'] = inv
        print(f'[inv] эталон инварианта ({inv[0]}): {inv[1]}', flush=True)
    elif inv != (INVARIANT['kind'], INVARIANT['value']):
        attrs['verdict'] = 'broken'
        attrs['invariant_mismatch'] = True
        return attrs
    attrs['verdict'] = 'healthy'
    return attrs

def objective(trial):
    warps = trial.suggest_categorical('warps', WARPS_VALUES)
    l2 = L2_BY_WARPS[warps]
    os.makedirs(LOGS_DIR, exist_ok=True)
    path = log_path(warps)
    cmd = f'./run_vortex.sh {CORES} {warps} {THREADS_HW} {CLUSTERS} {L1_KIB} {l2} {L3_MIB} {DRIVER} {VORTEX_DIR} {SPLA_DIR} {MTX} {WAVE} yes {ALGO} {SOURCE_V}'
    print(f'\n[run] {DRIVER} algo={ALGO} warps={warps} threads={THREADS_HW} l2={l2} wgs={WGS} wave={WAVE} [timeout {TIMEOUT_S}s]', flush=True)
    start = time.time()
    killed = {'reason': None}
    lines = []
    proc = subprocess.Popen(cmd, shell=True, cwd=WORK_DIR, executable='/bin/bash', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=run_env(), start_new_session=True)
    logf = open(path, 'w', encoding='utf-8')
    logf.write(f'CMD: {cmd}\n')

    def on_timeout():
        killed['reason'] = 'timeout'
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    timer = None
    if TIMEOUT_S:
        import threading
        timer = threading.Timer(TIMEOUT_S, on_timeout)
        timer.start()
    try:
        for line in proc.stdout:
            lines.append(line)
            logf.write(line)
            logf.flush()
    finally:
        if timer:
            timer.cancel()
    proc.wait()
    rc = proc.returncode
    wall = time.time() - start
    out = ''.join(lines)
    logf.write(f'RETURN CODE: {rc}\n')
    if killed['reason']:
        logf.write(f'KILLED: {killed['reason']}\n')
    logf.close()
    attrs = parse(out, rc)
    attrs.update({'algo': ALGO, 'warps': warps, 'threads_hw': THREADS_HW, 'l2': l2, 'wgs': WGS, 'wave': WAVE, 'driver': DRIVER, 'mtx': MTX_BASE, 'wall_s': round(wall, 1), 'rc': rc})
    if killed['reason']:
        attrs['verdict'] = 'timeout'
    for k, v in attrs.items():
        trial.set_user_attr(k, v)
    with open(os.path.join(LOGS_DIR, 'run_progress.txt'), 'a', encoding='utf-8') as f:
        f.write(f'{time.strftime('%H:%M:%S')} warps={warps} l2={l2} verdict={attrs['verdict']} cycles={attrs.get('cycles')}\n')
    if attrs['verdict'] != 'healthy':
        raise optuna.TrialPruned(f'{attrs['verdict']}')
    return attrs['cycles']

def main():
    global ALGO, LOGS_DIR, MTX, TIMEOUT_S, MTX_BASE, DRIVER
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', required=True, choices=['pr', 'tc', 'bfs', 'sssp'])
    ap.add_argument('--driver', choices=['simx', 'rtl'], default='rtl', help='бэкенд: simx (C++-модель) или rtl (Verilator/rtlsim)')
    ap.add_argument('--study-name', default=None)
    ap.add_argument('--logs-dir', default=None)
    ap.add_argument('--mtx', default=MTX)
    ap.add_argument('--timeout', type=int, default=TIMEOUT_S)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    ALGO = args.algo
    DRIVER = args.driver
    MTX = args.mtx
    MTX_BASE = os.path.splitext(os.path.basename(MTX))[0]
    TIMEOUT_S = args.timeout
    if args.logs_dir:
        LOGS_DIR = os.path.abspath(args.logs_dir)
    else:
        LOGS_DIR = os.path.join(WORK_DIR, f'log_{DRIVER}_scal_{ALGO}_{MTX_BASE}')
    study_name = args.study_name or f'vortex-{DRIVER}-scal-{ALGO}-{MTX_BASE}'
    if args.dry_run:
        print(f'Масштабируемость ({DRIVER}): algo={ALGO}, матрица {os.path.basename(MTX)}')
        for w in WARPS_VALUES:
            print(f'  warps={w:2d} threads={THREADS_HW} L2={L2_BY_WARPS[w]} wgs={WGS} wave={WAVE} driver={DRIVER} rebuild=yes THREADS={BUILD_THREADS}')
        print(f'study={study_name} логи={LOGS_DIR} таймаут={TIMEOUT_S}s')
        return 0
    with FileLock(LOCK):
        study = optuna.create_study(study_name=study_name, storage=STORAGE, direction='minimize', sampler=GridSampler({'warps': WARPS_VALUES}), load_if_exists=True)
        for t in study.get_trials(deepcopy=False):
            if t.state == TrialState.RUNNING:
                study.tell(t._trial_id, state=TrialState.FAIL)
        done = {t.params.get('warps') for t in study.get_trials(deepcopy=False)}
        left = [w for w in WARPS_VALUES if w not in done]
        print(f'занято: {len(done)}, осталось: {left}', flush=True)
        if not left:
            print('сетка исчерпана; для пересъёма задайте новое --study-name')
            return 0
        study.optimize(objective, n_trials=len(left))
        for t in sorted(study.get_trials(deepcopy=False), key=lambda t: t.params['warps']):
            a = t.user_attrs
            print(f'  warps={t.params['warps']:2d} verdict={a.get('verdict')} cycles={a.get('cycles')} value={t.value}', flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
