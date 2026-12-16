#!/usr/bin/env python3
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
import optuna
from filelock import FileLock
from optuna.samplers import GridSampler
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.WARNING)
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
SPLA_DIR = os.path.expanduser('~/coursework/spla')
MTX = os.path.expanduser('~/coursework/email-Enron/email-Enron.mtx')
STORAGE = 'sqlite:///study.db'
LOCK_PATH = os.path.join(WORK_DIR, 'nvidia_wave.lock')
LOGS_BASE = os.path.join(WORK_DIR, 'log_nvidia_wave')
LOGS_DIR_OVERRIDE = None
WAVE_BASE = 32
TIMEOUT_S = 900
NREPS = 5
PLATFORM = 0
DEVICE = 0
SOURCE_V = 0
TC_NTRINS = 727044
BFS_LEVELS = 10
BFS_DISCOVERED = 33696
DECAY_MAX = 0.95
ALGO = 'pr'
STUDY_BASE = 'nvidia-wave'
ENV_RE = re.compile('env: (.*)')
WAVE_RE = re.compile('wave:(\\d+) mwgs:(\\d+)')
GPU_RE = re.compile('gpu\\(ms\\): ([0-9.,eE+\\- ]*)')
ITER_RE = re.compile('iter[:\\s]+(\\d+)[,\\s]+error[:\\s]+([0-9.eE+-]+)')
BFS_LINE_RE = re.compile('iter[:\\s]+(\\d+)[,\\s]+front[:\\s]+(\\d+)[,\\s]+discovered[:\\s]+(\\d+)')
NTRINS_RE = re.compile('ntrins (\\d+)')

def epoch_marker():
    lib = os.path.join(SPLA_DIR, 'build', 'libspla_x64.so')
    try:
        data = subprocess.check_output(['strings', lib], stderr=subprocess.DEVNULL)
        return data.count(b'E4-fix')
    except Exception:
        return -1

def preflight():
    m = epoch_marker()
    print(f'[preflight] spla libspla_x64.so: E4-fix marker = {m} (серия NVIDIA ожидает 0 = исправленный pr + УСЛОВНЫЙ барьер, коммит pr_update~1)', flush=True)
    if m == 1:
        print('[warn] собрана эпоха с БЕЗусловным барьером: для серии NVIDIA нужен git checkout pr_update~1 && cmake --build build -j', flush=True)
    elif m == 0:
        print('[preflight] эпоха верна', flush=True)

def logs_dir(algo):
    base = LOGS_DIR_OVERRIDE or LOGS_BASE
    return os.path.join(base, algo)

def log_path_for(algo, frac):
    return os.path.join(logs_dir(algo), f'logs_frac{frac}.txt')

def make_env(wave, wgs):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(('VORTEX_', 'POCL_')) or k == 'OCL_ICD_VENDORS':
            del env[k]
    env['SPLA_OPENCL_PLATFORM'] = str(PLATFORM)
    env['SPLA_OPENCL_DEVICE'] = str(DEVICE)
    env['SPLA_WAVE_SIZE'] = str(wave)
    env['SPLA_WGS'] = str(wgs)
    return env

def make_cmd(algo, mtx):
    common = f'--mtxpath={mtx} --niters={{nreps}} --run-ref=true --run-cpu=false --run-gpu=true --platform={PLATFORM} --device={DEVICE}'
    if algo in ('bfs', 'sssp'):
        common = f'--source={SOURCE_V} ' + common
    return f'{SPLA_DIR}/build/{algo} ' + common

def parse_iters(out):
    groups, cur, prev_idx = ([], [], -1)
    for m in ITER_RE.finditer(out):
        idx = int(m.group(1))
        if idx <= prev_idx:
            groups.append(cur)
            cur = []
        cur.append(float(m.group(2)))
        prev_idx = idx
    if cur:
        groups.append(cur)
    if not groups:
        return (0, 0)
    bumps = 0
    for g in groups:
        bumps += sum((1 for a, b in zip(g, g[1:]) if a > 1e-15 and b / a > DECAY_MAX))
    return (len(groups[0]), bumps)

def parse_bfs(out):
    lines = BFS_LINE_RE.findall(out)
    if not lines:
        return (0, None)
    first_len = len(lines)
    for i in range(1, len(lines)):
        if int(lines[i][0]) <= int(lines[i - 1][0]):
            first_len = i
            break
    return (first_len, int(lines[-1][2]))

def run_point(algo, frac, log_path):
    wave = WAVE_BASE // frac
    wgs = wave
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = make_cmd(algo, MTX).format(nreps=NREPS)
    attrs = {'algo': algo, 'frac': frac, 'wave': wave, 'wgs': wgs}
    start = time.time()
    killed = {'reason': None}
    out_lines = []
    logf = open(log_path, 'w', encoding='utf-8')
    logf.write(f'CMD: {cmd}\n')
    logf.write(f'ENV: SPLA_WAVE_SIZE={wave} SPLA_WGS={wgs} platform={PLATFORM} device={DEVICE}\n')
    logf.flush()
    proc = subprocess.Popen(cmd, shell=True, cwd=WORK_DIR, executable='/bin/bash', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=make_env(wave, wgs), start_new_session=True)

    def on_timeout():
        killed['reason'] = 'timeout'
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    timer = None
    if TIMEOUT_S:
        timer = __import__('threading').Timer(TIMEOUT_S, on_timeout)
        timer.start()
    try:
        for line in proc.stdout:
            out_lines.append(line)
            logf.write(line)
            logf.flush()
    finally:
        if timer:
            timer.cancel()
    proc.wait()
    rc = proc.returncode
    wall = time.time() - start
    out = ''.join(out_lines)
    logf.write(f'RETURN CODE: {rc}\n')
    if killed['reason']:
        logf.write(f'KILLED: {killed['reason']}\n')
    logf.close()
    attrs['wall_s'] = round(wall, 1)
    if killed['reason']:
        attrs['verdict'] = 'timeout'
        return (None, attrs)
    attrs['rc'] = rc
    m = ENV_RE.search(out)
    dev = m.group(1).strip() if m else ''
    attrs['device'] = dev[:80]
    env_ok = 'nvidia' in dev.lower()
    if not env_ok:
        attrs['note'] = 'env line does not look like NVIDIA device'
    m = WAVE_RE.search(out)
    wave_ok = False
    if m:
        got_wave, got_mwgs = (int(m.group(1)), int(m.group(2)))
        attrs['mwgs'] = got_mwgs
        wave_ok = got_wave == wave
        if not wave_ok:
            attrs['note'] = f'spla wave={got_wave}, expected {wave} (env override не сработал?)'
    else:
        attrs['note'] = attrs.get('note', '') + ' no wave:/mwgs: line'
    m = GPU_RE.search(out)
    laps = []
    if m:
        laps = [float(x) for x in m.group(1).replace(',', ' ').split()]
    if laps:
        laps_sorted = sorted(laps)
        attrs['gpu_ms_all'] = [round(x, 4) for x in laps]
        attrs['gpu_ms_min'] = laps_sorted[0]
        attrs['gpu_ms_med'] = laps_sorted[len(laps_sorted) // 2]
    mismatch = 'VERIFY:' in out or 'Assertion' in out or 'CHECK acc' not in out
    if algo == 'tc':
        m = NTRINS_RE.search(out)
        ntrins = int(m.group(1)) if m else None
        attrs['ntrins'] = ntrins
        if ntrins is not None and ntrins != TC_NTRINS:
            mismatch = True
    elif algo == 'bfs':
        n_levels, disc = parse_bfs(out)
        attrs['n_levels'] = n_levels
        attrs['discovered_final'] = disc
        if n_levels != BFS_LEVELS or disc != BFS_DISCOVERED:
            mismatch = True
    elif algo == 'sssp':
        attrs['verified'] = 'CHECK acc' in out
    else:
        n_iters, bumps = parse_iters(out)
        attrs['n_iters'] = n_iters
        attrs['n_bumps'] = bumps
    value = laps_sorted[0] if laps else None
    if not env_ok or not wave_ok:
        attrs['verdict'] = 'failed'
        return (value, attrs)
    if mismatch:
        attrs['verdict'] = 'broken'
        return (value, attrs)
    if rc != 0:
        attrs['verdict'] = 'failed'
        return (value, attrs)
    if not laps:
        attrs['verdict'] = 'failed'
        attrs['note'] = attrs.get('note', '') + ' no gpu(ms) laps parsed'
        return (None, attrs)
    if algo == 'pr':
        if attrs.get('n_iters', 0) < 2:
            attrs['verdict'] = 'failed'
            attrs['note'] = attrs.get('note', '') + ' no iter ladder parsed'
            return (None, attrs)
        attrs['verdict'] = 'converged_dirty' if attrs.get('n_bumps') else 'healthy'
    else:
        attrs['verdict'] = 'healthy'
    return (value, attrs)

def cleanup_zombies(study):
    for t in study.get_trials(deepcopy=False):
        if t.state == TrialState.RUNNING:
            dt = (time.time() - t.datetime_start.timestamp()) / 3600.0
            print(f'[cleanup] trial #{t._trial_id} висит {dt:.1f} ч -> FAIL', flush=True)
            study.tell(t._trial_id, state=TrialState.FAIL)

def objective(trial):
    frac = trial.suggest_categorical('frac', [1, 2, 4])
    log_path = log_path_for(ALGO, frac)
    print(f'\n[run] algo={ALGO} frac=1/{frac} wave={WAVE_BASE // frac} wgs={WAVE_BASE // frac} niters={NREPS} [timeout {TIMEOUT_S}s]', flush=True)
    value, attrs = run_point(ALGO, frac, log_path)
    for k, v in attrs.items():
        try:
            trial.set_user_attr(k, v)
        except Exception:
            pass
    prog = os.path.join(logs_dir(ALGO), 'run_progress.txt')
    with open(prog, 'a', encoding='utf-8') as f:
        f.write(f'{time.strftime('%H:%M:%S')} frac=1/{frac} wave={attrs['wave']} verdict={attrs['verdict']} value={value}\n')
    if value is None:
        raise optuna.TrialPruned()
    return value

def main():
    global ALGO, STUDY_BASE, NREPS, TIMEOUT_S, MTX, LOGS_DIR_OVERRIDE
    import argparse
    ap = argparse.ArgumentParser(description='wave-эксперимент на NVIDIA GPU')
    ap.add_argument('--algo', choices=['pr', 'tc', 'bfs', 'sssp', 'all'], default='all')
    ap.add_argument('--study-base', default='nvidia-wave', help='префикс имён study (итог: <base>-<algo>)')
    ap.add_argument('--niters', type=int, default=NREPS, help='повторов прогона на точку (метрика = min лапов)')
    ap.add_argument('--timeout', type=int, default=TIMEOUT_S, help='секунд на точку, 0 = без')
    ap.add_argument('--mtx', default=MTX)
    ap.add_argument('--logs-dir', default=None, metavar='PATH', help='базовая папка логов (внутри <PATH>/<algo>/logs_frac*.txt и run_progress.txt); по умолчанию log_nvidia_wave/')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    NREPS = args.niters
    TIMEOUT_S = args.timeout
    MTX = args.mtx
    STUDY_BASE = args.study_base
    LOGS_DIR_OVERRIDE = os.path.abspath(args.logs_dir) if args.logs_dir else None
    preflight()
    algos = ['pr', 'tc', 'bfs', 'sssp'] if args.algo == 'all' else [args.algo]
    if args.dry_run:
        mtx_base = os.path.splitext(os.path.basename(MTX))[0]
        print(f'Эксперимент NVIDIA wave: WAVE_BASE={WAVE_BASE}, wgs=wave, повторов={NREPS}, матрица {mtx_base}')
        for algo in algos:
            print(f'  study {STUDY_BASE}-{algo}:')
            for frac in (1, 2, 4):
                w = WAVE_BASE // frac
                print(f'    frac=1/{frac} wave={w:2d} wgs={w:2d}  cmd: {make_cmd(algo, MTX).format(nreps=NREPS)[:90]}...')
        return
    with FileLock(LOCK_PATH):
        for algo in algos:
            ALGO = algo
            name = f'{STUDY_BASE}-{algo}'
            study = optuna.create_study(study_name=name, storage=STORAGE, directions=['minimize'], sampler=GridSampler({'frac': [1, 2, 4]}), load_if_exists=True)
            cleanup_zombies(study)
            done = {tuple(sorted(t.params.items())) for t in study.get_trials(deepcopy=False)}
            n_left = 3 - len(done)
            print(f'\n=== {name}: осталось точек {max(n_left, 0)} ===', flush=True)
            if n_left <= 0:
                continue
            study.optimize(objective, n_trials=n_left)
            for t in sorted(study.get_trials(deepcopy=False), key=lambda t: t.params.get('frac', 0)):
                a = t.user_attrs
                print(f'  frac=1/{t.params['frac']} wave={a.get('wave')} verdict={a.get('verdict')} gpu_ms_min={a.get('gpu_ms_min')} value={t.value}', flush=True)
if __name__ == '__main__':
    main()
