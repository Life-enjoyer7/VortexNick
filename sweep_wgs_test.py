#!/usr/bin/env python3
import argparse
import optuna
import os
import re
import subprocess
import time
from optuna.exceptions import TrialPruned
WORK_DIR = os.path.abspath(os.path.dirname(__file__))
LOGS_DIR = os.path.join(WORK_DIR, 'log_k_sweep')
CORES = 4
CLUSTERS = 2
L1_KIB = 32
L3_MIB = 16
DRIVER = 'simx'
VORTEX_DIR = '/home/nikita/coursework/vortex3'
SPLA_DIR = '/home/nikita/coursework/spla'
MTX = '/home/nikita/coursework/email-Enron/email-Enron.mtx'
K_VALUES = [1, 2, 4, 8, 16, 32]
WARP_VALUES = [2, 4, 8, 16, 32]
THREAD_VALUES = [8, 16, 32, 64]
L2_VALUES = [1, 4, 16]
TIMEOUT_S = 8 * 3600
storage_name = 'sqlite:///study.db'
CYCLES_RE = re.compile('cycles=([0-9]+)')

def log_path(warps, threads, l2_mib, wgs):
    return os.path.join(LOGS_DIR, f'logs_{CORES}_{warps}_{threads}_{CLUSTERS}_{L1_KIB}_{l2_mib}_{L3_MIB}_wgs{wgs}.txt')

def parse_cycles(text):
    total = 0
    for line in text.splitlines():
        if 'core' in line:
            continue
        for m in CYCLES_RE.finditer(line):
            total += int(m.group(1))
    return total

def run_wgs_simulation(warps, threads, l2_mib, wgs):
    cmd = f'./run_vortex.sh {CORES} {warps} {threads} {CLUSTERS} {L1_KIB} {l2_mib} {L3_MIB} {DRIVER} {VORTEX_DIR} {SPLA_DIR} {MTX}'
    env = os.environ.copy()
    env['VORTEX_WGS'] = str(wgs)
    print(f'[run] wgs={wgs} warps={warps} threads={threads} l2={l2_mib}', flush=True)
    start = time.time()
    try:
        proc = subprocess.run(cmd, shell=True, cwd=WORK_DIR, capture_output=True, text=True, executable='/bin/bash', timeout=TIMEOUT_S, env=env)
        rc, out, err = (proc.returncode, proc.stdout or '', proc.stderr or '')
    except subprocess.TimeoutExpired:
        rc, out, err = (-1, '', f'TIMEOUT after {TIMEOUT_S}s\n')
    elapsed = time.time() - start
    h, m = (int(elapsed // 3600), int(elapsed % 3600 // 60))
    os.makedirs(LOGS_DIR, exist_ok=True)
    path = log_path(warps, threads, l2_mib, wgs)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'CMD: {cmd}\n')
        f.write(f'VORTEX_WGS: {wgs}\n')
        f.write(f'RETURN CODE: {rc}\n\n---STDOUT---\n{out}\n\n---STDERR---\n{err}\n')
        f.write(f'\n---EXECUTION TIME---\n{h}h {m}m\n')
    if rc != 0:
        print(f'[pruned] rc={rc}', flush=True)
        raise TrialPruned()
    if 'env: none' in out:
        print('[pruned] env: none', flush=True)
        raise TrialPruned()
    if 'CHECK acc' not in out:
        print('[pruned] нет CHECK acc', flush=True)
        raise TrialPruned()
    if 'VERIFY:' in out or 'VERIFY:' in err:
        print('[pruned] VERIFY (расхождение с эталоном)', flush=True)
        raise TrialPruned()
    cycles = parse_cycles(out)
    if cycles <= 0:
        print('[pruned] cycles=0', flush=True)
        raise TrialPruned()
    print(f'[done] {int(cycles)} cycles ({h}h{m}m)', flush=True)
    return int(cycles)

def objective(trial):
    k = int(trial.suggest_categorical('k', K_VALUES))
    warps = int(trial.suggest_categorical('warps', WARP_VALUES))
    threads = int(trial.suggest_categorical('threads', THREAD_VALUES))
    l2_mib = int(trial.suggest_categorical('l2_mib', L2_VALUES))
    wgs = k * threads
    if k > warps:
        raise TrialPruned()
    return run_wgs_simulation(warps, threads, l2_mib, wgs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study-name', default=None, help='имя исследования (по умолчанию vortex-wgs-allcores-<матрица>)')
    ap.add_argument('--jobs', type=int, default=1, help='n_jobs (лучше 1: пересборка общая)')
    ap.add_argument('--dry-run', action='store_true', help='только показать сетку')
    ap.add_argument('--timeout', type=int, default=None, metavar='SEC', help='таймаут на точку в секундах (по умолчанию 28800 = 8 ч)')
    ap.add_argument('--logs-dir', default=None, metavar='PATH', help='папка для логов точек и снимков VX_config.h (по умолчанию log_k_sweep рядом со скриптом); создаётся автоматически')
    args = ap.parse_args()
    global LOGS_DIR, TIMEOUT_S
    if args.logs_dir:
        LOGS_DIR = os.path.abspath(args.logs_dir)
    if args.timeout is not None:
        TIMEOUT_S = args.timeout
    if args.study_name is None:
        mtx_base = os.path.splitext(os.path.basename(MTX))[0]
        study_name = f'vortex-k-sweep-{mtx_base}'
    else:
        study_name = args.study_name
    total = len(K_VALUES) * len(WARP_VALUES) * len(THREAD_VALUES) * len(L2_VALUES)
    n_valid = sum((1 for k in K_VALUES for w in WARP_VALUES if k <= w)) * len(THREAD_VALUES) * len(L2_VALUES)
    print(f'сетка: {total} точек (k={K_VALUES} warps={WARP_VALUES} threads={THREAD_VALUES} L2={L2_VALUES})')
    print(f'валидных (k ≤ warps): {n_valid}; остальные — prune')
    print(f'фикс: cores={CORES} clusters={CLUSTERS} L1={L1_KIB}KiB L3={L3_MIB}MiB driver={DRIVER}')
    print(f'study: {study_name}   storage: {storage_name}')
    print(f'таймаут: {TIMEOUT_S}s   логи: {LOGS_DIR}\n')
    if args.dry_run:
        return 0
    search_space = {'k': K_VALUES, 'warps': WARP_VALUES, 'threads': THREAD_VALUES, 'l2_mib': L2_VALUES}
    sampler = optuna.samplers.GridSampler(search_space)
    study = optuna.create_study(study_name=study_name, direction='minimize', storage=storage_name, load_if_exists=True, sampler=sampler)
    n_complete = sum((1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE))
    if n_complete >= n_valid:
        print(f'study уже полностью посчитан ({n_complete} COMPLETE >= {n_valid}).')
        print('Для повторного прогона задай новое --study-name.')
        return 0
    study.optimize(objective, n_trials=total, n_jobs=args.jobs)
    if any((t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)):
        print('\nBest params:', study.best_params)
        print('Best value:', study.best_value)
    else:
        print('\nнет завершённых попыток — лучшие параметры недоступны.')
if __name__ == '__main__':
    main()
