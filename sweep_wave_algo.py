#!/usr/bin/env python3
import argparse
import json
import itertools
import numpy as np
import optuna
import os
import re
import signal
import shutil
import sqlite3
import subprocess
import threading
import time
from filelock import FileLock
from optuna.exceptions import TrialPruned
WORK_DIR = os.path.abspath(os.path.dirname(__file__))
CORES = 4
CLUSTERS = 2
L1_KIB = 32
L3_MIB = 16
DRIVER = 'simx'
VORTEX_DIR = '/home/nikita/coursework/vortex3'
SPLA_DIR = '/home/nikita/coursework/spla'
MTX = '/home/nikita/coursework/email-Enron/email-Enron.mtx'
WARP_VALUES = [2, 4, 8, 16, 32]
FRAC_VALUES = [1, 2, 4]
K_FIXED = 1
K_SWEEP_STUDY = 'vortex-k-sweep-email-Enron-v3fix-rerun_'
STORAGE = 'sqlite:///' + os.path.join(WORK_DIR, 'study.db')
TIMEOUT_S = 12600
ALGO = 'tc'
WGS_MODE = 'wave'
SOURCE_V = 0
LOGS_DIR_OVERRIDE = None
CYCLES_RE = re.compile('cycles=([0-9]+)')
WAVE_LINE_RE = re.compile('wave:(\\d+)\\s+mwgs:(\\d+)')
PROG_RE = re.compile('(mxv|vxm|mxmT_masked|reduce_wide|reduce_small)WARP_SIZE(\\d+)BLOCK_SIZE(\\d+)')
NTRINS_RE = re.compile('-\\s*ntrins\\s+(-?\\d+)')
BFS_ITER_RE = re.compile('-\\s*iter\\s+(\\d+)\\s+front\\s+(\\d+)\\s+discovered\\s+(\\d+)')
INVARIANT = {'kind': None, 'value': None}

def derive_optima(override=None):
    override = override or {}
    db_path = os.path.join(WORK_DIR, 'study.db')
    db = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    try:
        choices = {}
        for name, dj in db.execute('select distinct p.param_name, p.distribution_json from trial_params p join trials t on t.trial_id=p.trial_id where t.study_id=(select study_id from studies where study_name=?)', (K_SWEEP_STUDY,)):
            choices[name] = json.loads(dj)['attributes']['choices']
        rows = db.execute("\n            select v.value,\n              max(case when p.param_name='k' then p.param_value end),\n              max(case when p.param_name='warps' then p.param_value end),\n              max(case when p.param_name='threads' then p.param_value end),\n              max(case when p.param_name='l2_mib' then p.param_value end)\n            from trials t\n            join study_directions sd on sd.study_id=t.study_id\n            join studies s on s.study_id=sd.study_id and s.study_name=?\n            join trial_values v on v.trial_id=t.trial_id\n            join trial_params p on p.trial_id=t.trial_id\n            where t.state='COMPLETE'\n            group by t.trial_id\n            ", (K_SWEEP_STUDY,)).fetchall()
    finally:
        db.close()
    pts = []
    for value, k_i, w_i, t_i, l2_i in rows:
        pts.append((float(value), choices['k'][int(k_i)], choices['warps'][int(w_i)], choices['threads'][int(t_i)], choices['l2_mib'][int(l2_i)]))
    k1 = [p for p in pts if p[1] == K_FIXED]
    optima = {}
    for w in WARP_VALUES:
        cand = [p for p in k1 if p[2] == w]
        if not cand:
            raise SystemExit(f'[FATAL] в k-sweep нет COMPLETE-точек k=1 для warps={w}')
        best = min(cand)
        optima[w] = {'threads': best[3], 'l2': best[4], 'cycles_ref': best[0]}
    for w, (th, l2) in override.items():
        if w in optima:
            optima[w]['threads'] = th
            optima[w]['l2'] = l2
            optima[w]['cycles_ref'] = float('nan')
    return optima

def parse_cycles(text):
    total = 0
    for line in text.splitlines():
        if 'core' in line:
            continue
        for m in CYCLES_RE.finditer(line):
            total += int(m.group(1))
    return total

def logs_dir():
    if LOGS_DIR_OVERRIDE:
        return LOGS_DIR_OVERRIDE
    return os.path.join(WORK_DIR, f'log_wave_{ALGO}')

def _run_env(wgs):
    env = os.environ.copy()
    shell_wgs = env.get('VORTEX_WGS')
    env['VORTEX_WGS'] = str(wgs)
    if shell_wgs not in (None, str(wgs)):
        print(f'[warn] VORTEX_WGS={shell_wgs} из оболочки перебит на {wgs} (протокол эксперимента)', flush=True)
    return env

def run_point(warps, threads, l2_mib, wave, wgs, rebuild, log_path):
    cmd = f'./run_vortex.sh {CORES} {warps} {threads} {CLUSTERS} {L1_KIB} {l2_mib} {L3_MIB} {DRIVER} {VORTEX_DIR} {SPLA_DIR} {MTX} {wave} {rebuild} {ALGO} {SOURCE_V}'
    print(f'[run] algo={ALGO} warps={warps} threads={threads} l2={l2_mib} wave={wave} wgs={wgs} rebuild={rebuild} [timeout {TIMEOUT_S}s]', flush=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    start = time.time()
    killed = {'reason': None}
    out_lines = []
    proc = subprocess.Popen(cmd, shell=True, cwd=WORK_DIR, executable='/bin/bash', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=_run_env(wgs), start_new_session=True)

    def watchdog():
        killed['reason'] = 'timeout'
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    timer = threading.Timer(TIMEOUT_S, watchdog) if TIMEOUT_S > 0 else None
    if timer is not None:
        timer.start()
    logf = open(log_path, 'w', encoding='utf-8')
    logf.write(f'CMD: {cmd}\n')
    logf.write(f'VORTEX_NUM_THREADS(wave): {wave}\nVORTEX_WGS: {wgs}\n')
    logf.write(f'REBUILD: {rebuild}\nALGO: {ALGO}\n')
    logf.write('\n---STDOUT+STDERR (live)---\n')
    logf.flush()
    try:
        for line in proc.stdout:
            out_lines.append(line)
            logf.write(line)
            logf.flush()
            m = NTRINS_RE.search(line)
            if m:
                print(f'    [tc] ntrins={m.group(1)} (+{time.time() - start:.0f}s)', flush=True)
            m = BFS_ITER_RE.search(line)
            if m:
                print(f'    [bfs] level {m.group(1)}: front={m.group(2)} discovered={m.group(3)} (+{time.time() - start:.0f}s)', flush=True)
        if killed['reason'] is None:
            rest = proc.stdout.read()
            if rest:
                out_lines.append(rest)
                logf.write(rest)
    except KeyboardInterrupt:
        killed['reason'] = 'interrupted'
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        rc_i = proc.wait()
        if timer is not None:
            timer.cancel()
        _write_footer(logf, 'interrupted', rc_i, start, warps, threads, l2_mib, wave, wgs, rebuild, log_path)
        raise
    finally:
        if timer is not None:
            timer.cancel()
    rc = proc.wait()
    wall_s = time.time() - start
    out = ''.join(out_lines)
    _write_footer(logf, killed['reason'] or f'rc{rc}', rc, start, warps, threads, l2_mib, wave, wgs, rebuild, log_path)
    progress = os.path.join(logs_dir(), 'run_progress.txt')
    with open(progress, 'a', encoding='utf-8') as f:
        f.write(f'{time.strftime('%F %T')} algo={ALGO} warps={warps} threads={threads} l2={l2_mib} wave={wave} wgs={wgs} rebuild={rebuild} rc={rc} killed={killed['reason']} wall={wall_s:.0f}s log={os.path.basename(log_path)}\n')
    return (rc, killed['reason'], out, wall_s)

def _write_footer(logf, verdict, rc, start, warps, threads, l2_mib, wave, wgs, rebuild, log_path):
    wall_s = time.time() - start
    h, m = (int(wall_s // 3600), int(wall_s % 3600 // 60))
    logf.write(f'\n---FOOTER---\nRETURN CODE: {rc}\nVERDICT: {verdict}\n')
    logf.write(f'---EXECUTION TIME---\n{h}h {m}m ({wall_s:.0f}s)\n')
    logf.close()

def log_path_for(warps, threads, l2_mib, wgs, wave):
    mtx_base = os.path.splitext(os.path.basename(MTX))[0]
    return os.path.join(logs_dir(), f'logs_{mtx_base}_w{warps}_t{threads}_l2_{l2_mib}_wgs{wgs}_wave{wave}.log')
LAST_HW = {'key': None}

def objective(trial):
    warps = int(trial.suggest_categorical('warps', WARP_VALUES))
    frac = int(trial.suggest_categorical('frac', FRAC_VALUES))
    opt = OPTIMA[warps]
    threads = opt['threads']
    l2_mib = opt['l2']
    wave = threads // frac
    wgs = threads if WGS_MODE == 'fixed' else wave
    if wave < 1:
        raise TrialPruned(f'wave={wave} < 1')
    trial.set_user_attr('algo', ALGO)
    trial.set_user_attr('threads_hw', threads)
    trial.set_user_attr('wave', wave)
    trial.set_user_attr('wgs', wgs)
    trial.set_user_attr('l2', l2_mib)
    trial.set_user_attr('frac', frac)
    trial.set_user_attr('source', SOURCE_V)
    trial.set_user_attr('wgs_mode', WGS_MODE)
    hw_key = (warps, threads, l2_mib)
    rebuild = 'no' if LAST_HW['key'] == hw_key else 'yes'
    path = log_path_for(warps, threads, l2_mib, wgs, wave)
    rc, killed, out, wall_s = run_point(warps, threads, l2_mib, wave, wgs, rebuild, path)
    if rc == 2 and rebuild == 'no':
        print('[warn] rebuild=no отклонён (код 2), повторяю с rebuild=yes', flush=True)
        rebuild = 'yes'
        rc, killed, out, wall_s = run_point(warps, threads, l2_mib, wave, wgs, rebuild, path)
    if rebuild == 'yes' and rc != 2:
        LAST_HW['key'] = hw_key
        cfg = os.path.join(VORTEX_DIR, 'build', 'sw', 'VX_config.h')
        if os.path.exists(cfg):
            shutil.copyfile(cfg, os.path.join(logs_dir(), f'VX_config.h.w{warps}t{threads}l2_{l2_mib}'))
    trial.set_user_attr('wall_s', round(wall_s, 1))
    trial.set_user_attr('rc', rc)
    wave_line = WAVE_LINE_RE.search(out)
    if wave_line and int(wave_line.group(1)) != wave:
        print(f'[warn] spla увидела wave:{wave_line.group(1)} вместо {wave}!', flush=True)
        trial.set_user_attr('wave_mismatch', True)
    progs = PROG_RE.findall(out)
    if progs:
        trial.set_user_attr('kernels', ','.join(sorted({f'{n}W{w}B{b}' for n, w, b in progs})))
        bad = [f'{n}W{w}B{b}' for n, w, b in progs if int(w) != wave]
        if bad:
            print(f'[warn] ядра с чужой WARP_SIZE: {bad} (ожидалась {wave})', flush=True)
            trial.set_user_attr('prog_mismatch', True)
    ntrins = None
    levels = []
    if ALGO == 'tc':
        m = NTRINS_RE.search(out)
        ntrins = int(m.group(1)) if m else None
        trial.set_user_attr('ntrins', ntrins)
    elif ALGO == 'bfs':
        levels = [(int(a), int(b), int(c)) for a, b, c in BFS_ITER_RE.findall(out)]
        trial.set_user_attr('n_levels', len(levels))
        if levels:
            trial.set_user_attr('discovered_final', levels[-1][2])
            trial.set_user_attr('front_max', max((lv[1] for lv in levels)))
    else:
        trial.set_user_attr('verified', True)
    if killed == 'timeout':
        trial.set_user_attr('verdict', 'timeout')
        raise TrialPruned(f'timeout: {TIMEOUT_S}s exceeded')
    if rc != 0:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned(f'failed: rc={rc}')
    if 'env: none' in out:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned('accelerator did not initialize (env: none)')
    if 'CHECK acc' not in out:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned("no 'CHECK acc' in output")
    if 'VERIFY:' in out:
        n_verify = out.count('VERIFY:')
        print(f'[broken] VERIFY: {n_verify} расхождений с эталоном!', flush=True)
        trial.set_user_attr('verdict', 'broken')
        trial.set_user_attr('n_verify', n_verify)
        raise TrialPruned(f'broken: {n_verify} VERIFY mismatches')
    if ALGO == 'tc':
        if ntrins is None:
            trial.set_user_attr('verdict', 'failed')
            raise TrialPruned("no ' - ntrins' line in output")
        inv = ('ntrins', ntrins)
    elif ALGO == 'bfs':
        if not levels:
            trial.set_user_attr('verdict', 'failed')
            raise TrialPruned('no bfs iter lines in output')
        inv = ('levels_discovered', (len(levels), levels[-1][2]))
    else:
        inv = ('verified', True)
    if INVARIANT['value'] is None:
        INVARIANT['kind'], INVARIANT['value'] = inv
        print(f'[inv] эталон инварианта ({inv[0]}): {inv[1]}', flush=True)
    elif INVARIANT['value'] != inv[1]:
        print(f'[warn] ИНВАРИАНТ РАЗЪЕХАЛСЯ: {inv} != ({INVARIANT['kind']}, {INVARIANT['value']}) — результат зависит от конфигурации!', flush=True)
        trial.set_user_attr('invariant_mismatch', True)
    cycles = parse_cycles(out)
    if cycles <= 0:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned('cycles=0')
    trial.set_user_attr('verdict', 'healthy')
    extra = f'ntrins={ntrins}' if ALGO == 'tc' else f'levels={len(levels)} discovered={levels[-1][2]}' if ALGO == 'bfs' else 'exact-check passed'
    print(f'[done] {ALGO} warps={warps} wave={wave}: {cycles} cycles ({extra}) wall={wall_s:.0f}s', flush=True)
    return int(cycles)

def _grid_order(study):
    canon = ('frac', 'warps')
    if study is None:
        return canon
    trials = [t for t in study.get_trials(deepcopy=False) if t.state.name == 'COMPLETE' and t.system_attrs.get('grid_id') is not None]
    if not trials:
        return canon
    vals = {'warps': WARP_VALUES, 'frac': FRAC_VALUES}
    for o in (canon, ('warps', 'frac')):
        grids = list(itertools.product(*[vals[k] for k in o]))
        rng = np.random.RandomState(0)
        rng.shuffle(grids)
        if all((tuple(grids[t.system_attrs['grid_id']]) == tuple((t.params[k] for k in o)) for t in trials)):
            return o
    print('[warn] ни один порядок ключей GridSampler не согласован с сохранёнными grid_id study — возможен пересъём чужих ячеек!', flush=True)
    return canon

def _make_grid_sampler(study_name):
    try:
        pre = optuna.load_study(study_name=study_name, storage=STORAGE)
    except KeyError:
        pre = None
    order = _grid_order(pre)
    vals = {'warps': WARP_VALUES, 'frac': FRAC_VALUES}
    return optuna.samplers.GridSampler({k: vals[k] for k in order})

def cleanup_zombies(study):
    zombies = study.get_trials(states=[optuna.trial.TrialState.RUNNING])
    for t in zombies:
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL, None)
    if zombies:
        print(f'[cleanup] {len(zombies)} зомби-RUNNING помечено как FAIL.')

def parse_opt_override(s):
    out = {}
    if not s:
        return out
    for item in s.split(','):
        w, th, l2 = item.split(':')
        out[int(w)] = (int(th), int(l2))
    return out
OPTIMA = None

def main():
    global OPTIMA, TIMEOUT_S, MTX, ALGO, SOURCE_V, LOGS_DIR_OVERRIDE, WGS_MODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--algo', required=True, choices=['tc', 'bfs', 'sssp'], help='какой алгоритм spla гонять')
    ap.add_argument('--study-name', default=None, help='имя study (по умолчанию vortex-wave-<algo>-<матрица>)')
    ap.add_argument('--dry-run', action='store_true', help='показать план (сетку) и ничего не запускать')
    ap.add_argument('--timeout', type=int, default=TIMEOUT_S, help=f'таймаут на точку, с (по умолчанию {TIMEOUT_S} = 3.5 ч; 0 = без ограничения)')
    ap.add_argument('--source', type=int, default=SOURCE_V, help='стартовая вершина bfs (по умолчанию 0; для tc игнорируется)')
    ap.add_argument('--opt-override', default=None, metavar='W:TH:L2[,...]', help="переопределить оптимумы k-sweep, напр. '4:16:4'")
    ap.add_argument('--mtx', default=MTX, metavar='PATH', help='матрица .mtx (по умолчанию email-Enron)')
    ap.add_argument('--wgs-mode', choices=['wave', 'fixed'], default='wave', help='wgs=wave (прежний протокол tc/bfs) или wgs=threads* (протокол pr-эксперимента sweep_wave_frac: меняем только волну, ширина CTA элементных/mxmT-ядер фиксирована на оптимуме k=1)')
    ap.add_argument('--logs-dir', default=None, metavar='PATH', help='папка для логов точек, run_progress.txt и снимков VX_config.h (по умолчанию log_wave_<algo> рядом со скриптом); создаётся автоматически. Используйте отдельную папку на эпоху/запуск, чтобы повторы и разные study не перезатирали логи друг друга')
    args = ap.parse_args()
    ALGO = args.algo
    TIMEOUT_S = args.timeout
    SOURCE_V = args.source
    MTX = args.mtx
    LOGS_DIR_OVERRIDE = os.path.abspath(args.logs_dir) if args.logs_dir else None
    WGS_MODE = args.wgs_mode
    mtx_base = os.path.splitext(os.path.basename(MTX))[0]
    study_name = args.study_name or f'vortex-wave-{ALGO}-{mtx_base}'
    OPTIMA = derive_optima(parse_opt_override(args.opt_override))
    print('=' * 78)
    print(f'Эксперимент: волна vs варп — {ALGO.upper()} (wgs = {('wave' if WGS_MODE == 'wave' else 'threads* (fixed)')}), матрица {mtx_base}' + (f', source={SOURCE_V}' if ALGO == 'bfs' else ''))
    print(f'Оптимумы k-sweep (k={K_FIXED}), автоматически из study.db:')
    for w in WARP_VALUES:
        o = OPTIMA[w]
        print(f'  warps={w:2d}: threads*={o['threads']}, L2*={o['l2']} MiB')
    print('-' * 78)
    print(f'{'warps':>5} {'threads*':>8} {'L2*':>4} | {'wave=T':>7} {'wave=T/2':>8} {'wave=T/4':>8}   (wgs = wave)')
    for w in WARP_VALUES:
        t = OPTIMA[w]['threads']
        print(f'{w:>5} {t:>8} {OPTIMA[w]['l2']:>4} | {t:>7} {t // 2:>8} {t // 4:>8}')
    print('=' * 78)
    print(f'точек: {len(WARP_VALUES) * len(FRAC_VALUES)}   study: {study_name}')
    print(f'storage: {STORAGE}   логи: {logs_dir()}   таймаут: {('∞' if TIMEOUT_S <= 0 else str(TIMEOUT_S) + 's')}')
    print('пересборок Vortex: ≥5 (по одной на warps-группу; GridSampler может перемешать порядок)')
    if ALGO == 'tc':
        print('оценка точки: 15-90 мин (mxmT на хабах Enron тяжёл); w16/w32 медленнее в разы')
    else:
        print('оценка точки: ~уровней×(2-10 мин) — bfs от вершины 0; w16/w32 медленнее в разы')
    if args.dry_run:
        return 0
    os.makedirs(logs_dir(), exist_ok=True)
    lock = FileLock(os.path.join(WORK_DIR, 'wave_algo.lock'), timeout=0)
    try:
        lock.acquire()
    except Exception:
        raise SystemExit('[FATAL] другой экземпляр уже работает (wave_algo.lock)')
    try:
        sampler = _make_grid_sampler(study_name)
        study = optuna.create_study(study_name=study_name, direction='minimize', storage=STORAGE, load_if_exists=True, sampler=sampler)
        cleanup_zombies(study)
        import sqlite3 as _sq
        _db = _sq.connect(STORAGE.replace('sqlite:///', ''))
        _sid = _db.execute('SELECT study_id FROM studies WHERE study_name=?', (study_name,)).fetchone()[0]
        _nums = [n for n, in _db.execute('SELECT number FROM trials WHERE study_id=?', (_sid,))]
        _db.close()
        _dups = {n for n in _nums if _nums.count(n) > 1}
        if _dups:
            print(f'[FATAL] дубликаты number в trials: {_dups} — оптика optuna скрыта, свип невозможен. Почините нумерацию вручную.', flush=True)
            return 1
        grid = [(w, f) for w in WARP_VALUES for f in FRAC_VALUES]
        done = {(t.params.get('warps'), t.params.get('frac')) for t in study.get_trials(deepcopy=False)}
        unvisited = [c for c in grid if c not in done]
        print(f'ячеек занято: {len(done)}, осталось: {len(unvisited)} {unvisited}', flush=True)
        if not unvisited:
            print('study уже содержит все ячейки сетки (сетка исчерпана). Для повторного прогона задай новое --study-name.')
            return 0
        study.optimize(objective, n_trials=len(unvisited), n_jobs=1)
        print('\n=== ИТОГ ===')
        for t in study.trials:
            p, a = (t.params, t.user_attrs)
            val = t.value if t.value is not None else '-'
            inv = a.get('ntrins') if ALGO == 'tc' else f'{a.get('n_levels')}/{a.get('discovered_final')}'
            print(f'warps={p.get('warps'):>2} frac={p.get('frac')} wave={a.get('wave'):>3} verdict={str(a.get('verdict')):>8} cycles={val} inv={inv} wall={a.get('wall_s')}s')
    finally:
        lock.release()
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
