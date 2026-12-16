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
LOGS_DIR = os.path.join(WORK_DIR, 'log_wave_frac')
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
STORAGE = 'sqlite:///study.db'
TIMEOUT_S = 0
KILL_ENABLED = True
BROKEN_ERR = 1e-06
DECAY_MAX = 0.95
PLATEAU_STREAK = 4
PLATEAU_WINDOW = 7
PLATEAU_SPAN = 2.0
PLATEAU_CNT_WIN = 6
PLATEAU_CNT = 4
MAX_ITER_LINES = 200

def kill_decision(errs):
    if not KILL_ENABLED:
        return False
    if len(errs) >= MAX_ITER_LINES:
        return True
    if errs[-1] <= BROKEN_ERR:
        return False
    streak = 0
    for i in range(len(errs) - 1, 0, -1):
        if errs[i - 1] > 0 and errs[i] / errs[i - 1] > DECAY_MAX:
            streak += 1
        else:
            break
    if streak >= PLATEAU_STREAK:
        return True
    if len(errs) >= PLATEAU_WINDOW:
        w = errs[-PLATEAU_WINDOW:]
        if min(w) > 0 and errs[-2] > 0 and (errs[-1] / errs[-2] > DECAY_MAX) and (max(w) < PLATEAU_SPAN * min(w)):
            return True
    if len(errs) >= PLATEAU_CNT_WIN + 1:
        tail = errs[-(PLATEAU_CNT_WIN + 1):]
        cnt = sum((1 for a, b in zip(tail, tail[1:]) if a > 0 and b / a > DECAY_MAX))
        if cnt >= PLATEAU_CNT:
            return True
    return False

def analyze_iters(errs):
    bumps = 0
    for i in range(1, len(errs)):
        if errs[i - 1] > 0 and errs[i] / errs[i - 1] > DECAY_MAX:
            bumps += 1
    return bumps
CYCLES_RE = re.compile('cycles=([0-9]+)')
ITER_RE = re.compile('-\\s*iter\\s+(\\d+)\\s+error\\s+([0-9.eE+-]+)')
MXV_PROG_RE = re.compile('mxvWARP_SIZE(\\d+)BLOCK_SIZE(\\d+)')
WAVE_LINE_RE = re.compile('wave:(\\d+)\\s+mwgs:(\\d+)')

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

def run_point(warps, threads, l2_mib, wave, wgs, rebuild, log_path):
    cmd = f'./run_vortex.sh {CORES} {warps} {threads} {CLUSTERS} {L1_KIB} {l2_mib} {L3_MIB} {DRIVER} {VORTEX_DIR} {SPLA_DIR} {MTX} {wave} {rebuild}'
    env = os.environ.copy()
    env['VORTEX_WGS'] = str(wgs)
    limits = []
    if KILL_ENABLED:
        limits.append('plateau-kill')
    if TIMEOUT_S > 0:
        limits.append(f'timeout {TIMEOUT_S}s')
    print(f'[run] warps={warps} threads={threads} l2={l2_mib} wave={wave} wgs={wgs} rebuild={rebuild} [{(', '.join(limits) if limits else 'без ограничений')}]', flush=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    start = time.time()
    iters = []
    killed = {'reason': None}
    out_lines = []
    proc = subprocess.Popen(cmd, shell=True, cwd=WORK_DIR, executable='/bin/bash', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)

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
    logf.write(f'VORTEX_WGS: {wgs}\nVORTEX_NUM_THREADS(wave): {wave}\n')
    logf.write(f'REBUILD: {rebuild}\n\n---STDOUT+STDERR (live)---\n')
    logf.flush()

    def finish(verdict_, rc_):
        wall_s = time.time() - start
        h, m = (int(wall_s // 3600), int(wall_s % 3600 // 60))
        logf.write(f'\n---FOOTER---\nRETURN CODE: {rc_}\nVERDICT: {verdict_}\n')
        logf.write(f'ITER LINES: {iters}\n')
        logf.write(f'---EXECUTION TIME---\n{h}h {m}m ({wall_s:.0f}s)\n')
        logf.close()
        progress = os.path.join(LOGS_DIR, 'run_progress.txt')
        with open(progress, 'a', encoding='utf-8') as f:
            f.write(f'{time.strftime('%F %T')} warps={warps} threads={threads} l2={l2_mib} wave={wave} wgs={wgs} rebuild={rebuild} rc={rc_} verdict={verdict_} wall={wall_s:.0f}s log={os.path.basename(log_path)}\n')
        return wall_s
    try:
        for line in proc.stdout:
            out_lines.append(line)
            logf.write(line)
            logf.flush()
            m = ITER_RE.search(line)
            if m:
                it, err = (int(m.group(1)), float(m.group(2)))
                ratio = f' ×{err / iters[-1][1]:.2f}' if iters and iters[-1][1] > 0 else ''
                iters.append((it, err))
                print(f'    [iter {it}] error {err:.6e}{ratio} (+{time.time() - start:.0f}s)', flush=True)
                if KILL_ENABLED and killed['reason'] is None:
                    errs = [e for _, e in iters]
                    if kill_decision(errs):
                        killed['reason'] = 'broken'
                        print(f'[kill] плато ре-инъекции: {len(errs)} iter-строк, последняя {errs[-1]:.3e} (затухания нет ≥{PLATEAU_STREAK} шагов)', flush=True)
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        break
        if killed['reason'] is None:
            rest = proc.stdout.read()
            if rest:
                out_lines.append(rest)
                logf.write(rest)
    except KeyboardInterrupt:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        rc_i = proc.wait()
        if timer is not None:
            timer.cancel()
        finish('interrupted', rc_i)
        raise
    finally:
        if timer is not None:
            timer.cancel()
    rc = proc.wait()
    wall_s = time.time() - start
    out = ''.join(out_lines)
    verdict = 'ok'
    if killed['reason'] == 'timeout':
        verdict = 'timeout'
    elif killed['reason'] == 'broken':
        verdict = 'broken'
    elif rc == 2:
        verdict = 'rebuild_mismatch'
    elif rc != 0:
        verdict = 'failed'
    wall_s = finish(verdict, rc)
    return (rc, verdict, iters, out, wall_s)

def log_path_for(warps, threads, l2_mib, wgs, wave):
    mtx_base = os.path.splitext(os.path.basename(MTX))[0]
    return os.path.join(LOGS_DIR, f'logs_{mtx_base}_w{warps}_t{threads}_l2_{l2_mib}_wgs{wgs}_wave{wave}.txt')
LAST_HW = {'key': None}

def objective(trial):
    warps = int(trial.suggest_categorical('warps', WARP_VALUES))
    frac = int(trial.suggest_categorical('frac', FRAC_VALUES))
    opt = OPTIMA[warps]
    threads = opt['threads']
    l2_mib = opt['l2']
    wave = threads // frac
    wgs = wave if WGS_MODE == 'wave' else K_FIXED * threads
    if wave < 1:
        raise TrialPruned(f'wave={wave} < 1')
    trial.set_user_attr('threads_hw', threads)
    trial.set_user_attr('wave', wave)
    trial.set_user_attr('wgs', wgs)
    trial.set_user_attr('l2', l2_mib)
    trial.set_user_attr('frac', frac)
    trial.set_user_attr('wgs_mode', WGS_MODE)
    trial.set_user_attr('cycles_ref_k1', opt['cycles_ref'])
    hw_key = (warps, threads, l2_mib)
    rebuild = 'no' if LAST_HW['key'] == hw_key else 'yes'
    path = log_path_for(warps, threads, l2_mib, wgs, wave)
    rc, verdict, iters, out, wall_s = run_point(warps, threads, l2_mib, wave, wgs, rebuild, path)
    if rc == 2 and rebuild == 'no':
        print('[warn] rebuild=no отклонён (код 2), повторяю с rebuild=yes', flush=True)
        rebuild = 'yes'
        rc, verdict, iters, out, wall_s = run_point(warps, threads, l2_mib, wave, wgs, rebuild, path)
    if rebuild == 'yes' and rc != 2:
        LAST_HW['key'] = hw_key
        cfg = os.path.join(VORTEX_DIR, 'build', 'sw', 'VX_config.h')
        if os.path.exists(cfg):
            shutil.copyfile(cfg, os.path.join(LOGS_DIR, f'VX_config.h.w{warps}t{threads}l2_{l2_mib}'))
    iter0 = iters[0][1] if iters else None
    trial.set_user_attr('iter0_error', iter0)
    trial.set_user_attr('wall_s', round(wall_s, 1))
    trial.set_user_attr('rc', rc)
    mxv_prog = MXV_PROG_RE.search(out)
    if mxv_prog:
        trial.set_user_attr('mxv_prog', mxv_prog.group(0))
        w_prog, b_prog = (int(mxv_prog.group(1)), int(mxv_prog.group(2)))
        if w_prog != wave or b_prog != min(wgs, wave):
            print(f'[warn] mxv-программа W{w_prog}/B{b_prog} != ожидаемой W{wave}/B{min(wgs, wave)} — проверьте лог!', flush=True)
    wave_line = WAVE_LINE_RE.search(out)
    if wave_line and int(wave_line.group(1)) != wave:
        print(f'[warn] spla увидела wave:{wave_line.group(1)} вместо {wave}!', flush=True)
    n_bumps = analyze_iters([e for _, e in iters])
    max_err = max((e for _, e in iters), default=None)
    trial.set_user_attr('n_iters', len(iters))
    trial.set_user_attr('max_iter_error', max_err)
    trial.set_user_attr('n_bumps', n_bumps)
    if verdict == 'broken':
        e0 = f'{iter0:.6e}' if iter0 is not None else '?'
        last = f'{iters[-1][1]:.3e}' if iters else '?'
        print(f'[broken] плато ре-инъекции: {len(iters)} iter-строк, iter0={e0}, последняя {last} — затухания нет, pr не вышел бы никогда', flush=True)
        trial.set_user_attr('verdict', 'broken')
        raise TrialPruned('broken: non-converging pr loop (plateau)')
    if verdict in ('timeout', 'failed', 'rebuild_mismatch'):
        trial.set_user_attr('verdict', verdict)
        raise TrialPruned(f'{verdict}: rc={rc}')
    if 'env: none' in out:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned('accelerator did not initialize (env: none)')
    if 'CHECK acc' not in out:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned("no 'CHECK acc' in output")
    if 'VERIFY:' in out:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned('VERIFY: mismatch with reference')
    cycles = parse_cycles(out)
    if cycles <= 0:
        trial.set_user_attr('verdict', 'failed')
        raise TrialPruned('cycles=0')
    dirty = n_bumps > 0
    trial.set_user_attr('verdict', 'converged_dirty' if dirty else 'healthy')
    if dirty:
        print(f'[dirty] сошлось за {len(iters)} итераций с {n_bumps} горбом(ами) (max error {max_err:.3e}) — транзиентная порча; cycles несравнимы с чистыми точками', flush=True)
    print(f'[done] warps={warps} wave={wave}: {cycles} cycles, {len(iters)} итераций, e0={iter0:.3e}, горбов={n_bumps}', flush=True)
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
WGS_MODE = 'fixed'

def main():
    global OPTIMA, TIMEOUT_S, MTX, KILL_ENABLED, WGS_MODE, LOGS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--study-name', default=None, help='имя study (по умолчанию vortex-wave-frac-<матрица>)')
    ap.add_argument('--dry-run', action='store_true', help='показать план (сетку) и ничего не запускать')
    ap.add_argument('--timeout', type=int, default=TIMEOUT_S, help='таймаут на точку, с; 0 = без ограничения (по умолчанию 0)')
    ap.add_argument('--no-kill', action='store_true', help='выключить plateau-kill (по умолчанию ВКЛЮЧЁН: 4 подряд итерации без затухания ratio>0.95 при error>eps убивают точку как перманентную порчу; легитимную сходимость ×0.85 правило не трогает)')
    ap.add_argument('--wgs-mode', choices=['fixed', 'wave'], default='fixed', help='fixed: wgs=threads* (протокол исторических study и якорей A1/A3); wave: wgs=wave (канонический протокол wave-экспериментов, совпадает с sweep_wave_algo)')
    ap.add_argument('--logs-dir', default=None, metavar='PATH', help='папка для логов точек, run_progress.txt и снимков VX_config.h (по умолчанию log_wave_frac рядом со скриптом); создаётся автоматически')
    ap.add_argument('--opt-override', default=None, metavar='W:TH:L2[,...]', help="переопределить оптимумы k-sweep, напр. '4:16:4'")
    ap.add_argument('--mtx', default=MTX, metavar='PATH', help='матрица .mtx (по умолчанию email-Enron; на bcsstk33 точки wave=T/2 ожидаются здоровыми — баг B4 матрице-зависим)')
    args = ap.parse_args()
    TIMEOUT_S = args.timeout
    KILL_ENABLED = not args.no_kill
    WGS_MODE = args.wgs_mode
    if args.logs_dir:
        LOGS_DIR = os.path.abspath(args.logs_dir)
    MTX = args.mtx
    mtx_base = os.path.splitext(os.path.basename(MTX))[0]
    study_name = args.study_name or f'vortex-wave-frac-{mtx_base}'
    is_enron = 'email-Enron' in MTX
    OPTIMA = derive_optima(parse_opt_override(args.opt_override))
    print('=' * 78)
    print(f'Эксперимент: волна vs варп (k=1, wgs={('wave' if WGS_MODE == 'wave' else str(K_FIXED) + '×threads')}), матрица {mtx_base}')
    print(f'Оптимумы k-sweep (k={K_FIXED}), автоматически из study.db:')
    for w in WARP_VALUES:
        o = OPTIMA[w]
        print(f'  warps={w:2d}: threads*={o['threads']}, L2*={o['l2']} MiB, cycles_ref={o['cycles_ref'] / 1000000.0:.2f}M')
    print('-' * 78)
    print(f'{'warps':>5} {'threads*':>8} {'L2*':>4} {'wgs':>4} | {'wave=T':>7} {'wave=T/2':>8} {'wave=T/4':>8} | ожидание')
    for w in WARP_VALUES:
        o = OPTIMA[w]
        t = o['threads']
        exp = ''
        if t == 8:
            if is_enron:
                exp = 'wave4 → баг mxv@B4: плато ~6e-6 после ~35 итераций ' + ('→ kill по plateau-правилу' if KILL_ENABLED else '→ без kill: бесконечный цикл')
            else:
                exp = 'возможен уголок потери слова LMEM (зависит от warps×BLOCK×матрицы; транзиент — досчитаем)'
        print(f'{w:>5} {t:>8} {o['l2']:>4} {K_FIXED * t:>4} | {t:>7} {t // 2:>8} {t // 4:>8} | {exp}')
    print('=' * 78)
    print(f'точек: {len(WARP_VALUES) * len(FRAC_VALUES)}   study: {study_name}')
    to_s = '∞ (без ограничений)' if TIMEOUT_S <= 0 else f'{TIMEOUT_S}s'
    print(f'storage: {STORAGE}   логи: {LOGS_DIR}   таймаут: {to_s}   plateau-kill: {('вкл' if KILL_ENABLED else 'выкл')}')
    print('пересборок Vortex: 5 (по одной на warps-группу)')
    if args.dry_run:
        return 0
    lock = FileLock(os.path.join(WORK_DIR, 'wave_frac.lock'), timeout=0)
    try:
        lock.acquire()
    except Exception:
        raise SystemExit('[FATAL] другой экземпляр уже работает (wave_frac.lock)')
    try:
        sampler = _make_grid_sampler(study_name)
        study = optuna.create_study(study_name=study_name, direction='minimize', storage=STORAGE, load_if_exists=True, sampler=sampler)
        cleanup_zombies(study)
        n_total = len(WARP_VALUES) * len(FRAC_VALUES)
        n_done = len(study.trials)
        if n_done >= n_total:
            print(f'study уже содержит {n_done} попыток (сетка исчерпана). Для повторного прогона задай новое --study-name.')
            return 0
        study.optimize(objective, n_trials=n_total - n_done, n_jobs=1)
        print('\n=== ИТОГ ===')
        for t in study.trials:
            p = t.params
            a = t.user_attrs
            val = t.value if t.value is not None else '-'
            print(f'warps={p.get('warps'):>2} frac={p.get('frac')} wave={a.get('wave'):>3} verdict={a.get('verdict'):>8} cycles={val} iter0={a.get('iter0_error')}')
    finally:
        lock.release()
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
