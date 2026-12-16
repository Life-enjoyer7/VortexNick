#!/usr/bin/env python3
import argparse
import os
import re
import sys
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.abspath(os.path.dirname(__file__)), '.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import optuna
WORK_DIR = os.path.abspath(os.path.dirname(__file__))
STORAGE = f'sqlite:///{os.path.join(WORK_DIR, 'study.db')}'
WARP_VALUES = [2, 4, 8, 16, 32]
FRAC_VALUES = [1, 2, 4]
FRAC_LABELS = {1: 'T (полная)', 2: 'T/2 (½ варпа)', 4: 'T/4 (¼ варпа)'}
MARK_COLOR = {'broken': 'crimson', 'timeout': 'dimgray', 'failed': 'k', 'PRUNED': 'crimson'}
Y_TOP_FACTOR = 1.25
Y_NUM_OFF = 0.02
Y_PCT_OFF = 0.1

def collect(study_name):
    study = optuna.load_study(study_name=study_name, storage=STORAGE)
    data = {}
    kinds = set()
    for t in study.trials:
        w = t.params.get('warps')
        f = t.params.get('frac')
        if w is None or f is None:
            continue
        a = t.user_attrs
        if a.get('algo'):
            kinds.add(a['algo'])
        data.setdefault(w, {})[f] = {'cycles': t.value if t.state == optuna.trial.TrialState.COMPLETE else None, 'verdict': a.get('verdict', t.state.name), 'wave': a.get('wave'), 'threads': a.get('threads_hw'), 'ntrins': a.get('ntrins'), 'n_levels': a.get('n_levels'), 'discovered': a.get('discovered_final'), 'mismatch': bool(a.get('invariant_mismatch')), 'wall_s': a.get('wall_s')}
    return (data, kinds)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', required=True, choices=['tc', 'bfs', 'sssp'])
    ap.add_argument('--study-name', default=None)
    ap.add_argument('--out', default=None, help='путь без расширения (сохранит .png и .pdf); приоритетнее --plots-dir')
    ap.add_argument('--plots-dir', default=None, metavar='PATH', help='папка, куда складывать графики (по умолчанию <каталог скрипта>/plots); имя файла внутри — wave_<algo>_<матрица из study-name>.png/.pdf')
    args = ap.parse_args()
    mtx_default = 'email-Enron'
    study_name = args.study_name or f'vortex-wave-{args.algo}-{mtx_default}'
    try:
        data, kinds = collect(study_name)
    except (ValueError, KeyError) as e:
        print(f"нет study '{study_name}' в study.db ({e}) — сначала запустите sweep_wave_algo.py --algo {args.algo}")
        return 1
    if not data:
        print(f"study '{study_name}' пуста — нечего рисовать")
        return 1
    algo_eff = args.algo
    if kinds and args.algo not in kinds:
        algo_eff = sorted(kinds)[0]
        print(f"[warn] --algo={args.algo}, но trial'ы study помечены algo={sorted(kinds)}; заголовок и имя файла беру по факту данных: {algo_eff}")
    mtx_suffix = re.sub('^vortex-wave-[a-z0-9]+-', '', study_name)
    if args.out is None:
        plots_dir = os.path.abspath(args.plots_dir) if args.plots_dir else os.path.join(WORK_DIR, 'plots')
        args.out = os.path.join(plots_dir, f'wave_{algo_eff}_{mtx_suffix}')
    global_ymax = 1.0
    for w in WARP_VALUES:
        for f in FRAC_VALUES:
            d = data.get(w, {}).get(f)
            if d and d.get('cycles'):
                global_ymax = max(global_ymax, d['cycles'])
    fig, axes = plt.subplots(1, len(WARP_VALUES), figsize=(20.5, 4.6), sharey=True)
    fig.suptitle(f'{algo_eff.upper()} (threads = 8, wgs = wave, clusters = 2, cores = 4, L1 = 32 Kib, L2 = 1 Mib, L3 = 16 Mib, {mtx_suffix}, simx cycles)', fontsize=13)
    x = range(len(FRAC_VALUES))
    for ax, w in zip(axes, WARP_VALUES):
        per_frac = data.get(w, {})
        healthy, marks, labels_ok = ([], [], [])
        for f in FRAC_VALUES:
            d = per_frac.get(f)
            if d and d.get('cycles'):
                healthy.append(d['cycles'])
                marks.append(None)
                labels_ok.append(f'{d['cycles'] / 1000000.0:.2f}M')
            else:
                healthy.append(None)
                verdict = d.get('verdict', 'нет точки') if d else 'нет точки'
                marks.append(verdict)
                labels_ok.append('× ' + str(verdict).split('\n')[0])
        vals = [h if h else 0 for h in healthy]
        colors = ['#1f77b4' if h else 'white' for h in healthy]
        ax.bar(list(x), vals, color=colors, edgecolor='k', linewidth=0.6, width=0.62)
        for xi, lbl, h, mk in zip(x, labels_ok, healthy, marks):
            if h:
                ax.text(xi, h + global_ymax * Y_NUM_OFF, lbl, ha='center', va='bottom', fontsize=8)
            else:
                color = MARK_COLOR.get(str(mk), 'crimson')
                ax.text(xi, global_ymax * 0.55, '×', ha='center', va='center', fontsize=26, color=color, fontweight='bold')
                ax.text(xi, global_ymax * 0.38, str(mk), ha='center', va='center', fontsize=7.5, color=color)
        d1 = per_frac.get(1)
        full = d1.get('cycles') if d1 and d1.get('verdict') == 'healthy' else None
        if full:
            for f, xi in zip(FRAC_VALUES[1:], list(x)[1:]):
                d = per_frac.get(f)
                if d and d.get('cycles') and (d.get('verdict') == 'healthy'):
                    pct = 100.0 * (d['cycles'] / full - 1.0)
                    ax.text(xi, d['cycles'] + global_ymax * Y_PCT_OFF, f'{pct:+.2f}%', ha='center', va='bottom', fontsize=9, color='green' if pct < 0 else 'darkred')
        ax.set_title(f'Warps = {w}', pad=14)
        ax.set_xticks(list(x))
        ax.set_xticklabels([FRAC_LABELS[f] for f in FRAC_VALUES], fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylim(0, global_ymax * Y_TOP_FACTOR)
    axes[0].yaxis.set_major_locator(mtick.MaxNLocator(nbins=5))
    formatter = mtick.ScalarFormatter(useOffset=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    axes[0].yaxis.set_major_formatter(formatter)
    axes[0].set_ylabel('cycles')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ('png', 'pdf'):
        path = f'{args.out}.{ext}'
        fig.savefig(path, dpi=100)
        print(f'сохранено: {path}')
    return 0
if __name__ == '__main__':
    sys.exit(main())
