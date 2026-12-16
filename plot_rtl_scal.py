#!/usr/bin/env python3
import argparse
import os
import sys
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.abspath(os.path.dirname(__file__)), '.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optuna
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.WARNING)
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
STORAGE = f'sqlite:///{os.path.join(WORK_DIR, 'study.db')}'
WARPS = [2, 4, 8, 16, 32]
MARK_COLOR = {'broken': 'crimson', 'timeout': 'dimgray', 'failed': 'k'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', default='bfs', choices=['pr', 'tc', 'bfs', 'sssp'])
    ap.add_argument('--driver', choices=['simx', 'rtl'], default='rtl')
    ap.add_argument('--study-name', default=None)
    ap.add_argument('--mtx', default=os.path.expanduser('~/coursework/minnesota/minnesota.mtx'), help='матрица (для имени study/файла по умолчанию); должна совпадать с sweep')
    ap.add_argument('--baseline-warps', type=int, default=2)
    ap.add_argument('--plots-dir', default=os.path.join(WORK_DIR, 'plots'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    mtx_base = os.path.splitext(os.path.basename(args.mtx))[0]
    study_name = args.study_name or f'vortex-{args.driver}-scal-{args.algo}-{mtx_base}'
    try:
        study = optuna.load_study(study_name=study_name, storage=STORAGE)
    except KeyError:
        print(f"нет study '{study_name}' — сначала sweep_rtl_scal.py")
        return 1
    data = {}
    for t in study.get_trials(deepcopy=False):
        w = t.params.get('warps')
        a = t.user_attrs
        data[w] = {'cycles': t.value if t.state == TrialState.COMPLETE else None, 'verdict': a.get('verdict', t.state.name)}
    if not data:
        print('study пуста')
        return 1
    base = data.get(args.baseline_warps, {}).get('cycles')
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs, vals, colors = ([], [], [])
    for w in WARPS:
        d = data.get(w)
        xs.append(w)
        if d and d['cycles']:
            vals.append(d['cycles'] / 1000000.0)
            colors.append('#1f77b4')
        else:
            vals.append(0)
            colors.append('white')
    bars = ax.bar([str(w) for w in xs], vals, color=colors, edgecolor='k', linewidth=0.6)
    ymax = max([v for v in vals if v] or [1])
    for w, b, v in zip(xs, bars, vals):
        d = data.get(w)
        if d and d['cycles']:
            lbl = f'{v:.2f}M'
            if base and w != args.baseline_warps:
                lbl += f'\n{100 * (d['cycles'] / base - 1):+.1f}%'
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, lbl, ha='center', va='bottom', fontsize=9)
        else:
            verdict = (d or {}).get('verdict', 'нет точки')
            color = MARK_COLOR.get(str(verdict).split('\n')[0], 'crimson')
            ax.text(b.get_x() + b.get_width() / 2, ymax * 0.5, '×', ha='center', va='center', fontsize=24, color=color, fontweight='bold')
            ax.text(b.get_x() + b.get_width() / 2, ymax * 0.32, str(verdict), ha='center', va='center', fontsize=8, color=color)
    ax.set_xlabel('warps (threads=8, wgs=wave=8, L2 по оптимумам k=1)')
    ax.set_ylabel('cycles, млн (' + ('rtlsim / RTL' if args.driver == 'rtl' else 'simx') + ')')
    backend = 'RTL (Verilator)' if args.driver == 'rtl' else 'simx (C++-модель)'
    ax.set_title(f'{args.algo.upper()} на {backend}, {mtx_base}; cores=4 clusters=2 L1=32KiB L3=16MiB\n{study_name}', fontsize=11)
    ax.set_ylim(0, ymax * 1.25)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    out = args.out or os.path.join(args.plots_dir, f'{args.driver}_scal_{args.algo}_{mtx_base}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=150)
        print(f'сохранено: {out}.{ext}')
    return 0
if __name__ == '__main__':
    sys.exit(main())
