#!/usr/bin/env python3
import argparse
import os
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.abspath(os.path.dirname(__file__)), '.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optuna
from optuna.trial import TrialState
optuna.logging.set_verbosity(optuna.logging.WARNING)
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
STORAGE = 'sqlite:///study.db'
ALGOS = ['pr', 'tc', 'bfs', 'sssp']
FRACS = [1, 2, 4]
LABELS = {1: 'T (полная)', 2: 'T/2', 4: 'T/4'}

def load_points(study_name):
    st = optuna.load_study(study_name=study_name, storage=STORAGE)
    pts = {}
    device = ''
    for t in st.get_trials(deepcopy=False):
        if t.state != TrialState.COMPLETE:
            continue
        a = t.user_attrs
        frac = t.params.get('frac')
        pts[frac] = {'ms': a.get('gpu_ms_min', t.value), 'verdict': a.get('verdict', '?'), 'ntrins': a.get('ntrins'), 'n_levels': a.get('n_levels'), 'disc': a.get('discovered_final'), 'n_iters': a.get('n_iters'), 'n_bumps': a.get('n_bumps'), 'verified': a.get('verified')}
        device = device or a.get('device', '')
    return (pts, device)

def main():
    global STORAGE
    ap = argparse.ArgumentParser()
    ap.add_argument('--study-base', default='nvidia-wave')
    ap.add_argument('--plots-dir', default=os.path.join(WORK_DIR, 'plots'))
    ap.add_argument('--mtx-suffix', default='email-Enron')
    ap.add_argument('--storage', default=STORAGE, help='optuna storage (по умолчанию sqlite:///study.db)')
    args = ap.parse_args()
    STORAGE = args.storage
    os.makedirs(args.plots_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=False)
    device_title = ''
    for ax, algo in zip(axes, ALGOS):
        name = f'{args.study_base}-{algo}'
        try:
            pts, device = load_points(name)
        except KeyError:
            ax.set_title(f'{algo}: study {name} нет')
            ax.axis('off')
            continue
        device_title = device_title or device
        base = pts.get(1, {}).get('ms')
        xs, hs, cols, hats = ([], [], [], [])
        for frac in FRACS:
            p = pts.get(frac)
            xs.append(frac)
            if not p:
                hs.append(0)
                cols.append('none')
                hats.append('')
                continue
            hs.append(p['ms'])
            v = p['verdict']
            cols.append('crimson' if v == 'broken' else 'dimgray' if v in ('failed', 'timeout') else 'tab:blue')
            hats.append('///' if v == 'converged_dirty' else '')
        bars = ax.bar([LABELS[f] for f in xs], hs, color=cols, hatch=hats, edgecolor='k', linewidth=0.6)
        for frac, b, h in zip(xs, bars, hs):
            p = pts.get(frac)
            if not p:
                ax.text(b.get_x() + b.get_width() / 2, 0.02, 'нет точки', ha='center', va='bottom', fontsize=8)
                continue
            txt = f'{h:.3f}'
            if base and frac != 1:
                txt += f'\n{100 * (h / base - 1):+.1f}%'
            ax.text(b.get_x() + b.get_width() / 2, h, txt, ha='center', va='bottom', fontsize=8)
            if p['verdict'] in ('broken', 'failed', 'timeout'):
                ax.text(b.get_x() + b.get_width() / 2, h / 2, '×', ha='center', va='center', fontsize=16, color='k')
        ymax = max([h for h in hs if h] or [1.0])
        ax.set_ylim(0, ymax * 1.3)
        ax.set_title(f'{algo.upper()}  ({name})', pad=14)
        ax.set_ylabel('gpu ms')
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle(f'NVIDIA wave-эксперимент: wgs = wave, wave ∈ {{32,16,8}}, матрица {args.mtx_suffix}\ndevice: {device_title}', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = os.path.join(args.plots_dir, f'nvidia_wave_{args.mtx_suffix}')
    fig.savefig(out + '.png', dpi=150)
    fig.savefig(out + '.pdf')
    print(f'сохранено: {out}.png / .pdf')
if __name__ == '__main__':
    main()
