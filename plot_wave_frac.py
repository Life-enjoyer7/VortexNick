#!/usr/bin/env python3
import argparse
import os
import sys
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.path.abspath(os.path.dirname(__file__)), '.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optuna
WORK_DIR = os.path.abspath(os.path.dirname(__file__))
STORAGE = f'sqlite:///{os.path.join(WORK_DIR, 'study.db')}'
WARP_VALUES = [2, 4, 8, 16, 32]
FRAC_VALUES = [1, 2, 4]
FRAC_LABELS = {1: 'T (полная)', 2: 'T/2 (½ варпа)', 4: 'T/4 (¼ варпа)'}

def collect(study_name):
    study = optuna.load_study(study_name=study_name, storage=STORAGE)
    data = {}
    for t in study.trials:
        w = t.params.get('warps')
        f = t.params.get('frac')
        if w is None or f is None:
            continue
        a = t.user_attrs
        data.setdefault(w, {})[f] = {'cycles': t.value if t.state == optuna.trial.TrialState.COMPLETE else None, 'verdict': a.get('verdict', t.state.name), 'iter0': a.get('iter0_error'), 'n_iters': a.get('n_iters'), 'wave': a.get('wave'), 'ref': a.get('cycles_ref_k1'), 'threads': a.get('threads_hw')}
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study-name', default='vortex-wave-frac-email-Enron')
    ap.add_argument('--out', default=None, help='путь без расширения (сохранит .png и .pdf); по умолчанию plots/wave_frac_<матрица из study-name>')
    args = ap.parse_args()
    mtx_suffix = args.study_name.replace('vortex-wave-frac-', '')
    if args.out is None:
        args.out = os.path.join(WORK_DIR, 'plots', f'wave_frac_{mtx_suffix}')
    try:
        data = collect(args.study_name)
    except (ValueError, KeyError) as e:
        print(f"нет study '{args.study_name}' в study.db ({e}) — сначала запустите sweep_wave_frac.py")
        return 1
    if not data:
        print(f"study '{args.study_name}' пуста — нечего рисовать")
        return 1
    global_ymax = max([d['cycles'] for w in data.values() for d in w.values() if d.get('cycles')] or [1.0])
    y_top = global_ymax * 1.25
    fig, axes = plt.subplots(1, len(WARP_VALUES), figsize=(20.5, 4.6), sharey=True)
    fig.suptitle(f'PR (threads*=8, k=1, wgs=threads*, cores=4, {mtx_suffix}, simx cycles)', fontsize=13)
    x = range(len(FRAC_VALUES))
    for ax, w in zip(axes, WARP_VALUES):
        per_frac = data.get(w, {})
        healthy, broken = ([], [])
        labels_ok = []
        dirty_flags = []
        for f in FRAC_VALUES:
            d = per_frac.get(f)
            if d and d.get('cycles'):
                healthy.append(d['cycles'])
                broken.append(None)
                is_dirty = d.get('verdict') == 'converged_dirty'
                dirty_flags.append(is_dirty)
                lbl = f'{d['cycles'] / 1000000.0:.2f}M'
                if is_dirty:
                    ni = d.get('n_iters') or '?'
                    lbl += f'\n(gрязная, {ni} iter)'
                labels_ok.append(lbl)
            else:
                healthy.append(None)
                dirty_flags.append(False)
                verdict = d.get('verdict', 'нет точки') if d else 'нет точки'
                it0 = d.get('iter0') if d else None
                note = verdict if verdict != 'PRUNED' else 'broken'
                broken.append(note + (f'\niter0={it0:.1e}' if it0 else ''))
                labels_ok.append('× ' + note.split('\n')[0])
        vals = [h if h else 0 for h in healthy]
        colors = [('darkorange' if dirty else '#1f77b4') if h else 'white' for h, dirty in zip(healthy, dirty_flags)]
        bars = ax.bar(list(x), vals, color=colors, edgecolor='k', linewidth=0.6, width=0.62)
        for b, dirty in zip(bars, dirty_flags):
            if dirty:
                b.set_hatch('//')
        for xi, lbl, h, br in zip(x, labels_ok, healthy, broken):
            if h:
                ax.text(xi, h + global_ymax * 0.02, lbl, ha='center', va='bottom', fontsize=9)
            else:
                ymax = global_ymax
                color = {'broken': 'crimson', 'timeout': 'dimgray', 'failed': 'k'}.get(str(br).split('\n')[0], 'crimson')
                ax.text(xi, ymax * 0.5, '×', ha='center', va='center', fontsize=26, color=color, fontweight='bold')
                ax.text(xi, ymax * 0.3, br, ha='center', va='center', fontsize=7.5, color=color)
        d1 = per_frac.get(1)
        full = d1.get('cycles') if d1 and d1.get('verdict') == 'healthy' else None
        if full:
            for f, xi in zip(FRAC_VALUES[1:], list(x)[1:]):
                d = per_frac.get(f)
                if d and d.get('cycles') and (d.get('verdict') == 'healthy'):
                    pct = 100.0 * (d['cycles'] / full - 1.0)
                    ax.text(xi, d['cycles'] + global_ymax * 0.1, f'{pct:+.0f}%', ha='center', fontsize=9, color='green' if pct < 0 else 'darkred')
        th = next((d.get('threads') for d in per_frac.values() if d.get('threads')), 8)
        ax.set_title(f'     Warps = {w}                  ')
        ax.set_xticks(list(x))
        ax.set_xticklabels([FRAC_LABELS[f] for f in FRAC_VALUES], fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    for ax in axes:
        ax.set_ylim(0, y_top)
    axes[0].set_ylabel('cycles')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ('png', 'pdf'):
        path = f'{args.out}.{ext}'
        fig.savefig(path, dpi=100)
        print(f'сохранено: {path}')
    return 0
if __name__ == '__main__':
    sys.exit(main())
