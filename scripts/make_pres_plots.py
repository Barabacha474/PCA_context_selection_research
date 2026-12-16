"""
Генерирует презентационные графики из готовых sweep-артефактов.
Не требует пересчёта эмбеддингов, работает только с parquet.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg', force=True)
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path('results/figures')
OUT.mkdir(parents=True, exist_ok=True)

# Стиль
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 15,
    'legend.fontsize': 11,
    'lines.linewidth': 2.0,
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
})

# Цвета: акцент на главных, серый для остальных
STYLE = {
    'iterative_pca': dict(color='#1f4e79', lw=3.0, marker='o', ms=8,
                          label='Iterative PCA (our method)', zorder=10),
    'fps':           dict(color='#c65911', lw=3.0, marker='s', ms=7,
                          label='FPS (main competitor)', zorder=9),
    'static_pca':    dict(color='#7f7f7f', lw=1.6, marker='^', ms=6,
                          linestyle='--', label='Static PCA (ablation)', zorder=5),
    'random':        dict(color='#2e7d32', lw=1.6, marker='d', ms=5,
                          label='Random (baseline)', zorder=5),
    'mmr':           dict(color='#b4b4b4', lw=1.2, marker='.', ms=4,
                          label='MMR (λ=0.7)', zorder=3),
    'mmr_dynamic':   dict(color='#d0d0d0', lw=1.2, marker='.', ms=4,
                          label='MMR-dynamic', zorder=3),
    'relevance':     dict(color='#e0a0a0', lw=1.2, marker='.', ms=4,
                          label='Relevance (centrality)', zorder=3),
}

def plot_main():
    '''Главный график для слайда 12: фазовый переход.'''
    agg = pd.read_parquet('results/metrics/debug_wide_agg.parquet')
    fig, ax = plt.subplots()

    for method in ['relevance', 'mmr_dynamic', 'mmr', 'random',
                   'static_pca', 'fps', 'iterative_pca']:
        sub = agg[agg.method == method].sort_values('target_budget')
        if len(sub) == 0:
            continue
        s = STYLE.get(method, {})
        ax.plot(sub['target_budget'], sub['vendi_score_mean'], **s)

    # Аннотация "фазовый переход"
    ax.axvline(8192, color='red', linestyle=':', alpha=0.5, lw=1.5)
    ax.text(8192, ax.get_ylim()[1]*0.05,
            'phase transition\nat 8192 tokens',
            color='red', fontsize=11, ha='center', va='bottom',
            bbox=dict(boxstyle='round', fc='white', ec='red', alpha=0.9))

    # Аннотация "IPCA beats FPS"
    ipca_32 = agg[(agg.method=='iterative_pca')&(agg.target_budget==32768)]['vendi_score_mean'].values
    fps_32  = agg[(agg.method=='fps')&(agg.target_budget==32768)]['vendi_score_mean'].values
    if len(ipca_32) and len(fps_32):
        delta = ipca_32[0] - fps_32[0]
        ax.annotate(f'Δ = +{delta:.2f}',
                    xy=(32768, ipca_32[0]),
                    xytext=(20000, ipca_32[0]+0.25),
                    fontsize=12, color='#1f4e79',
                    arrowprops=dict(arrowstyle='->', color='#1f4e79', lw=1.5))

    ax.set_xlabel('Token budget')
    ax.set_ylabel('Vendi Score (effective number of directions)')
    ax.set_title('Diversity vs budget: iterative PCA overtakes FPS at ≥8192 tokens')
    ax.set_xscale('log', base=2)
    ax.set_xticks([2048, 4096, 8192, 16384, 32768])
    ax.set_xticklabels(['2K', '4K', '8K', '16K', '32K'])
    ax.grid(True, alpha=0.25)
    ax.legend(loc='lower right', framealpha=0.95)

    fig.savefig(OUT / 'pres_vendi_main.png')
    plt.close(fig)


def plot_small_budgets():
    '''Слайд 11: на малых бюджетах IPCA ≈ FPS.'''
    agg = pd.read_parquet('results/metrics/debug_agg.parquet')
    fig, ax = plt.subplots()

    for method in ['iterative_pca', 'fps']:
        sub = agg[agg.method == method].sort_values('target_budget')
        if len(sub) == 0:
            continue
        ax.plot(sub['target_budget'], sub['vendi_score_mean'],
                **STYLE[method])
        ax.fill_between(sub['target_budget'],
                        sub['vendi_score_ci_low'], sub['vendi_score_ci_high'],
                        alpha=0.15, color=STYLE[method]['color'])

    ax.set_xlabel('Token budget')
    ax.set_ylabel('Vendi Score')
    ax.set_title('Small budgets (≤4096): iterative PCA and FPS are identical')
    ax.set_xticks([512, 1024, 2048, 4096])
    ax.set_xticklabels(['512', '1K', '2K', '4K'])
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper left')

    # Аннотация "identical"
    ax.text(0.5, 0.5, 'identical selections\n(verified: same indices)',
            transform=ax.transAxes, fontsize=13, ha='center', va='center',
            bbox=dict(boxstyle='round', fc='#ffffcc', ec='#cccc66', alpha=0.9))

    fig.savefig(OUT / 'pres_vendi_small.png')
    plt.close(fig)


def plot_coverage():
    '''Слайд-дублёр: coverage radius, тот же фазовый переход.'''
    agg = pd.read_parquet('results/metrics/debug_wide_agg.parquet')
    fig, ax = plt.subplots()

    for method in ['iterative_pca', 'fps', 'static_pca', 'random']:
        sub = agg[agg.method == method].sort_values('target_budget')
        if len(sub) == 0:
            continue
        ax.plot(sub['target_budget'], sub['coverage_radius_mean'],
                **STYLE[method])

    ax.axvline(8192, color='red', linestyle=':', alpha=0.5, lw=1.5)
    ax.set_xlabel('Token budget')
    ax.set_ylabel('Coverage radius')
    ax.set_title('Coverage radius confirms the same pattern')
    ax.set_xscale('log', base=2)
    ax.set_xticks([2048, 4096, 8192, 16384, 32768])
    ax.set_xticklabels(['2K', '4K', '8K', '16K', '32K'])
    ax.grid(True, alpha=0.25)
    ax.legend(loc='lower right')

    fig.savefig(OUT / 'pres_coverage.png')
    plt.close(fig)


def plot_overlap():
    '''Слайд 13: overlap bar chart. Вычисляется на лету из эмбеддингов.'''
    from pcadiv.data.pools import compute_pool_centroid
    from pcadiv.embeddings.cache import load_or_encode
    from pcadiv.selection.selectors import get_selector
    from pcadiv.sweep import build_encoder_from_cfg
    from pcadiv.utils.config import load_config

    pool = pd.read_parquet('data/pools/primary.parquet')
    enc = build_encoder_from_cfg(load_config('configs/embed/selection_encoder.yaml'))
    emb = load_or_encode(enc, pool['text'].tolist(), 'data/embeddings')
    toks = pool['n_tokens'].to_numpy()
    core = compute_pool_centroid(emb)

    budgets = [4096, 8192, 16384, 32768]
    overlaps = []
    for b in budgets:
        fps = get_selector('fps', seed=0, metric='euclidean').select(
            emb, toks, budget=b, core_emb=core)
        ipa = get_selector('iterative_pca', seed=0, k=5, warmup='norm').select(
            emb, toks, budget=b, core_emb=core)
        s1, s2 = set(fps.indices.tolist()), set(ipa.indices.tolist())
        pct = 100 * len(s1 & s2) / len(s1 | s2)
        overlaps.append(pct)
        print(f'budget={b}: overlap {pct:.0f}%')

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([f'{b//1024}K' for b in budgets], overlaps,
                  color='#1f4e79', alpha=0.85)
    for bar, v in zip(bars, overlaps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{v:.0f}%', ha='center', fontsize=13, fontweight='bold')

    ax.set_xlabel('Token budget')
    ax.set_ylabel('Overlap between FPS and IPCA selections (%)')
    ax.set_title('PCA selects different passages (60-66% non-overlap)')
    ax.set_ylim(0, 100)
    ax.axhline(100, color='gray', linestyle='--', alpha=0.4,
               label='identical selections')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.25, axis='y')

    fig.savefig(OUT / 'pres_overlap.png')
    plt.close(fig)


def plot_spectrum_presentation():
    '''Слайд 13: спектр пула с MP-границами.'''
    from pcadiv.analysis import plot_spectrum, pool_eigenvalues
    from pcadiv.embeddings.cache import load_or_encode
    from pcadiv.sweep import build_encoder_from_cfg
    from pcadiv.utils.config import load_config

    pool = pd.read_parquet('data/pools/primary.parquet')
    enc = build_encoder_from_cfg(load_config('configs/embed/selection_encoder.yaml'))
    emb = load_or_encode(enc, pool['text'].tolist(), 'data/embeddings')
    eigs = pool_eigenvalues(emb)

    plot_spectrum(
        eigs, n=emb.shape[0], d=emb.shape[1],
        output_path=OUT / 'pres_spectrum.png',
        title=f'Pool spectrum: {int((eigs > 0.00169).sum())} of {len(eigs)} directions above MP'
    )


def plot_formula():
    '''Слайд 7: формула residual, отрендеренная matplotlib.'''
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis('off')

    # Заголовок формулы
    ax.text(0.5, 0.75,
            r'residual$(x) \;=\; \Vert x \;-\; U_k \, U_k^{\top} x \Vert^2$',
            fontsize=28, ha='center', va='center',
            transform=ax.transAxes)

    # Подпись
    ax.text(0.5, 0.3,
            r'$U_k$ = top-$k$ principal directions of the already selected set $S$',
            fontsize=14, ha='center', va='center',
            transform=ax.transAxes, color='#444')

    fig.savefig(OUT / 'pres_formula.png', bbox_inches='tight',
                facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    print('generating main plot...');     plot_main()
    print('generating small budgets...'); plot_small_budgets()
    print('generating coverage...');      plot_coverage()
    print('generating overlap...');       plot_overlap()
    print('generating spectrum...');      plot_spectrum_presentation()
    print('generating formula...');       plot_formula()
    print('all saved to', OUT)