"""Figures of 01_same_step.ipynb. Colour = arm (ramen blue, batch_mean orange, shuffled violet, random grey)."""
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT_2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
ARM_COLOR = {'ramen': '#2a78d6', 'batch_mean': '#eb6834', 'shuffled': '#4a3aa7', 'random': '#8a8984'}


def plot_share(summaries):
    """Median true-class percentile of Q2 on zero-shot-wrong images, per arm and dataset (0.5 = chance)."""
    fig, axes = plt.subplots(1, len(summaries), figsize=(13, 3), sharex=True)
    for ax, (ds, s) in zip(np.atleast_1d(axes), summaries.items()):
        arms = list(s.index)[::-1]
        y = np.arange(len(arms))
        ax.hlines(y, 0.5, s.loc[arms, 'median π(Q²) on W'], color=GRID, lw=3)
        ax.scatter(s.loc[arms, 'median π(Q²) on W'], y, c=[ARM_COLOR[a] for a in arms], s=70, zorder=3)
        for yi, a in zip(y, arms):
            ax.annotate(f"{s.loc[a, 'median π(Q²) on W']:.2f} (s = {s.loc[a, 'share s']:.2f})",
                        (s.loc[a, 'median π(Q²) on W'], yi), xytext=(6, 6), textcoords='offset points',
                        fontsize=8.5, color=TEXT_2)
        ax.axvline(0.5, color=TEXT, ls='--', lw=1)
        ax.set_yticks(y, arms)
        ax.set_xlim(0.4, 1.0)
        ax.set_title(ds, loc='left', fontsize=10, color=TEXT)
        ax.set_xlabel('median true-class percentile of Q² (wrong images)', fontsize=9, color=TEXT_2)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(axis='x', color=GRID)
    fig.suptitle('How much of Ramen\'s image-specific true-class lift survives when the step is not the image\'s own',
                 x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def plot_accuracy(summaries, floors):
    """Accuracy minus Ramen per arm (dot) with the noise-floor band (shaded), one panel per dataset."""
    arms = ['batch_mean', 'shuffled', 'random']
    fig, axes = plt.subplots(1, len(summaries), figsize=(13, 2.6))
    for ax, (ds, s) in zip(np.atleast_1d(axes), summaries.items()):
        y = np.arange(len(arms))[::-1]
        d = s.loc[arms, 'vs Ramen'].to_numpy()
        ax.axvspan(-floors[ds], floors[ds], color=GRID, alpha=0.6, lw=0)
        ax.axvline(0, color=TEXT, lw=1)
        ax.scatter(d, y, c=[ARM_COLOR[a] for a in arms], s=70, zorder=3)
        for yi, a, v in zip(y, arms, d):
            ax.annotate(f'{v:+.2f}', (v, yi), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8.5,
                        color=TEXT_2)
        ax.set_yticks(y, arms)
        lim = max(abs(d).max(), floors[ds]) * 1.25
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.6, len(arms) - 0.3)
        ax.set_title(f'{ds} (floor ±{floors[ds]})', loc='left', fontsize=10, color=TEXT)
        ax.set_xlabel('accuracy − Ramen (points)', fontsize=9, color=TEXT_2)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.suptitle('A shared step costs accuracy on ImageNet-C and DomainNet but beats Ramen on EuroSAT (seed 0)',
                 x=0.01, ha='left', fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def plot_partner_split(splits):
    """Share kept by `shuffled`, split by whether the borrowed step came from the same domain (dumbbell per dataset)."""
    fig, ax = plt.subplots(figsize=(7.5, 2.2))
    names = list(splits)
    for yi, ds in enumerate(names):
        t = splits[ds]
        same, other = t.loc['same domain', 'share s'], t.loc['other domain', 'share s']
        ax.plot([other, same], [yi, yi], color=GRID, lw=3, zorder=1)
        ax.scatter([same], [yi], color=ARM_COLOR['shuffled'], s=70, zorder=3)
        ax.scatter([other], [yi], facecolor='white', edgecolor=ARM_COLOR['shuffled'], lw=2, s=70, zorder=3)
        ax.annotate(f"same domain {same:.2f} (n = {int(t.loc['same domain', 'images in W']):,})", (same, yi),
                    xytext=(4, 9), textcoords='offset points', ha='right', fontsize=8.5, color=TEXT_2)
        ax.annotate(f"other domain {other:.2f} (n = {int(t.loc['other domain', 'images in W']):,})", (other, yi),
                    xytext=(0, -15), textcoords='offset points', ha='center', fontsize=8.5, color=TEXT_2)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlim(0.4, 1.05)
    ax.axvline(1.0, color=TEXT, ls='--', lw=1)
    ax.set_xlabel("share of Ramen's lift kept by a borrowed step (1 = as good as the image's own)", fontsize=9,
                  color=TEXT_2)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title('A step borrowed from the same domain keeps almost all of the lift (post hoc)', loc='left',
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig
