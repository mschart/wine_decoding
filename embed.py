from pathlib import Path
import dataframe_image as dfi
import distinctipy
import string
import matplotlib.image as mpimg
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import StandardScaler
import umap.umap_ as umap
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({'font.size': 11})

from rastermap import Rastermap
from matplotlib.colors import to_rgba

'''
Script to analyse and plot dimensionality reduction results,
raw spectra and varietal info (grape type ratios),
shown in the following figures [function], using Source Data
files:

Figure 1 [plot_tile_main]
Figure 5a,b [plot_tile_chem32]

Figure S2 [plot_tile_supp]
Table S2 [varietals_table]

See README.md for a the full list of figures.

Function can be run in an interactive python session
after reading the script as

run 'wine_repo/embed.py'

'''

# set data path
# Source_Data/data: raw data (chemical spectra, varietals, Parker rating)
# Source_Data/res: intermediate results for plotting
pth_dat = Path.cwd() / 'Source_Data'


def new_code(L):

    # remapping the wine estate letters
    m = dict(zip(['V', 'A', 'S', 'F', 'T', 'G', 'B', 'M'],
                 ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'F']))
    return m[L]


def add_panel_letter(k, ax=None):
    '''
    k is the number of the subplot
    '''
    L = string.ascii_lowercase[k - 1]
    if ax is None:
        ax = plt.gca()
    ax.text(-0.1, 1.15, L, transform=ax.transAxes,
            fontsize=16, va='top', ha='right')  # fontweight='bold',


def set_axes_equal(ax):
    '''Make axes of 3D plot have equal scale so that spheres appear as spheres,
    cubes as cubes, etc..  This is one possible solution to Matplotlib's
    ax.set_aspect('equal') and ax.axis('equal') not working for 3D.

    Input
      ax: a matplotlib axis, e.g., as output from plt.gca().
    '''

    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    # The plot bounding box is a sphere in the sense of the infinity
    # norm, hence I call half the max range the plot radius.
    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def dim_red(algo, chem_type, ax=None, fig=None,
            d3=False, idx=0, rs=8, remap=True):
    """
    algo in {'umap', 'tSNE', 'PCA', 'ICA'}
    """

    d = np.load(pth_dat / f'data/{chem_type}.npy',
                allow_pickle=True).flat[0]

    print(len(d), 'wines')
    u = Counter([x.split('_')[0] for x in d.keys()])
    print(' ')
    print(len(u), 'estates')
    print(u)
    u = Counter([x.split('_')[-1] for x in d.keys()])
    print(len(u), 'vintages')
    print(u)

    print('remap wine codes?')

    c0 = ['V', 'A', 'S', 'B', 'F', 'T', 'G', 'M']
    c00 = sorted(list(Counter([x.split('_')[0] for x in d.keys()]).keys()))

    cols = ['b', 'g', 'r', 'c', 'm', 'k', 'y', 'y']
    if not set(c00).issubset(set(c0)):
        print('new colors')
        c0 = c00
        cols = distinctipy.get_colors(len(c0))

    Cs = dict(zip(c0, cols))

    x = []
    wines = []
    for wine in d:
        x.append(d[wine])
        wines.append(wine)

    scx = StandardScaler()  # baseline-subtract, division by std
    x = np.array(scx.fit_transform(x))

    print('number of features:', len(x[0]))

    # TSNE, UMAP, PCA, ICA
    n_comp = 3 if d3 else 2

    if algo == 'umap':
        x_embedded = umap.UMAP(
            n_components=n_comp, n_neighbors=60,
            random_state=rs).fit_transform(x)
    elif algo == 'tSNE':
        x_embedded = TSNE(n_components=n_comp, perplexity=30,
                          random_state=rs).fit_transform(x)
    elif algo == 'PCA':
        pca = PCA(n_components=n_comp)
        pca.fit(x)
        x_embedded = pca.transform(x)
    elif algo == 'ICA':
        ica = FastICA(n_components=n_comp)
        x_embedded = ica.fit_transform(x)
    else:
        raise ValueError(f"Unknown algo '{algo}'")

    # ---- axis handling (make sure it's 3D if d3=True) ----
    if ax is None:
        if d3:
            fig = plt.figure(figsize=(4, 4)) if fig is None else fig
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig, ax = plt.subplots(figsize=(4, 4))
    else:
        # ax was provided; if d3 requested but ax is 2D, upgrade it to 3D
        if d3 and not hasattr(ax, 'zaxis'):
            fig = ax.figure if fig is None else fig
            pos = ax.get_position()
            ax.remove()
            ax = fig.add_axes(pos, projection='3d')

    xs = x_embedded[:, 0]
    ys = x_embedded[:, 1]
    Bc = [Cs[wine[0]] for wine in wines]

    if d3:
        zs = x_embedded[:, 2]
        ax.scatter(xs, ys, zs, c=Bc, s=10, depthshade=False)
    else:
        # 2D scatter
        ax.scatter(xs, ys, c=Bc, s=10)

    for i in range(len(x_embedded)):
        wine = wines[i]
        col = Cs[wine[0]]
        if remap:
            wine = '_'.join([new_code(wine.split('_')[0]),
                             wine.split('_')[1]])
        else:
            wine = wines[i]

        if d3:
            ax.text(x_embedded[i, 0], x_embedded[i, 1], x_embedded[i, 2],
                    '  ' + wine, size=6, zorder=1, color=col)
        else:
            ax.annotate('  ' + wine, (x_embedded[i, 0], x_embedded[i, 1]),
                        fontsize=6, color=col)

    if d3:
        ax.set_xlabel(f'{algo} dimension 1 [a.u.]')
        ax.set_ylabel(f'{algo} dimension 2 [a.u.]')
        ax.set_zlabel(f'{algo} dimension 3 [a.u.]')
        set_axes_equal(ax)
    else:
        ax.set_xlabel(f'{algo} dimension 1 [a.u.]')
        ax.set_ylabel(f'{algo} dimension 2 [a.u.]')

    ax.set_title(chem_type)

    if fig is None:
        fig = plt.gcf()
    fig.tight_layout()

    return ax, fig



def dim_red_grape_ratio(algo, ax=None, rs=8):
    '''
    Get grape ratios per wine (varietals) and embedd
    in low dimensional space

    algo: string, algos = ['tSNE', 'umap']
    '''

    d = np.load(pth_dat / 'data/varietals.npy',
                allow_pickle=True).flat[0]

    c0 = ['V', 'A', 'S', 'B', 'F', 'T', 'G']
    cols = ['b', 'g', 'r', 'c', 'm', 'k', 'y', ]
    Cs = dict(zip(c0, cols))

    x = []
    wines = []
    for wine in d:
        x.append(d[wine])
        wines.append(wine[0] + '_' + wine[1:])

    x = x[:-1]  # mysterious nan as last entry
    wines = wines[:-1]
    scx = StandardScaler()  # baseline-subtract, division by std

    x = np.array(scx.fit_transform(x))

    # TSNE, umap, PCA
    if algo == 'umap':
        x_embedded = umap.UMAP(spread=100,
                               random_state=rs).fit_transform(x)
    if algo == 'tSNE':
        x_embedded = TSNE(n_components=2, perplexity=30,
                          random_state=rs).fit_transform(x)
    if algo == 'PCA':
        pca = PCA(n_components=2)
        pca.fit(x)
        x_embedded = pca.transform(x)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    for i in range(len(x_embedded)):
        wine = wines[i]
        col = Cs[wine[0]]
        ax.plot(-x_embedded[i][0], -x_embedded[i][1],
                color=col, linestyle='', marker='o', markersize=4)

        wine = '_'.join([new_code(wine.split('_')[0]),
                         wine.split('_')[1]])
        ax.annotate('  ' + wine, (-x_embedded[i, 0], -x_embedded[i, 1]),
                    fontsize=6, color=col)

    plt.xlabel(f'{algo} dimension 1 [a.u.]')
    plt.ylabel(f'{algo} dimension 2 [a.u.]')
    plt.title('Varietals')
    plt.tight_layout()


def plot_tile_main(rs=28):
    '''
    Figure 1

    Show umap/tSNE dimensionality reduction of wines in 2d
    colored by estate.

    Also load in Bordeaux map


    rs: random_seed for dim reduction
    '''

    #plt.ioff()
    fig = plt.figure(rs, figsize=(10, 8))
    ax = plt.subplot(2, 3, 3)
    img = mpimg.imread(pth_dat / 'data/bordeaux_map.png')
    plt.imshow(img, interpolation='none')
    plt.axis('off')
    add_panel_letter(3)

    ax = plt.subplot(2, 3, 1)
    dim_red('tSNE', 'concat', ax, rs=rs)
    add_panel_letter(1)
    ax.set_title('wines')

    ax = plt.subplot(2, 3, 2)
    dim_red('umap', 'concat', ax, rs=rs)
    add_panel_letter(2)
    ax.set_title('wines')

    ax = plt.subplot(2, 3, 4)
    dim_red_grape_ratio('tSNE', ax, rs=rs)
    add_panel_letter(4)

    ax = plt.subplot(2, 3, 5)
    dim_red_grape_ratio('umap', ax, rs=rs)
    add_panel_letter(5)

    plt.tight_layout()
    


def plot_tile_supp(d3=False):
    '''
    Figure S2

    Show 2d-embedded spectra for all chemical types.
    For 3d embedding, set d3=True in dim_red.
    '''

    fig = plt.figure(figsize=(10, 10))
    k = 1
    for algo in ['umap', 'tSNE', 'PCA']:
        for chem_type in ['concat', 'esters', 'oak', 'offFla']:
            ax = plt.subplot(3, 4, k)
            dim_red(algo, chem_type, ax=ax, rs=8, d3=d3)
            k += 1

    plt.show()


def plot_tile_chem32():
    '''
    Figure 5a,b

    dim reduction for manual 32 (m_concat)
    '''
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))
    k = 0
    for algo in ['tSNE', 'umap']:
        dim_red(algo, 'm_concat', ax=axs[k], remap=True)
        axs[k].set_title('')
        add_panel_letter(k + 1, ax=axs[k])
        k += 1

    fig.tight_layout()


def varietals_table():
    '''
    Table S2

    For each wine, list estate code, vintage and varietals
    '''

    d = np.load(pth_dat / 'data/varietals.npy',
                allow_pickle=True).flat[0]

    x = []
    wines = []
    
    for wine in d:
        x.append(d[wine])
        wines.append(new_code(wine[0]) + '_' + wine[1:])

    wines = np.array(wines)
    x = np.array(x)

    ord_ = np.argsort(wines)
    wines = wines[ord_]
    x = x[ord_]

    cols = ['estate', 'vintage', 'CS [%]', 'M [%]', 'CF [%]', 'PV [%]']
    r = []
    for i in range(len(wines)):
        r.append([wines[i].split('_')[0], wines[i].split('_')[1],
                  x[i][0], x[i][1], x[i][2], x[i][3]])

    df = pd.DataFrame(r, columns=cols)
    dfi.export(df, str(pth_dat / 'figs/Table_S2.png'), dpi=400)
    
    
def pca_concat_2d3d(rs: int = 8, remap: bool = True):
    """
    Compute PCA on 'concat' data and plot two separate figures:
        - 2D PCA (PC1 vs PC2)
        - 3D PCA (PC1 vs PC2 vs PC3)

    Colors and labels follow the logic in dim_red().

    Parameters
    ----------
    rs : int
        (Currently unused by sklearn.PCA; kept for API symmetry.)
    remap : bool
        Whether to remap wine codes via new_code().

    Returns
    -------
    fig2d, ax2d, fig3d, ax3d
    """

    chem_type = 'concat'

    # ---- load data (same style as dim_red) ----
    d = np.load(pth_dat / f'data/{chem_type}.npy',
                allow_pickle=True).flat[0]

    print(len(d), 'wines')
    u = Counter([x.split('_')[0] for x in d.keys()])
    print(' ')
    print(len(u), 'estates')
    print(u)
    u = Counter([x.split('_')[-1] for x in d.keys()])
    print(len(u), 'vintages')
    print(u)

    print('remap wine codes?')

    c0 = ['V', 'A', 'S', 'B', 'F', 'T', 'G', 'M']
    c00 = sorted(list(Counter([x.split('_')[0] for x in d.keys()]).keys()))

    cols = ['b', 'g', 'r', 'c', 'm', 'k', 'y', 'y']
    if not set(c00).issubset(set(c0)):
        print('new colors')
        c0 = c00
        cols = distinctipy.get_colors(len(c0))

    Cs = dict(zip(c0, cols))

    x = []
    wines = []
    for wine in d:
        x.append(d[wine])
        wines.append(wine)

    scx = StandardScaler()  # baseline-subtract, division by std
    x = np.array(scx.fit_transform(x))

    print('number of features:', len(x[0]))

    # ---- PCA to 3 components ----
    pca = PCA(n_components=3)
    pca.fit(x)
    x_embedded = pca.transform(x)   # shape (N, 3)

    xs = x_embedded[:, 0]
    ys = x_embedded[:, 1]
    zs = x_embedded[:, 2]

    Bc = [Cs[wine[0]] for wine in wines]

    # =========================================================
    # 2D PCA FIGURE (PC1 vs PC2)
    # =========================================================
    fig2d, ax2d = plt.subplots(figsize=(4, 4))

    ax2d.scatter(xs, ys, c=Bc, s=10)

    for i in range(len(x_embedded)):
        wine = wines[i]
        col = Cs[wine[0]]
        if remap:
            wine_lab = '_'.join([new_code(wine.split('_')[0]),
                                    wine.split('_')[1]])
        else:
            wine_lab = wine

        ax2d.annotate('  ' + wine_lab,
                        (xs[i], ys[i]),
                        fontsize=6, color=col)

    ax2d.set_xlabel('PCA dimension 1 [a.u.]')
    ax2d.set_ylabel('PCA dimension 2 [a.u.]')
    ax2d.set_title(f'{chem_type} – PCA 2D')
    fig2d.tight_layout()

    # =========================================================
    # 3D PCA FIGURE (PC1 vs PC2 vs PC3)
    # =========================================================
    fig3d = plt.figure(figsize=(4, 4))
    ax3d = fig3d.add_subplot(111, projection='3d')

    ax3d.scatter(xs, ys, zs, c=Bc, s=10, depthshade=False)

    for i in range(len(x_embedded)):
        wine = wines[i]
        col = Cs[wine[0]]
        if remap:
            wine_lab = '_'.join([new_code(wine.split('_')[0]),
                                    wine.split('_')[1]])
        else:
            wine_lab = wine

        ax3d.text(xs[i], ys[i], zs[i],
                    '  ' + wine_lab,
                    size=6, zorder=1, color=col)

    ax3d.set_xlabel('PCA dimension 1 [a.u.]')
    ax3d.set_ylabel('PCA dimension 2 [a.u.]')
    ax3d.set_zlabel('PCA dimension 3 [a.u.]')
    set_axes_equal(ax3d)
    ax3d.set_title(f'{chem_type} – PCA 3D')
    fig3d.tight_layout()

    return fig2d, ax2d, fig3d, ax3d

from rastermap import Rastermap
from matplotlib.colors import to_rgba

def rastermap_wines(chem_type: str = 'concat',
                    nclus: int = 20,
                    bg_bright: float = 0.90,   # slightly dim background
                    vmax: float = 2.0,
                    grid_upsample: int = 0,
                    rs: int = 8):
    """
    Rastermap plot for wine data with:
    - y-axis wine names (small font)
    - faint château background colors
    - large figure size for readability
    """

    # -------------------------------------------------
    # Load data
    # -------------------------------------------------
    d = np.load(pth_dat / f"data/{chem_type}.npy",
                allow_pickle=True).flat[0]

    wines = list(d.keys())
    X = np.array([d[w] for w in wines])

    print(len(wines), "wines")
    print(sorted(set(w.split('_')[0] for w in wines)), "estates")

    # Colors per château (first letter)
    c0 = ['V','A','S','B','F','T','G','M']
    c00 = sorted({w[0] for w in wines})
    cols = ['b','g','r','c','m','k','y','y']
    if not set(c00).issubset(c0):
        cols = distinctipy.get_colors(len(c00))
        c0 = c00
    Cs = dict(zip(c0, cols))

    # Standardize features
    X = StandardScaler().fit_transform(X)

    # -------------------------------------------------
    # Rastermap embedding
    # -------------------------------------------------
    model = Rastermap(n_PCs=50,
                      n_clusters=nclus,
                      locality=0.75,
                      time_lag_window=0,
                      bin_size=1,
                      grid_upsample=grid_upsample,
                      random_state=rs).fit(X)

    labels = np.asarray(model.embedding_clust, int).reshape(-1)
    isort  = np.asarray(model.isort, int).reshape(-1)

    X_sorted = X[isort]
    wines_sorted = [wines[i] for i in isort]
    chateau_cols_sorted = np.array([Cs[w[0]] for w in wines_sorted])

    # -------------------------------------------------
    # Build background + data image
    # -------------------------------------------------
    vmin, vmax_clip = -vmax, vmax
    Xc = np.clip(X_sorted, vmin, vmax_clip)
    gray = (Xc - vmin) / (vmax_clip - vmin)      # 0..1
    inv_gray = 1 - gray                          # bright signal

    # faint château background
    rgba_bg = np.array([to_rgba(c) for c in chateau_cols_sorted], float)
    rgba_bg = np.broadcast_to(rgba_bg[:, None, :], (*gray.shape, 4)).copy()
    rgba_bg[..., :3] = rgba_bg[..., :3] * bg_bright + (1 - bg_bright)
    rgba_bg[..., 3] = 1

    # apply black signal on top (as darkness)
    rgba_final = rgba_bg.copy()
    for c in range(3):
        rgba_final[..., c] *= (1 - inv_gray)

    # -------------------------------------------------
    # FIGURE 1 — Rastermap with wine labels
    # -------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(20, 15))

    ax1.imshow(rgba_final, aspect="auto", interpolation="antialiased")

    # Draw cluster boundaries
    rc = labels[isort]
    if len(rc) > 1:
        cuts = np.where(np.diff(rc) != 0)[0] + 0.5
        for y in cuts:
            ax1.axhline(y, color='black', linewidth=0.7)

    # Y-axis = wine names
    ax1.set_yticks(np.arange(len(wines_sorted)))
    ax1.set_yticklabels(wines_sorted, fontsize=5)

    ax1.set_xlabel("feature index")
    ax1.set_ylabel("wines (sorted by Rastermap)")
    ax1.set_title(f"Rastermap – {chem_type}, {nclus} clusters")

    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    fig1.tight_layout()

    # -------------------------------------------------
    # FIGURE 2 — Mean feature vector per Rastermap cluster (line plots)
    # -------------------------------------------------
    mean_list = []
    ns = []
    for k in range(nclus):
        mask = (labels == k)
        if mask.sum() == 0:
            mean_vec = np.full(X.shape[1], np.nan)
        else:
            mean_vec = np.nanmean(X[mask], axis=0)
        mean_list.append(mean_vec)
        ns.append(mask.sum())

    mean_mat = np.vstack(mean_list)

    # Large figure: each cluster in its own subplot (vertical)
    valid = [k for k in range(nclus) if ns[k] > 0]
    fig2, axes = plt.subplots(
        nrows=len(valid),
        ncols=1,
        figsize=(20, 2*len(valid)),
        sharex=True
    )

    if nclus == 1:
        axes = [axes]  # make iterable

    x = np.arange(mean_mat.shape[1])

    for k, ax in enumerate(axes):
        y = mean_mat[k]

        # Plot the mean feature vector
        ax.plot(x, y, color='black', linewidth=1.2)

        # Label visually
        ax.set_ylabel(f"{k}", rotation=0, labelpad=20, fontsize=9)
        ax.yaxis.set_label_position("left")

        # subtle horizontal zero-line for reference
        ax.axhline(0, color='gray', linewidth=0.5, linestyle='--', alpha=0.5)

        # cluster size annotation
        ax.text(0.99, 0.9, f"n={ns[k]}",
                transform=ax.transAxes,
                ha='right', va='top',
                fontsize=8, color='gray')

        # tidy aesthetics
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[-1].set_xlabel("feature index")
    fig2.suptitle(
        f"Mean standardized feature vector per Rastermap cluster (nclus={nclus})",
        fontsize=14, y=1.002
    )
    fig2.tight_layout()


    # return dict(
    #     fig_raster=fig1,
    #     fig_means=fig2,
    #     wines_sorted=wines_sorted,
    #     isort=isort,
    #     labels=labels
    # )
