import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
import pickle

def read_pickle_file(file_path):
    with open(file_path, 'rb') as fp:
        data = pickle.load(fp)
    return data


# Nature-figure PALETTE hues (skill api): saturated enough to tell methods apart on boxplots,
# still print-appropriate (avoid neon NPG ggplot defaults).
NATURE_PALETTE = [
    "#0F4D92",  # blue_main
    "#8BCF8B",  # green_3
    "#B64342",  # red_strong
    "#42949E",  # teal
    "#9A4D8E",  # violet
    "#3775BA",  # blue_secondary
    "#C17A2D",  # ochre
    "#5C7A3A",  # olive
    "#8B4E6B",  # mauve
    "#2A7F7F",  # deep teal
    "#6B5B95",  # blue-violet
    "#C45C41",  # coral red
    "#4B6E8C",  # steel blue
    "#7A5230",  # brown
    "#5A8F7B",  # seafoam
    "#7D3C4A",  # burgundy
]


def set_nature_style():
    """Apply a compact Nature/NPG-like matplotlib style."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_nature_palette(model_order):
    """Map models to nature-figure PALETTE hues (distinguishable; cycles if len > palette)."""
    return {
        model: NATURE_PALETTE[i % len(NATURE_PALETTE)]
        for i, model in enumerate(model_order)
    }


def get_celltype_series(adata, celltype_key):
    """Return non-empty cell type labels from adata.obs."""
    s = adata.obs[celltype_key].dropna().astype(str).str.strip()
    return s[s != ""]


def plot_celltype_pie(
    adata,
    celltype_key,
    min_frac=0.01,
    other_label="Others",
    title=None,
    ax=None,
    cmap="tab20",
):
    """Plot a cell type composition pie chart."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    s = get_celltype_series(adata, celltype_key)
    counts = s.value_counts()

    if min_frac is not None and min_frac > 0:
        frac = counts / counts.sum()
        small = frac < min_frac
        if small.any():
            kept = counts[~small].copy()
            kept.loc[other_label] = counts[small].sum()
            counts = kept

    colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(counts)))
    _, _, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        colors=colors,
        labeldistance=1.05,
        pctdistance=0.72,
        wedgeprops={"linewidth": 0.5, "edgecolor": "white"},
        textprops={"fontsize": 8},
    )

    for text in autotexts:
        text.set_fontsize(7)

    ax.axis("equal")
    if title is not None:
        ax.set_title(f"{title} (n={adata.n_obs:,})", pad=10)

    return counts


def analyze_celltype_overlap(reference, query, celltype_key):
    """Summarize shared and dataset-specific cell types."""
    ref_types = set(get_celltype_series(reference, celltype_key))
    query_types = set(get_celltype_series(query, celltype_key))

    common = sorted(ref_types & query_types)
    ref_only = sorted(ref_types - query_types)
    query_only = sorted(query_types - ref_types)
    union = sorted(ref_types | query_types)

    ref_coverage = len(common) / len(ref_types) * 100 if len(ref_types) > 0 else 0
    query_coverage = len(common) / len(query_types) * 100 if len(query_types) > 0 else 0
    exact_match = (len(ref_only) == 0) and (len(query_only) == 0)

    presence_df = pd.DataFrame({
        "cell_type": union,
        "reference": [ct in ref_types for ct in union],
        "query": [ct in query_types for ct in union],
    })

    return {
        "ref_types": ref_types,
        "query_types": query_types,
        "common": common,
        "ref_only": ref_only,
        "query_only": query_only,
        "union": union,
        "ref_coverage": ref_coverage,
        "query_coverage": query_coverage,
        "exact_match": exact_match,
        "presence_df": presence_df,
    }


def plot_overlap_summary(overlap, ax):
    """Plot reference/query cell type overlap coverage."""
    labels = ["Reference covered\nby query", "Query covered\nby reference"]
    values = [overlap["ref_coverage"], overlap["query_coverage"]]
    colors = ["#4C72B0", "#55A868"]

    ax.bar(labels, values, color=colors, width=0.55)
    ax.axhline(100, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Cell type overlap (%)")
    ax.set_title("Cell type overlap coverage")

    for i, value in enumerate(values):
        ax.text(i, value + 2, f"{value:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_presence_matrix(overlap, ax):
    """Plot whether each cell type is present in reference and query datasets."""
    df = overlap["presence_df"].copy()
    df["group"] = np.select(
        [
            df["reference"] & df["query"],
            df["reference"] & ~df["query"],
            ~df["reference"] & df["query"],
        ],
        ["Both", "Reference only", "Query only"],
        default="Other",
    )
    df = df.sort_values(["group", "cell_type"], ascending=[True, True])

    mat = df[["reference", "query"]].astype(int).values
    ax.imshow(mat, aspect="auto", cmap=plt.cm.Greys, vmin=0, vmax=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Reference", "Query"])
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["cell_type"], fontsize=7)
    ax.set_title("Cell type presence matrix")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                "Yes" if mat[i, j] == 1 else "No",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if mat[i, j] == 1 else "black",
            )

    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_celltype_composition_and_overlap(reference, query, celltype_key, min_frac=0.01):
    """Plot reference/query cell type pies, overlap summary, and presence matrix."""
    set_nature_style()
    overlap = analyze_celltype_overlap(reference, query, celltype_key)
    n_celltypes = len(overlap["union"])
    fig_height = max(8, 0.25 * n_celltypes + 5)

    fig = plt.figure(figsize=(12, fig_height))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, max(1.0, 0.08 * n_celltypes)],
        hspace=0.45,
        wspace=0.35,
    )

    ax_ref = fig.add_subplot(gs[0, 0])
    ax_query = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_matrix = fig.add_subplot(gs[1, 1])

    plot_celltype_pie(reference, celltype_key, min_frac=min_frac, ax=ax_ref, title="Reference")
    plot_celltype_pie(query, celltype_key, min_frac=min_frac, ax=ax_query, title="Query")
    plot_overlap_summary(overlap, ax_bar)
    plot_presence_matrix(overlap, ax_matrix)

    fig.suptitle("Cell Type Composition and Overlap", y=0.995, fontsize=12)
    plt.show()
    return fig, overlap

def _len1d(x):
    if hasattr(x, "shape"):
        if len(x.shape) == 1:
            return int(x.shape[0])
        if len(x.shape) == 2:
            return int(max(x.shape))
    return int(len(x))

def inspect_method_dicts(method_dicts, check_all_proteins=True):
    """
    method_dicts: {method_name: adt_dict}
    adt_dict: {protein_name: (pred, truth)}
    """
    results = {}

    print("The number of proteins for each method ===")
    for method, adt_dict in method_dicts.items():
        n_proteins = len(adt_dict)
        print(f"{method:22s}: {n_proteins}")
    print()

    print("The number of cells for each method ===")
    for method, adt_dict in method_dicts.items():
        if len(adt_dict) == 0:
            print(f"{method:22s}: Empty dictionary, cannot determine the number of cells")
            results[method] = {"n_proteins": 0, "n_cells": None, "status": "empty"}
            continue

        protein_names = list(adt_dict.keys())
        first_protein = protein_names[0]
        pred0, truth0 = adt_dict[first_protein]

        n_pred0 = _len1d(pred0)
        n_truth0 = _len1d(truth0)

        
        if n_pred0 != n_truth0:
            print(f"{method:22s}: Warning! The pred({n_pred0}) of the first protein {first_protein} != truth({n_truth0})")

        n_cells = n_pred0  

        status = "ok"
        if check_all_proteins:
            for p in protein_names:
                pred, truth = adt_dict[p]
                np_ = _len1d(pred)
                nt_ = _len1d(truth)
                if np_ != nt_:
                    status = f"protein_mismatch(pred!=truth) at {p}"
                    break
                if np_ != n_cells:
                    status = f"inconsistent_cells across proteins at {p}"
                    break

        print(f"{method:22s}: {n_cells}  ({status})")
        results[method] = {
            "n_proteins": len(adt_dict),
            "n_cells": n_cells,
            "status": status
        }

    return results



def _take_by_idx(x, idx):
    if sparse.issparse(x):
        return x[idx]
    if hasattr(x, "iloc"):
        return x.iloc[idx]
    return np.asarray(x)[idx]

def subset_adt_dict_by_barcodes(adt_dict, source_barcodes, target_barcodes):
    """
    adt_dict: {protein: (pred, truth)}
    source_barcodes: barcodes corresponding to the current order of pred/truth for this method
    target_barcodes: target barcodes to be retained and sorted to this order (here use sciPENN barcodes as 
    it will filter out the cells in query dataset.)
    """
    source_barcodes = np.asarray(source_barcodes, dtype=str)
    target_barcodes = np.asarray(target_barcodes, dtype=str)

    # Build the mapping from source barcode to index
    pos = {bc: i for i, bc in enumerate(source_barcodes)}

    # Take the intersection in the order of target barcodes
    keep_barcodes = [bc for bc in target_barcodes if bc in pos]
    keep_idx = np.array([pos[bc] for bc in keep_barcodes], dtype=int)

    if len(keep_idx) == 0:
        raise ValueError("The intersection is empty, cannot downsample. Please check if the barcode format is consistent.")

    # Check the consistency of the length (the length of pred/truth for each protein should be equal to the number of source barcodes)
    first_protein = next(iter(adt_dict))
    n_pred = _len1d(adt_dict[first_protein][0])
    n_truth = _len1d(adt_dict[first_protein][1])
    if n_pred != len(source_barcodes) or n_truth != len(source_barcodes):
        raise ValueError(
            f"Length mismatch: source_barcodes={len(source_barcodes)}, "
            f"{first_protein}.pred={n_pred}, {first_protein}.truth={n_truth}"
        )

    new_dict = {}
    for p, (pred, truth) in adt_dict.items():
        new_pred = _take_by_idx(pred, keep_idx)
        new_truth = _take_by_idx(truth, keep_idx)
        new_dict[p] = (new_pred, new_truth)

    return new_dict, np.array(keep_barcodes, dtype=str)


def safe_pcc(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return np.nan

    x = y_true[mask]
    y = y_pred[mask]

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan

    return pearsonr(x, y)[0]


def plot_protein_umap_comparison(
    method_dicts,
    umap_result,
    protein_names=None,
    batch_size=8,
    n_cols=8,
    point_size=8,
    alpha=0.7,
    cmap="viridis",
    vmin=0,
    vmax=1,
    fig_w_per_col=6.0,
    fig_h_per_row=3.8,
    figsize=(8.27, 11.69),  
    title_fontsize=13,
    pcc_fontsize=11,
    label_fontsize=11,
    cbar_label_fontsize=12,
    cbar_tick_fontsize=10,
    layout_rect=(0.06, 0.14, 0.90, 0.86),
    cbar_rect=(0.925, 0.22, 0.012, 0.56),
):
    """
    Plot truth and predicted protein expression on UMAP for multiple methods.

    Parameters
    ----------
    method_dicts : dict
        {method_name: adt_dict}
        adt_dict[protein] = (pred_values, true_values)

    umap_result : array-like
        Shape: (n_cells, 2)

    protein_names : list[str] or None
        Proteins to plot. If None, use common proteins across all methods.

    figsize : tuple or None
        Figure size in inches. Default is A4 portrait.
        If None, use fig_w_per_col * n_cols and fig_h_per_row * n_rows_total.

    layout_rect : tuple
        Main plot layout area: (left, bottom, right, top).
        Increase bottom and decrease top to make the plot more centered vertically.

    cbar_rect : tuple
        Colorbar position: (left, bottom, width, height).
    """
    protein_sets = [set(d.keys()) for d in method_dicts.values()]
    common_proteins = sorted(list(set.intersection(*protein_sets)))

    if protein_names is None:
        protein_names = common_proteins
    else:
        missing = [p for p in protein_names if p not in common_proteins]
        if len(missing) > 0:
            raise ValueError(f"These proteins are not shared by all methods: {missing}")

    if len(protein_names) == 0:
        raise ValueError("No proteins to plot. Please check protein_names or method_dicts.")

    method_names = list(method_dicts.keys())
    n_methods = len(method_names)
    rows_per_block = 1 + n_methods
    figs = []

    for start in range(0, len(protein_names), batch_size):
        proteins_batch = protein_names[start:start + batch_size]
        n_this = len(proteins_batch)
        n_blocks = math.ceil(n_this / n_cols)
        n_rows_total = n_blocks * rows_per_block

        this_figsize = figsize
        if this_figsize is None:
            this_figsize = (fig_w_per_col * n_cols, fig_h_per_row * n_rows_total)

        fig, axes = plt.subplots(
            n_rows_total,
            n_cols,
            figsize=this_figsize,
            facecolor="white",
        )

        axes = np.atleast_2d(axes)
        if axes.shape != (n_rows_total, n_cols):
            axes = axes.reshape(n_rows_total, n_cols)

        last_scatter = None

        for idx, protein in enumerate(proteins_batch):
            block_idx = idx // n_cols
            col_idx = idx % n_cols
            row_base = block_idx * rows_per_block

            first_method = method_names[0]
            _, true_values = method_dicts[first_method][protein]
            true_values = np.asarray(true_values).reshape(-1)

            true_norm = (true_values - np.nanmin(true_values)) / (
                np.nanmax(true_values) - np.nanmin(true_values) + 1e-10
            )

            ax_t = axes[row_base, col_idx]
            sc_t = ax_t.scatter(
                umap_result[:, 0],
                umap_result[:, 1],
                c=true_norm,
                cmap=cmap,
                alpha=alpha,
                s=point_size,
                vmin=vmin,
                vmax=vmax,
                edgecolors="none",
                rasterized=True,
            )
            last_scatter = sc_t

            ax_t.set_title(f"{protein}", fontsize=title_fontsize, fontweight="bold")
            ax_t.set_xticks([])
            ax_t.set_yticks([])
            ax_t.set_aspect("equal", adjustable="box")

            if col_idx == 0:
                ax_t.set_ylabel("Truth", fontsize=label_fontsize, fontweight="bold")

            for sp in ax_t.spines.values():
                sp.set_visible(True)
                sp.set_color("gray")
                sp.set_linewidth(0.8)

            for m_i, m_name in enumerate(method_names, start=1):
                pred_values, true_values_m = method_dicts[m_name][protein]
                pred_values = np.asarray(pred_values).reshape(-1)
                true_values_m = np.asarray(true_values_m).reshape(-1)

                pred_norm = (pred_values - np.nanmin(pred_values)) / (
                    np.nanmax(pred_values) - np.nanmin(pred_values) + 1e-10
                )

                pcc = safe_pcc(true_values_m, pred_values)
                pcc_txt = "nan" if np.isnan(pcc) else f"{pcc:.3f}"

                ax_p = axes[row_base + m_i, col_idx]
                sc_p = ax_p.scatter(
                    umap_result[:, 0],
                    umap_result[:, 1],
                    c=pred_norm,
                    cmap=cmap,
                    alpha=alpha,
                    s=point_size,
                    vmin=vmin,
                    vmax=vmax,
                    edgecolors="none",
                    rasterized=True,
                )
                last_scatter = sc_p

                ax_p.set_title(f"PCC: {pcc_txt}", fontsize=pcc_fontsize, fontweight="bold")
                ax_p.set_xticks([])
                ax_p.set_yticks([])
                ax_p.set_aspect("equal", adjustable="box")

                if col_idx == 0:
                    ax_p.set_ylabel(m_name, fontsize=label_fontsize, fontweight="bold")

                for sp in ax_p.spines.values():
                    sp.set_visible(True)
                    sp.set_color("gray")
                    sp.set_linewidth(0.8)

        for idx in range(n_this, n_blocks * n_cols):
            block_idx = idx // n_cols
            col_idx = idx % n_cols
            row_base = block_idx * rows_per_block

            for r in range(rows_per_block):
                axes[row_base + r, col_idx].axis("off")

        plt.tight_layout(rect=layout_rect)

        cbar_ax = fig.add_axes(cbar_rect)
        cbar = fig.colorbar(last_scatter, cax=cbar_ax)
        cbar.set_label("Relative Intensity", rotation=270, labelpad=18, fontsize=cbar_label_fontsize)
        cbar.ax.tick_params(labelsize=cbar_tick_fontsize)

        plt.show()
        figs.append(fig)

    print(f"Total number of proteins: {len(protein_names)}")
    print(f"Number of proteins per figure: {batch_size}")
    print(f"Total number of figures: {math.ceil(len(protein_names) / batch_size)}")

    return figs


def build_protein_expression_from_adt_dict(adt_dict, cell_ids=None, protein_names=None):
    """
    Convert an ADT dictionary into true and predicted protein expression matrices.

    Parameters
    ----------
    adt_dict : dict
        {protein: (pred_values, true_values)}

    cell_ids : array-like or None
        Optional cell IDs used as the DataFrame index.

    protein_names : list[str] or None
        Proteins to include. If None, all proteins in adt_dict are used.
    """
    if protein_names is None:
        protein_names = list(adt_dict.keys())
    else:
        protein_names = list(protein_names)

    if len(protein_names) == 0:
        raise ValueError("No proteins were provided.")

    first_pred, first_true = adt_dict[protein_names[0]]
    first_pred = np.asarray(first_pred).reshape(-1)
    first_true = np.asarray(first_true).reshape(-1)

    if first_pred.shape != first_true.shape:
        raise ValueError(
            f"pred/true length mismatch for {protein_names[0]}: "
            f"{first_pred.shape} vs {first_true.shape}"
        )

    n_cells = first_true.shape[0]
    if cell_ids is None:
        cell_ids = range(n_cells)

    pred_matrix = np.vstack([np.asarray(adt_dict[p][0]).reshape(-1) for p in protein_names]).T
    true_matrix = np.vstack([np.asarray(adt_dict[p][1]).reshape(-1) for p in protein_names]).T

    true_protein_expression = pd.DataFrame(true_matrix, index=cell_ids, columns=protein_names)
    predicted_protein_expression = pd.DataFrame(pred_matrix, index=cell_ids, columns=protein_names)
    return true_protein_expression, predicted_protein_expression


def zscore_protein_expression(true_protein_expression, predicted_protein_expression, *, fit_on="true"):
    """
    Z-score true and predicted protein expression matrices.

    fit_on="true" fits the scaler on true values and applies the same transform
    to predictions. fit_on="each" scales true and predicted values separately.
    """
    if fit_on not in ("true", "each"):
        raise ValueError("fit_on must be either 'true' or 'each'.")

    true_vals = true_protein_expression.values
    pred_vals = predicted_protein_expression.values
    if not np.isfinite(true_vals).all():
        raise ValueError("true_protein_expression contains NaN or Inf values.")
    if not np.isfinite(pred_vals).all():
        raise ValueError("predicted_protein_expression contains NaN or Inf values.")

    if fit_on == "true":
        scaler = StandardScaler()
        true_z = scaler.fit_transform(true_vals)
        pred_z = scaler.transform(pred_vals)
    else:
        true_z = StandardScaler().fit_transform(true_vals)
        pred_z = StandardScaler().fit_transform(pred_vals)

    true_z_df = pd.DataFrame(
        true_z,
        index=true_protein_expression.index,
        columns=true_protein_expression.columns,
    )
    pred_z_df = pd.DataFrame(
        pred_z,
        index=predicted_protein_expression.index,
        columns=predicted_protein_expression.columns,
    )
    return true_z_df, pred_z_df


def protein_level_rmse(true_protein_expression, predicted_protein_expression):
    """Compute protein-level RMSE across cells."""
    return np.sqrt(((predicted_protein_expression - true_protein_expression) ** 2).mean(axis=0))


def protein_level_mae(true_protein_expression, predicted_protein_expression):
    """Compute protein-level MAE across cells."""
    return (predicted_protein_expression - true_protein_expression).abs().mean(axis=0)


def full_eval_for_adt_dict(adt_dict, *, umap_adata=None, cell_ids=None, protein_names=None, fit_on="true"):
    """Compute protein-level RMSE in z-score space for one ADT dictionary."""
    if cell_ids is None and umap_adata is not None:
        cell_ids = umap_adata.obs_names

    true_expr, pred_expr = build_protein_expression_from_adt_dict(
        adt_dict,
        cell_ids=cell_ids,
        protein_names=protein_names,
    )
    true_z, pred_z = zscore_protein_expression(true_expr, pred_expr, fit_on=fit_on)
    rmse_z = protein_level_rmse(true_z, pred_z)
    return pd.Series(rmse_z, index=true_z.columns)


def full_eval_mae_for_adt_dict(adt_dict, *, umap_adata=None, cell_ids=None, protein_names=None, fit_on="true"):
    """Compute protein-level MAE in z-score space for one ADT dictionary."""
    if cell_ids is None and umap_adata is not None:
        cell_ids = umap_adata.obs_names

    true_expr, pred_expr = build_protein_expression_from_adt_dict(
        adt_dict,
        cell_ids=cell_ids,
        protein_names=protein_names,
    )
    true_z, pred_z = zscore_protein_expression(true_expr, pred_expr, fit_on=fit_on)
    mae_z = protein_level_mae(true_z, pred_z)
    return pd.Series(mae_z, index=true_z.columns)


def build_error_metric_table(method_dicts, metric="rmse", *, umap_adata=None, cell_ids=None, protein_names=None, fit_on="true"):
    """
    Build a protein-by-method table for z-score RMSE or MAE.

    Parameters
    ----------
    metric : {"rmse", "mae"}
        Error metric to compute.
    """
    if protein_names is None:
        protein_sets = [set(d.keys()) for d in method_dicts.values()]
        protein_names = sorted(list(set.intersection(*protein_sets)))
        if len(protein_names) == 0:
            raise ValueError("No shared proteins were found across method_dicts.")

    eval_func = {
        "rmse": full_eval_for_adt_dict,
        "mae": full_eval_mae_for_adt_dict,
    }.get(metric)
    if eval_func is None:
        raise ValueError("metric must be either 'rmse' or 'mae'.")

    results = {}
    for method_name, adt_dict in method_dicts.items():
        metric_series = eval_func(
            adt_dict,
            umap_adata=umap_adata,
            cell_ids=cell_ids,
            protein_names=protein_names,
            fit_on=fit_on,
        )
        results[method_name] = metric_series.values

    return pd.DataFrame(results, index=protein_names)


def plot_error_metric_boxplot(
    error_by_method,
    *,
    metric_label="protein_rmse_z",
    title="Protein-level RMSE (z-score space)",
    palette="Set2",
    show_points=True,
    fig_width=None,
    height=5,
    rotate=30,
):
    """Plot a protein-level error table as a model-wise boxplot."""
    plot_df = (
        error_by_method
        .reset_index()
        .melt(id_vars="index", var_name="method", value_name=metric_label)
        .rename(columns={"index": "protein"})
    )
    n_methods = plot_df["method"].nunique()
    if fig_width is None:
        fig_width = max(12, 1.25 * n_methods)

    fig, ax = plt.subplots(figsize=(fig_width, height))
    sns.boxplot(
        x="method",
        y=metric_label,
        data=plot_df,
        palette=palette,
        showfliers=False,
        ax=ax,
    )
    if show_points:
        sns.stripplot(
            x="method",
            y=metric_label,
            data=plot_df,
            color="black",
            size=3,
            alpha=0.6,
            jitter=0.15,
            ax=ax,
        )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Model", fontsize=10)
    ax.set_ylabel(metric_label, fontsize=10)
    ax.tick_params(axis="x", rotation=rotate)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    return fig, ax, plot_df


def _safe_corr(y_true, y_pred, kind="pearson"):
    x = np.asarray(y_true).reshape(-1)
    y = np.asarray(y_pred).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if x.size != y.size or x.size < 2:
        return np.nan
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan

    try:
        if kind == "pearson":
            return pearsonr(x, y)[0]
        if kind == "spearman":
            return spearmanr(x, y)[0]
        raise ValueError(f"Unknown correlation type: {kind}")
    except Exception:
        return np.nan


def _ccc(y_true, y_pred):
    x = np.asarray(y_true).reshape(-1)
    y = np.asarray(y_pred).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if x.size != y.size or x.size == 0:
        return np.nan

    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x), np.var(y)
    cov = np.mean((x - mx) * (y - my))
    denom = vx + vy + (mx - my) ** 2

    if denom == 0:
        return np.nan
    return 2.0 * cov / denom


def build_protein_long_from_method_dicts(
    method_dicts,
    protein_names=None,
    metrics=("PCC", "Spearman", "CCC"),
):
    """
    Build a long-format protein metric table from method_dicts.

    method_dicts format:
    {
        "modelA": {"protein1": (pred, truth), "protein2": (pred, truth), ...},
        "modelB": {...},
    }
    """
    if not method_dicts:
        raise ValueError("method_dicts is empty.")

    if protein_names is None:
        protein_sets = [set(d.keys()) for d in method_dicts.values()]
        protein_names = sorted(list(set.intersection(*protein_sets)))
        if len(protein_names) == 0:
            raise ValueError("No shared proteins were found across method_dicts.")

    rows = []
    for model_name, adt_dict in method_dicts.items():
        for protein in protein_names:
            if protein not in adt_dict:
                continue

            pred, truth = adt_dict[protein]
            pred = np.asarray(pred).reshape(-1)
            truth = np.asarray(truth).reshape(-1)

            if pred.size != truth.size or pred.size == 0:
                continue

            if "PCC" in metrics:
                rows.append({
                    "protein": protein,
                    "Metric": "PCC",
                    "Score": _safe_corr(truth, pred, "pearson"),
                    "Model": model_name,
                })

            if "Spearman" in metrics:
                rows.append({
                    "protein": protein,
                    "Metric": "Spearman",
                    "Score": _safe_corr(truth, pred, "spearman"),
                    "Model": model_name,
                })

            if "CCC" in metrics:
                rows.append({
                    "protein": protein,
                    "Metric": "CCC",
                    "Score": _ccc(truth, pred),
                    "Model": model_name,
                })

    protein_long = pd.DataFrame(rows)
    if protein_long.empty:
        raise ValueError("protein_long is empty. Check for length mismatches or missing data.")

    protein_long["Score"] = pd.to_numeric(protein_long["Score"], errors="coerce")
    protein_long = protein_long.dropna(subset=["Score"]).reset_index(drop=True)
    return protein_long


def _set_zoomed_ylim(values, pad=0.08, q_low=0.03, q_high=0.97):
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if vals.empty:
        return

    lo, hi = vals.quantile(q_low), vals.quantile(q_high)
    if lo == hi:
        lo -= 0.05
        hi += 0.05

    span = hi - lo
    plt.ylim(max(-1, lo - pad * span), min(1, hi + pad * span))


def plot_one_metric_per_figure(
    protein_long,
    models=None,
    metric_order=("PCC", "Spearman", "CCC"),
    show_points=True,
    base_width=0.95,
    min_width=9,
    height=5.4,
    rotate=35,
    palette=NATURE_PALETTE,
    zoom_y=True,
):
    """Plot each metric in protein_long as a separate model-wise figure."""
    if protein_long.empty:
        print("protein_long is empty; nothing to plot.")
        return []

    df = protein_long.copy()

    if models is not None:
        df = df[df["Model"].isin(models)]
        model_order = [m for m in models if m in df["Model"].unique()]
    else:
        model_order = df["Model"].drop_duplicates().tolist()

    if df.empty:
        print("No rows remain after model filtering. Check the model names.")
        return []

    metrics_exist = df["Metric"].dropna().unique().tolist()
    metrics = [m for m in metric_order if m in metrics_exist] + [
        m for m in metrics_exist if m not in metric_order
    ]

    fig_w = max(min_width, base_width * len(model_order))
    figs = []

    for metric in metrics:
        sub = df[df["Metric"] == metric].copy()
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(fig_w, height))
        sns.boxplot(
            data=sub,
            x="Model",
            y="Score",
            order=model_order,
            palette=palette,
            showfliers=False,
            linewidth=1.2,
            width=0.6,
            ax=ax,
        )

        if show_points:
            sns.stripplot(
                data=sub,
                x="Model",
                y="Score",
                order=model_order,
                color="black",
                size=2.8,
                alpha=0.45,
                jitter=0.18,
                ax=ax,
            )

        ax.set_title(metric, fontsize=14, fontweight="bold")
        ax.set_xlabel("Model", fontsize=11)
        ax.set_ylabel("Score", fontsize=11)
        ax.tick_params(axis="x", rotation=rotate)
        ax.grid(True, axis="y", alpha=0.25)
        sns.despine(ax=ax)

        if zoom_y:
            _set_zoomed_ylim(sub["Score"])
        else:
            ax.set_ylim(-1.0, 1.0)

        plt.tight_layout()
        plt.show()
        figs.append(fig)

    return figs


def build_error_metric_long_from_method_dicts(
    method_dicts,
    umap_adata=None,
    protein_names=None,
    fit_on="true",
):
    """Build a long DataFrame containing z-score RMSE and MAE for each method."""
    if protein_names is None:
        protein_sets = [set(d.keys()) for d in method_dicts.values()]
        protein_names = sorted(list(set.intersection(*protein_sets)))
        if len(protein_names) == 0:
            raise ValueError("No shared proteins were found across method_dicts.")

    rows = []
    for method_name, adt_dict in method_dicts.items():
        rmse_series = full_eval_for_adt_dict(
            adt_dict,
            umap_adata=umap_adata,
            protein_names=protein_names,
            fit_on=fit_on,
        )
        mae_series = full_eval_mae_for_adt_dict(
            adt_dict,
            umap_adata=umap_adata,
            protein_names=protein_names,
            fit_on=fit_on,
        )

        for protein in protein_names:
            rows.append({
                "protein": protein,
                "Metric": "RMSE",
                "Score": rmse_series.loc[protein],
                "Model": method_name,
            })
            rows.append({
                "protein": protein,
                "Metric": "MAE",
                "Score": mae_series.loc[protein],
                "Model": method_name,
            })

    return pd.DataFrame(rows)


def plot_nature_benchmark_all_metrics(
    benchmark_long,
    models=None,
    metric_order=("PCC", "Spearman", "CCC", "RMSE", "MAE"),
    higher_better_metrics=("PCC", "Spearman", "CCC"),
    lower_better_metrics=("RMSE", "MAE"),
    top_n=3,
    panel_width=4.2,
    row_height_per_model=0.24,
    min_row_height=3.4,
    show_points=True,
    save_path=None,
):
    """Plot all benchmark metrics with a top-method ranking panel."""
    df = benchmark_long.copy()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df = df.dropna(subset=["Score"])

    if models is not None:
        df = df[df["Model"].isin(models)]
        model_order = [m for m in models if m in df["Model"].unique()]
    else:
        model_order = df["Model"].drop_duplicates().tolist()

    metrics = [m for m in metric_order if m in df["Metric"].unique()]
    palette = make_nature_palette(model_order)

    sns.set_theme(
        context="paper",
        style="ticks",
        font="Arial",
        rc={
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )

    n_methods = len(model_order)
    fig_w = panel_width * 3
    fig_h = max(min_row_height * 2, row_height_per_model * n_methods * 2)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(fig_w, fig_h),
        constrained_layout=True,
    )
    axes = axes.reshape(-1)

    for ax, metric in zip(axes[:5], metrics):
        sub = df[df["Metric"] == metric].copy()
        sns.boxplot(
            data=sub,
            y="Model",
            x="Score",
            order=model_order,
            palette=palette,
            showfliers=False,
            width=0.55,
            linewidth=0.9,
            ax=ax,
            boxprops={"edgecolor": "black"},
            medianprops={"color": "black", "linewidth": 1.1},
            whiskerprops={"color": "black", "linewidth": 0.9},
            capprops={"color": "black", "linewidth": 0.9},
        )

        if show_points:
            sns.stripplot(
                data=sub,
                y="Model",
                x="Score",
                order=model_order,
                color="black",
                size=1.7,
                alpha=0.30,
                jitter=0.16,
                ax=ax,
            )

        ax.set_title(metric, fontsize=10, fontweight="bold")
        ax.set_xlabel("Score", fontsize=9)
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", color="#EAEAEA", linewidth=0.6)
        ax.set_axisbelow(True)

        vals = sub["Score"].dropna()
        if vals.empty:
            continue

        if metric in lower_better_metrics:
            lo, hi = vals.quantile(0.02), vals.quantile(0.90)
        else:
            lo, hi = vals.quantile(0.03), vals.quantile(0.97)

        if lo == hi:
            lo -= 0.05
            hi += 0.05
        span = hi - lo

        if metric in higher_better_metrics:
            upper_xlim = min(1, hi + 0.10 * span)
            ax.set_xlim(max(-1, lo - 0.10 * span), upper_xlim)
        else:
            upper_xlim = hi + 0.10 * span
            ax.set_xlim(max(0, lo - 0.10 * span), upper_xlim)

        sns.despine(ax=ax)

    for ax in axes[len(metrics):5]:
        ax.axis("off")

    rank_ax = axes[5]
    mean_df = (
        df.groupby(["Metric", "Model"], as_index=False)["Score"]
        .mean()
        .rename(columns={"Score": "Mean"})
    )

    top_rows = []
    for metric in metrics:
        sub = mean_df[mean_df["Metric"] == metric].copy()
        if sub.empty:
            continue

        ascending = metric in lower_better_metrics
        sub = sub.sort_values("Mean", ascending=ascending).head(top_n)
        sub["Rank"] = np.arange(1, len(sub) + 1)
        top_rows.append(sub)

    top_df = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame()
    metric_to_x = {metric: i for i, metric in enumerate(metrics)}

    for _, row in top_df.iterrows():
        rank_ax.scatter(
            metric_to_x[row["Metric"]],
            row["Rank"],
            s=85,
            color=palette[row["Model"]],
            edgecolor="black",
            linewidth=0.6,
            zorder=3,
        )

    rank_ax.set_title(f"Top {top_n} methods", fontsize=10, fontweight="bold")
    rank_ax.set_xticks(range(len(metrics)))
    rank_ax.set_xticklabels(metrics, rotation=35, ha="right", fontsize=8)
    rank_ax.set_yticks(range(1, top_n + 1))
    rank_ax.set_yticklabels([f"Rank {i}" for i in range(1, top_n + 1)], fontsize=8)
    rank_ax.invert_yaxis()
    rank_ax.set_xlabel("")
    rank_ax.set_ylabel("")
    rank_ax.grid(color="#EAEAEA", linewidth=0.6)
    rank_ax.set_axisbelow(True)
    sns.despine(ax=rank_ax)

    top_models = top_df["Model"].drop_duplicates().tolist() if not top_df.empty else []
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor=palette[model],
            markeredgecolor="black",
            label=model,
        )
        for model in top_models
    ]

    if handles:
        rank_ax.legend(
            handles=handles,
            title="Top-ranked methods",
            frameon=False,
            fontsize=7,
            title_fontsize=8,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
        )

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight")

    plt.show()
    return top_df