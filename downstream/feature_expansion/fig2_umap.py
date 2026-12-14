"""UMAP panel plotting functions from the feature-expansion visualization code."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.patches import Patch
from scipy.stats import pearsonr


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


def _umap_xy_limits(umap_result, pad=0.04):
    """Return padded UMAP x/y limits so every panel shares the same view."""
    coords = np.asarray(umap_result)
    xmin = float(np.nanmin(coords[:, 0]))
    xmax = float(np.nanmax(coords[:, 0]))
    ymin = float(np.nanmin(coords[:, 1]))
    ymax = float(np.nanmax(coords[:, 1]))
    dx = max(xmax - xmin, 1e-6) * pad
    dy = max(ymax - ymin, 1e-6) * pad
    return xmin - dx, xmax + dx, ymin - dy, ymax + dy


def _umap_data_aspect(umap_result, pad=0.04):
    """Return data width/height used to keep UMAP panels equal-aspect."""
    xmin, xmax, ymin, ymax = _umap_xy_limits(umap_result, pad=pad)
    return max(xmax - xmin, 1e-6) / max(ymax - ymin, 1e-6)


def _fig_height_for_width(fig_w, n_rows, n_cols, data_aspect, layout_rect, wspace, hspace):
    """Choose figure height so equal-aspect UMAPs fill the given width."""
    left, bottom, right, top = layout_rect
    avail_w = max(right - left, 1e-6)
    avail_h = max(top - bottom, 1e-6)
    col_factor = n_cols + max(n_cols - 1, 0) * wspace
    row_factor = n_rows + max(n_rows - 1, 0) * hspace
    panel_w_in = fig_w * avail_w / col_factor
    panel_h_in = panel_w_in / max(data_aspect, 1e-6)
    return (panel_h_in * row_factor) / avail_h


def _tight_pack_equal_aspect_axes(fig, axes, data_aspect, layout_rect, wspace=0.03, hspace=0.12):
    """Place equal-aspect UMAPs so they fill the available width, with small column gaps."""
    axes = np.atleast_2d(axes)
    n_rows, n_cols = axes.shape
    left, bottom, right, top = layout_rect
    avail_w = max(right - left, 1e-6)
    avail_h = max(top - bottom, 1e-6)
    fig_w, fig_h = fig.get_size_inches()
    target_ratio = data_aspect * fig_h / fig_w

    col_factor = n_cols + max(n_cols - 1, 0) * wspace
    row_factor = n_rows + max(n_rows - 1, 0) * hspace
    panel_w = avail_w / col_factor
    panel_h = panel_w / max(target_ratio, 1e-6)
    if panel_h * row_factor > avail_h:
        panel_h = avail_h / row_factor
        panel_w = target_ratio * panel_h

    grid_w = panel_w * col_factor
    grid_h = panel_h * row_factor
    x0 = left + max(avail_w - grid_w, 0.0) * 0.5
    y0 = bottom + max(avail_h - grid_h, 0.0) * 0.5
    wpad = wspace * panel_w
    hpad = hspace * panel_h

    for r in range(n_rows):
        for c in range(n_cols):
            x = x0 + c * (panel_w + wpad)
            y = y0 + (n_rows - 1 - r) * (panel_h + hpad)
            axes[r, c].set_position([x, y, panel_w, panel_h])
            axes[r, c].set_aspect("equal", adjustable="box")


def _celltype_cluster_items(
    umap_result,
    celltype_labels,
    min_cells=30,
    skip_labels=("unassigned", "NA", "nan", "None"),
):
    """Return named UMAP clusters that are large enough to annotate."""
    coords = np.asarray(umap_result)
    labels = np.asarray(celltype_labels).astype(str)
    skip = {str(x).strip().lower() for x in skip_labels}
    items = []
    for celltype, idx in pd.Series(labels).groupby(labels, sort=False).groups.items():
        name = str(celltype).strip()
        if name.lower() in skip:
            continue
        idx = np.asarray(idx)
        if idx.size < min_cells:
            continue
        xy = coords[idx]
        finite = np.isfinite(xy).all(axis=1)
        xy = xy[finite]
        if xy.shape[0] < min_cells:
            continue
        items.append({"name": name, "xy": xy, "target": np.median(xy, axis=0)})
    return items, coords, labels


def _rotate_vec(vec, deg):
    rad = np.deg2rad(deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    return np.array([cos_a * vec[0] - sin_a * vec[1], sin_a * vec[0] + cos_a * vec[1]], dtype=float)


def _emptiest_angle(used_angles):
    """Return the midpoint of the largest angular gap."""
    if len(used_angles) == 0:
        return 0.0
    angs = np.sort(np.mod(np.asarray(used_angles, dtype=float), 2.0 * np.pi))
    extended = np.concatenate([angs, angs[:1] + 2.0 * np.pi])
    gaps = np.diff(extended)
    i = int(np.argmax(gaps))
    return float(angs[i] + 0.5 * gaps[i])


def _filter_cluster_items(items, annotate_contains=None):
    """Keep clusters whose names contain any of the given substrings."""
    if annotate_contains is None:
        return items
    if isinstance(annotate_contains, str):
        keys = [annotate_contains]
    else:
        keys = list(annotate_contains)
    keys = [str(k).strip().lower() for k in keys if str(k).strip()]
    if not keys:
        return items
    kept = []
    for item in items:
        name = item["name"].lower()
        if any(key in name for key in keys):
            kept.append(item)
    return kept


def _leader_text_positions(
    items,
    coords,
    ax,
    stub_frac=0.050,
    min_point_sep_frac=0.060,
    avoid_top_frac=0.20,
):
    """Place short H/V stubs into the nearest empty pocket beside each cluster."""
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xspan = max(xmax - xmin, 1e-6)
    yspan = max(ymax - ymin, 1e-6)
    span = max(xspan, yspan)
    stub0 = stub_frac * span
    min_sep = min_point_sep_frac * span
    title_y = ymax - avoid_top_frac * yspan

    # Coarse occupancy grid for empty-pocket search.
    nx, ny = 48, 48
    xedges = np.linspace(xmin, xmax, nx + 1)
    yedges = np.linspace(ymin, ymax, ny + 1)
    dens, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=[xedges, yedges])
    dens = dens.T  # row = y
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    cell_w = xedges[1] - xedges[0]
    cell_h = yedges[1] - yedges[0]

    cardinal = [
        np.array([1.0, 0.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 1.0]),
    ]

    def _dmin(pt):
        return float(np.min(np.hypot(coords[:, 0] - pt[0], coords[:, 1] - pt[1])))

    def _preferred_dirs(name, x_frac, y_frac):
        key = str(name).lower()
        if "platelet" in key:
            ordered = [np.array([-1.0, 0.0]), np.array([0.0, -1.0]), np.array([1.0, 0.0])]
        elif "nonclassical" in key:
            ordered = [np.array([1.0, 0.0]), np.array([0.0, -1.0]), np.array([-1.0, 0.0])]
        elif "myeloid" in key:
            ordered = [np.array([1.0, 0.0]), np.array([0.0, -1.0]), np.array([-1.0, 0.0])]
        else:
            ordered = list(cardinal)
        # Drop upward into titles for top clusters.
        if y_frac > 0.58:
            ordered = [d for d in ordered if d[1] <= 0]
        if x_frac > 0.70:
            ordered = [d for d in ordered if d[0] <= 0] or ordered
        if x_frac < 0.30:
            ordered = [d for d in ordered if d[0] >= 0] or ordered
        # Append any missing cardinals as fallback.
        for d in cardinal:
            if not any(np.allclose(d, o) for o in ordered):
                if y_frac > 0.58 and d[1] > 0:
                    continue
                ordered.append(d)
        return ordered

    def _empty_pocket(tip, vec, name):
        """Search along vec for a short empty grid cell near tip."""
        nlen = max(len(str(name)), 4)
        half_w = 0.010 * nlen * xspan
        half_h = 0.022 * yspan
        best = None
        best_score = -np.inf
        for scale in np.linspace(0.8, 2.4, 9):
            text_xy = tip + vec * (stub0 * scale)
            if abs(vec[0]) >= abs(vec[1]):
                text_xy = np.array([text_xy[0], tip[1]], dtype=float)
            else:
                text_xy = np.array([tip[0], text_xy[1]], dtype=float)
            # Keep label footprint inside axes.
            if vec[0] > 0.5:
                if text_xy[0] + 2 * half_w > xmax - 0.01 * xspan:
                    continue
            elif vec[0] < -0.5:
                if text_xy[0] - 2 * half_w < xmin + 0.01 * xspan:
                    continue
            if vec[1] < -0.5:
                if text_xy[1] - 2 * half_h < ymin + 0.01 * yspan:
                    continue
            if text_xy[1] > title_y:
                continue
            # Occupancy at text center.
            ix = int(np.clip(np.searchsorted(xedges, text_xy[0]) - 1, 0, nx - 1))
            iy = int(np.clip(np.searchsorted(yedges, text_xy[1]) - 1, 0, ny - 1))
            # Also check neighbors covered by text box.
            occ = 0.0
            for dxi in (-1, 0, 1):
                for dyi in (-1, 0, 1):
                    jx = ix + dxi
                    jy = iy + dyi
                    if 0 <= jx < nx and 0 <= jy < ny:
                        occ += dens[jy, jx]
            d = _dmin(text_xy)
            if d < min_sep:
                continue
            if occ > 0:
                continue
            line_len = float(np.hypot(*(text_xy - tip)))
            # Sample the stub itself.
            clear = True
            for t in np.linspace(0.35, 1.0, 6):
                pt = tip + t * (text_xy - tip)
                if _dmin(pt) < min_sep * 0.5:
                    clear = False
                    break
            if not clear:
                continue
            score = d - 1.6 * line_len - 0.05 * occ
            if score > best_score:
                best_score = score
                best = (text_xy, line_len)
        return best

    order = sorted(range(len(items)), key=lambda i: -items[i]["xy"].shape[0])
    placed_by_idx = {}
    used_text = []

    for idx in order:
        item = items[idx]
        target = np.asarray(item["target"], dtype=float)
        xy = item["xy"]
        name = item["name"]
        y_frac = (target[1] - ymin) / yspan
        x_frac = (target[0] - xmin) / xspan

        candidates = []
        for vec in _preferred_dirs(name, x_frac, y_frac):
            proj = (xy - target) @ vec
            r_edge = float(np.percentile(proj, 88)) if proj.size >= 8 else float(np.max(proj))
            tip = target + vec * max(r_edge, 0.0)
            hit = _empty_pocket(tip, vec, name)
            if hit is None:
                continue
            text_xy, line_len = hit
            clash = 0.0
            for t0 in used_text:
                if float(np.hypot(*(text_xy - t0))) < 0.11 * span:
                    clash -= 0.25 * span
            candidates.append((_dmin(text_xy) - 1.4 * line_len + clash, text_xy, tip, vec))

        if candidates:
            candidates.sort(key=lambda t: -t[0])
            _, text_xy, tip, vec = candidates[0]
        else:
            # Fallback: short preferred stub even if not perfectly empty.
            vec = _preferred_dirs(name, x_frac, y_frac)[0]
            proj = (xy - target) @ vec
            r_edge = float(np.percentile(proj, 88)) if proj.size >= 8 else float(np.max(proj))
            tip = target + vec * max(r_edge, 0.0)
            text_xy = tip + vec * stub0
            if abs(vec[0]) >= abs(vec[1]):
                text_xy = np.array([text_xy[0], tip[1]], dtype=float)
            else:
                text_xy = np.array([tip[0], text_xy[1]], dtype=float)

        placed_by_idx[idx] = {
            "name": name,
            "target": tip,
            "text": np.asarray(text_xy, dtype=float),
            "vec": vec,
        }
        used_text.append(np.asarray(text_xy, dtype=float))

    return [placed_by_idx[i] for i in range(len(items))]


def _annotate_umap_celltypes(
    ax,
    umap_result,
    celltype_labels,
    fontsize=4.0,
    min_cells=30,
    skip_labels=("unassigned", "NA", "nan", "None"),
    style="on_data",
    annotate_contains=None,
):
    """Write cell-type names at UMAP cluster medians, or with leader lines."""
    if style not in {"on_data", "leader"}:
        raise ValueError('style must be either "on_data" or "leader".')

    items, coords, _labels = _celltype_cluster_items(
        umap_result,
        celltype_labels,
        min_cells=min_cells,
        skip_labels=skip_labels,
    )
    items = _filter_cluster_items(items, annotate_contains=annotate_contains)
    if len(items) == 0:
        return

    if style == "on_data":
        stroke = [patheffects.withStroke(linewidth=1.15, foreground="white")]
        for item in items:
            x, y = item["target"]
            ax.text(
                x,
                y,
                item["name"],
                fontsize=fontsize,
                ha="center",
                va="center",
                color="black",
                fontweight="bold",
                zorder=10,
                clip_on=True,
                path_effects=stroke,
            )
        return

    for item in _leader_text_positions(items, coords, ax):
        tip = item["target"]
        text_xy = item["text"]
        vec = item["vec"]
        ha = "left" if vec[0] > 0.3 else ("right" if vec[0] < -0.3 else "center")
        va = "bottom" if vec[1] > 0.3 else ("top" if vec[1] < -0.3 else "center")
        ax.annotate(
            item["name"],
            xy=(tip[0], tip[1]),
            xytext=(text_xy[0], text_xy[1]),
            fontsize=fontsize,
            ha=ha,
            va=va,
            color="black",
            fontweight="bold",
            zorder=10,
            clip_on=False,
            annotation_clip=False,
            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.85},
            arrowprops={
                "arrowstyle": "-",
                "color": "0.2",
                "lw": 0.7,
                "shrinkA": 0,
                "shrinkB": 0,
                "relpos": (0.5, 0.5),
            },
        )


def _categorical_celltype_colors(names):
    n = len(names)
    if n <= 10:
        cmap = plt.get_cmap("tab10")
        return {name: cmap(i) for i, name in enumerate(names)}
    cmap = plt.get_cmap("tab20")
    return {name: cmap(i % 20) for i, name in enumerate(names)}


def _plot_celltype_umap(
    ax,
    legend_ax,
    umap_result,
    celltype_labels,
    point_size=8,
    alpha=0.8,
    title="Cell type",
    title_fontsize=10,
    legend_fontsize=7,
    skip_labels=("unassigned", "NA", "nan", "None"),
    x_lim=None,
    y_lim=None,
    legend_loc="side",
):
    """Draw a discrete cell-type UMAP with a side or below-panel legend."""
    coords = np.asarray(umap_result)
    labels = pd.Series(np.asarray(celltype_labels).astype(str).reshape(-1))
    skip = {str(x).strip().lower() for x in skip_labels}
    counts = labels.value_counts()
    names = [str(n) for n in counts.index if str(n).strip().lower() not in skip]
    palette = _categorical_celltype_colors(names)
    colors = np.array([palette.get(lab, (0.82, 0.82, 0.82, 1.0)) for lab in labels], dtype=float)

    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=colors,
        alpha=alpha,
        s=point_size,
        edgecolors="none",
        rasterized=True,
    )
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    if x_lim is not None:
        ax.set_xlim(*x_lim)
    if y_lim is not None:
        ax.set_ylim(*y_lim)
    ax.set_aspect("equal", adjustable="box")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("gray")
        sp.set_linewidth(0.8)

    if legend_ax is None:
        return palette
    legend_ax.set_axis_off()
    handles = [
        Patch(facecolor=palette[name], edgecolor="none", label=name)
        for name in names
    ]
    below = str(legend_loc).lower() in {"below", "bottom", "upper center"}
    if below:
        ncol = 4 if len(names) > 16 else (3 if len(names) > 8 else 2)
        loc = "upper center"
        labelspacing = 0.55 if len(names) > 12 else 0.62
        columnspacing = 1.15
    else:
        ncol = 2 if len(names) > 10 else 1
        loc = "center left"
        labelspacing = 0.40 if len(names) > 12 else 0.48
        columnspacing = 0.85
    legend_ax.legend(
        handles=handles,
        loc=loc,
        frameon=False,
        fontsize=legend_fontsize,
        handlelength=1.0,
        handleheight=0.8,
        borderaxespad=0.0,
        labelspacing=labelspacing,
        ncol=ncol,
        columnspacing=columnspacing,
        handletextpad=0.45,
    )
    return palette


def _celltype_left_width_units(
    n_rows,
    n_prot_cols,
    wspace,
    hspace,
    legend_ratio=0.70,
    wspace_ct=0.06,
    wspace_leg=0.10,
    protein_scale=1.0,
    legend_loc="side",
):
    """Return (total width units, row factor, base width units).

    Width is measured in protein-panel widths at ``protein_scale=1``.
    Side legend: left UMAP occupies ``row_factor`` base units.
    Below legend: left UMAP matches the protein-grid height, so it is
    ``row_factor`` scaled protein-panel units wide.
    """
    row_factor = n_rows + max(n_rows - 1, 0) * hspace
    prot_factor = n_prot_cols + max(n_prot_cols - 1, 0) * wspace
    ps = max(float(protein_scale), 1e-6)
    below = str(legend_loc).lower() in {"below", "bottom", "upper center"}
    if below:
        base_units = row_factor + wspace_leg + prot_factor
        col_units = ps * row_factor + wspace_leg + ps * prot_factor
        return col_units, row_factor, base_units
    base_units = row_factor + wspace_ct + legend_ratio + wspace_leg + prot_factor
    col_units = row_factor + wspace_ct + legend_ratio + wspace_leg + ps * prot_factor
    return col_units, row_factor, base_units


def _fig_height_for_celltype_left(
    fig_w,
    n_rows,
    n_prot_cols,
    data_aspect,
    layout_rect,
    wspace,
    hspace,
    legend_ratio=0.70,
    wspace_ct=0.06,
    wspace_leg=0.10,
    protein_scale=1.0,
    legend_loc="side",
    legend_h_ratio=0.30,
    legend_pad=0.12,
):
    """Choose figure height for cell-type-left layout.

    Height follows the larger of the left UMAP and the scaled protein grid.
    With a below-panel legend, the protein grid matches the left column
    (UMAP + gap + legend) and figure height is set so equal-aspect panels
    fill the available width.
    """
    left, bottom, right, top = layout_rect
    avail_w = max(right - left, 1e-6)
    avail_h = max(top - bottom, 1e-6)
    col_units, row_factor, _base_units = _celltype_left_width_units(
        n_rows,
        n_prot_cols,
        wspace,
        hspace,
        legend_ratio=legend_ratio,
        wspace_ct=wspace_ct,
        wspace_leg=wspace_leg,
        protein_scale=protein_scale,
        legend_loc=legend_loc,
    )
    below = str(legend_loc).lower() in {"below", "bottom", "upper center"}
    if below:
        pad = max(float(legend_pad), 0.0)
        h_ratio = max(float(legend_h_ratio), 0.05)
        ct_h = avail_h / (1.0 + pad + h_ratio)
        prot_h = avail_h / max(row_factor, 1e-6)
        prot_factor = n_prot_cols + max(n_prot_cols - 1, 0) * wspace
        inner = ct_h + (wspace_leg + prot_factor) * prot_h
        return avail_w * fig_w / (max(data_aspect, 1e-6) * max(inner, 1e-6))
    unit_w = avail_w / max(col_units, 1e-6)
    scale = max(float(protein_scale), 1.0)
    return (scale * row_factor * unit_w * fig_w) / (max(data_aspect, 1e-6) * avail_h)


def _layout_celltype_left_axes(
    fig,
    n_rows,
    n_prot_cols,
    data_aspect,
    layout_rect,
    wspace=0.22,
    hspace=0.28,
    legend_ratio=0.70,
    wspace_ct=0.06,
    wspace_leg=0.10,
    protein_scale=1.0,
    legend_loc="side",
    legend_h_ratio=0.30,
    legend_pad=0.12,
):
    """Place a tall cell-type UMAP, a legend, and a protein UMAP grid.

    Side legend: ``protein_scale`` enlarges only the right-hand protein
    panels. Below legend: the protein grid is height-aligned with the
    left column (cell-type UMAP + gap + legend).
    """
    left, bottom, right, top = layout_rect
    avail_w = max(right - left, 1e-6)
    avail_h = max(top - bottom, 1e-6)
    fig_w, fig_h = fig.get_size_inches()
    target_ratio = data_aspect * fig_h / fig_w
    protein_scale = max(float(protein_scale), 1e-6)
    below = str(legend_loc).lower() in {"below", "bottom", "upper center"}
    col_units, row_factor, _base_units = _celltype_left_width_units(
        n_rows,
        n_prot_cols,
        wspace,
        hspace,
        legend_ratio=legend_ratio,
        wspace_ct=wspace_ct,
        wspace_leg=wspace_leg,
        protein_scale=protein_scale,
        legend_loc=legend_loc,
    )

    if below:
        pad = max(float(legend_pad), 0.0)
        h_ratio = max(float(legend_h_ratio), 0.05)
        left_h = avail_h
        ct_h = left_h / (1.0 + pad + h_ratio)
        gap_leg = pad * ct_h
        leg_h = h_ratio * ct_h
        prot_grid_h = left_h
        prot_h = prot_grid_h / max(row_factor, 1e-6)
        prot_w = prot_h * target_ratio
        ct_w = ct_h * target_ratio
        wpad = wspace * prot_w
        hpad = hspace * prot_h
        prot_grid_w = n_prot_cols * prot_w + max(n_prot_cols - 1, 0) * wpad
        unit_w = prot_w / protein_scale
        grid_w = ct_w + wspace_leg * prot_w + prot_grid_w
        grid_h = left_h
    else:
        unit_w = avail_w / max(col_units, 1e-6)
        prot_w = protein_scale * unit_w
        prot_h = prot_w / max(target_ratio, 1e-6)
        wpad = wspace * prot_w
        hpad = hspace * prot_h
        prot_grid_w = n_prot_cols * prot_w + max(n_prot_cols - 1, 0) * wpad
        prot_grid_h = n_rows * prot_h + max(n_rows - 1, 0) * hpad
        ct_w = row_factor * unit_w
        ct_h = ct_w / max(target_ratio, 1e-6)
        grid_w = ct_w + wspace_ct * unit_w + legend_ratio * unit_w + wspace_leg * unit_w + prot_grid_w
        grid_h = max(ct_h, prot_grid_h)
        gap_leg = 0.0
        leg_h = 0.0

    if grid_h > avail_h + 1e-9:
        s = avail_h / grid_h
        ct_w *= s
        ct_h *= s
        prot_w *= s
        prot_h *= s
        unit_w *= s
        wpad *= s
        hpad *= s
        prot_grid_w *= s
        prot_grid_h *= s
        grid_w *= s
        grid_h = avail_h
        leg_h *= s
        gap_leg *= s

    if grid_w > avail_w + 1e-9:
        s = avail_w / grid_w
        ct_w *= s
        ct_h *= s
        prot_w *= s
        prot_h *= s
        unit_w *= s
        wpad *= s
        hpad *= s
        prot_grid_w *= s
        prot_grid_h *= s
        grid_w = avail_w
        grid_h *= s
        leg_h *= s
        gap_leg *= s

    x0 = left + max(avail_w - grid_w, 0.0) * 0.5
    y0 = bottom + max(avail_h - grid_h, 0.0) * 0.5

    if below:
        y_ct = y0 + leg_h + gap_leg
        ax_ct = fig.add_axes([x0, y_ct, ct_w, ct_h])
        ax_ct.set_aspect("equal", adjustable="box")
        ax_leg = fig.add_axes([x0, y0, ct_w, leg_h])
        x_prot = x0 + ct_w + wspace_leg * prot_w
        y_prot_base = y0
    else:
        y_ct = y0 + max(grid_h - ct_h, 0.0) * 0.5
        ax_ct = fig.add_axes([x0, y_ct, ct_w, ct_h])
        ax_ct.set_aspect("equal", adjustable="box")
        x_leg = x0 + ct_w + wspace_ct * unit_w
        leg_w = legend_ratio * unit_w
        ax_leg = fig.add_axes([x_leg, y_ct, leg_w, ct_h])
        x_prot = x_leg + leg_w + wspace_leg * unit_w
        y_prot_base = y0 + max(grid_h - prot_grid_h, 0.0) * 0.5

    axes = np.empty((n_rows, n_prot_cols), dtype=object)
    for r in range(n_rows):
        for c in range(n_prot_cols):
            px = x_prot + c * (prot_w + wpad)
            py = y_prot_base + (n_rows - 1 - r) * (prot_h + hpad)
            ax = fig.add_axes([px, py, prot_w, prot_h])
            ax.set_aspect("equal", adjustable="box")
            axes[r, c] = ax
    return ax_ct, ax_leg, axes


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
    wspace=0.03,
    hspace=0.12,
    celltype_labels=None,
    celltype_fontsize=4.0,
    celltype_min_cells=30,
    celltype_on="all",
    celltype_label_style="on_data",
    celltype_annotate_contains=None,
    panel_layout="stacked",
    celltype_legend_ratio=1.25,
    celltype_legend_wspace=0.38,
    celltype_legend_fontsize=None,
    celltype_legend_loc="side",
    celltype_legend_height=0.30,
    celltype_legend_pad=0.12,
    protein_scale=1.0,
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
        If ``figsize=(width, None)``, height is chosen so equal-aspect
        protein UMAPs fill that width with only ``wspace`` gaps.

    layout_rect : tuple
        Main plot layout area: (left, bottom, right, top).
        Increase bottom and decrease top to make the plot more centered vertically.

    cbar_rect : tuple
        Colorbar position: (left, bottom, width, height).

    wspace, hspace : float
        Spacing between panels as a fraction of panel size. Smaller values
        pull neighboring protein UMAPs closer together.

    celltype_labels : array-like or None
        Per-cell labels aligned with umap_result, typically
        ``umap_adata.obs["celltype.l1"]``. When provided, names are written
        at each cluster median.

    celltype_on : {"all", "truth"}
        Draw cell-type labels on every panel, or only on the Truth row.

    celltype_label_style : {"on_data", "leader"}
        ``on_data`` writes names at cluster medians.
        ``leader`` draws a line from each cluster to a label placed off the points.

    celltype_annotate_contains : str or list[str] or None
        If set, only annotate cell types whose names contain one of these
        substrings (case-insensitive), e.g. ``"myeloid"`` or
        ``["myeloid", "platelet"]``.

    celltype_legend_ratio, celltype_legend_wspace : float
        For ``celltype_legend_loc="side"``, width of the legend column and
        the gap between that legend and the protein UMAPs, in protein-panel
        width units. For ``"below"``, ``celltype_legend_wspace`` is the gap
        between the left cell-type column and the protein grid.

    celltype_legend_loc : {"side", "below"}
        Place the cell-type legend to the right of the left UMAP, or under it.

    celltype_legend_height : float
        When the legend is below the cell-type UMAP, legend-strip height as
        a fraction of that UMAP's height.

    celltype_legend_pad : float
        When the legend is below the cell-type UMAP, vertical gap between
        the UMAP and the legend, as a fraction of the UMAP height.

    celltype_legend_fontsize : float or None
        Font size for the cell-type legend. Defaults to
        ``max(celltype_fontsize + 1.5, 8.5)``.

    protein_scale : float
        Enlarge only the right-hand protein UMAPs relative to the left
        cell-type panel when the legend is on the side (``1.0`` keeps the
        old matched size). When ``figsize=(width, None)`` and the legend
        is on the side, figure width is auto-expanded so the left panel
        keeps the same absolute size. With a below-panel legend the left
        UMAP is sized to match the protein-grid height.

    panel_layout : {"stacked", "row", "celltype_left"}
        ``stacked`` puts Truth and each method on separate rows.
        ``row`` puts Truth and predictions for each protein side by side
        in a single row: Truth, method 1, method 2, ...
        ``celltype_left`` puts a cell-type UMAP on the left spanning all
        protein rows. Proteins are columns: Truth on the first row,
        predictions on the rows below.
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
    umap_result = np.asarray(umap_result)
    umap_pad = 0.14 if panel_layout == "celltype_left" else 0.04
    data_aspect = _umap_data_aspect(umap_result, pad=umap_pad)
    x_min, x_max, y_min, y_max = _umap_xy_limits(umap_result, pad=umap_pad)

    if celltype_on not in {"all", "truth"}:
        raise ValueError('celltype_on must be either "all" or "truth".')
    if celltype_label_style not in {"on_data", "leader"}:
        raise ValueError('celltype_label_style must be either "on_data" or "leader".')
    if panel_layout not in {"stacked", "row", "celltype_left"}:
        raise ValueError('panel_layout must be one of "stacked", "row", or "celltype_left".')
    if str(celltype_legend_loc).lower() not in {"side", "below", "bottom", "upper center"}:
        raise ValueError('celltype_legend_loc must be "side" or "below".')
    if celltype_labels is not None:
        celltype_labels = np.asarray(celltype_labels).reshape(-1)
        if celltype_labels.shape[0] != umap_result.shape[0]:
            raise ValueError(
                "celltype_labels must have the same length as umap_result: "
                f"{celltype_labels.shape[0]} vs {umap_result.shape[0]}"
            )
    if panel_layout == "celltype_left" and celltype_labels is None:
        raise ValueError('panel_layout="celltype_left" requires celltype_labels.')

    for start in range(0, len(protein_names), batch_size):
        proteins_batch = protein_names[start:start + batch_size]
        n_this = len(proteins_batch)
        if panel_layout == "row":
            n_cols_plot = n_this * (1 + n_methods)
            n_rows_total = 1
            n_blocks = 1
        elif panel_layout == "celltype_left":
            n_cols_plot = n_this
            n_rows_total = 1 + n_methods
            n_blocks = 1
        else:
            n_blocks = math.ceil(n_this / n_cols)
            n_cols_plot = n_cols
            n_rows_total = n_blocks * rows_per_block

        this_figsize = figsize
        if panel_layout == "celltype_left":
            col_units, _row_factor, base_units = _celltype_left_width_units(
                n_rows_total,
                n_cols_plot,
                wspace,
                hspace,
                legend_ratio=celltype_legend_ratio,
                wspace_leg=celltype_legend_wspace,
                protein_scale=protein_scale,
                legend_loc=celltype_legend_loc,
            )
        else:
            col_units, base_units = None, None

        if this_figsize is None:
            if panel_layout == "celltype_left":
                this_figsize = (fig_w_per_col * col_units, fig_h_per_row * n_rows_total)
            else:
                this_figsize = (fig_w_per_col * n_cols_plot, fig_h_per_row * n_rows_total)
        elif this_figsize[1] is None:
            fig_w_use = this_figsize[0]
            legend_below = str(celltype_legend_loc).lower() in {"below", "bottom", "upper center"}
            if (
                panel_layout == "celltype_left"
                and (not legend_below)
                and protein_scale
                and float(protein_scale) != 1.0
            ):
                # Keep left cell-type absolute width unchanged while proteins grow.
                fig_w_use = this_figsize[0] * (col_units / max(base_units, 1e-6))
            if panel_layout == "celltype_left":
                this_figsize = (
                    fig_w_use,
                    _fig_height_for_celltype_left(
                        fig_w_use,
                        n_rows_total,
                        n_cols_plot,
                        data_aspect,
                        layout_rect,
                        wspace,
                        hspace,
                        legend_ratio=celltype_legend_ratio,
                        wspace_leg=celltype_legend_wspace,
                        protein_scale=protein_scale,
                        legend_loc=celltype_legend_loc,
                        legend_h_ratio=celltype_legend_height,
                        legend_pad=celltype_legend_pad,
                    ),
                )
            else:
                this_figsize = (
                    this_figsize[0],
                    _fig_height_for_width(
                        this_figsize[0],
                        n_rows_total,
                        n_cols_plot,
                        data_aspect,
                        layout_rect,
                        wspace,
                        hspace,
                    ),
                )

        if panel_layout == "celltype_left":
            fig = plt.figure(figsize=this_figsize, facecolor="white")
            ax_ct, ax_leg, axes = _layout_celltype_left_axes(
                fig,
                n_rows_total,
                n_cols_plot,
                data_aspect,
                layout_rect,
                wspace=wspace,
                hspace=hspace,
                legend_ratio=celltype_legend_ratio,
                wspace_leg=celltype_legend_wspace,
                protein_scale=protein_scale,
                legend_loc=celltype_legend_loc,
                legend_h_ratio=celltype_legend_height,
                legend_pad=celltype_legend_pad,
            )
            _plot_celltype_umap(
                ax_ct,
                ax_leg,
                umap_result,
                celltype_labels,
                point_size=point_size,
                alpha=alpha,
                title="Cell type",
                title_fontsize=title_fontsize,
                legend_fontsize=(
                    celltype_legend_fontsize
                    if celltype_legend_fontsize is not None
                    else max(float(celltype_fontsize) + 1.5, 8.5)
                ),
                x_lim=(x_min, x_max),
                y_lim=(y_min, y_max),
                legend_loc=celltype_legend_loc,
            )
        else:
            fig, axes = plt.subplots(
                n_rows_total,
                n_cols_plot,
                figsize=this_figsize,
                facecolor="white",
            )
            axes = np.atleast_2d(axes)
            if axes.shape != (n_rows_total, n_cols_plot):
                axes = axes.reshape(n_rows_total, n_cols_plot)

        last_scatter = None

        for idx, protein in enumerate(proteins_batch):
            if panel_layout == "row":
                truth_row, truth_col = 0, idx * (1 + n_methods)
            elif panel_layout == "celltype_left":
                truth_row, truth_col = 0, idx
            else:
                block_idx = idx // n_cols
                truth_col = idx % n_cols
                truth_row = block_idx * rows_per_block

            first_method = method_names[0]
            _, true_values = method_dicts[first_method][protein]
            true_values = np.asarray(true_values).reshape(-1)

            true_norm = (true_values - np.nanmin(true_values)) / (
                np.nanmax(true_values) - np.nanmin(true_values) + 1e-10
            )

            ax_t = axes[truth_row, truth_col]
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

            if panel_layout in {"row", "celltype_left"}:
                ax_t.set_title(f"{protein}\nTruth", fontsize=title_fontsize, fontweight="bold", pad=2)
            else:
                ax_t.set_title(f"{protein}", fontsize=title_fontsize, fontweight="bold", pad=2)
            ax_t.set_xticks([])
            ax_t.set_yticks([])
            ax_t.set_xlim(x_min, x_max)
            ax_t.set_ylim(y_min, y_max)
            ax_t.set_aspect("equal", adjustable="box")
            if celltype_labels is not None:
                _annotate_umap_celltypes(
                    ax_t,
                    umap_result,
                    celltype_labels,
                    fontsize=celltype_fontsize,
                    min_cells=celltype_min_cells,
                    style=celltype_label_style,
                    annotate_contains=celltype_annotate_contains,
                )

            if panel_layout == "stacked" and truth_col == 0:
                ax_t.set_ylabel("Truth", fontsize=label_fontsize, fontweight="bold", labelpad=3)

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

                if panel_layout == "row":
                    pred_row, pred_col = 0, idx * (1 + n_methods) + m_i
                elif panel_layout == "celltype_left":
                    pred_row, pred_col = m_i, idx
                else:
                    pred_row, pred_col = truth_row + m_i, truth_col
                ax_p = axes[pred_row, pred_col]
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

                if panel_layout in {"row", "celltype_left"}:
                    ax_p.set_title(f"{protein}\nPCC: {pcc_txt}", fontsize=pcc_fontsize, fontweight="bold", pad=2)
                else:
                    ax_p.set_title(f"PCC: {pcc_txt}", fontsize=pcc_fontsize, fontweight="bold", pad=2)
                ax_p.set_xticks([])
                ax_p.set_yticks([])
                ax_p.set_xlim(x_min, x_max)
                ax_p.set_ylim(y_min, y_max)
                ax_p.set_aspect("equal", adjustable="box")
                if celltype_labels is not None and celltype_on == "all":
                    _annotate_umap_celltypes(
                        ax_p,
                        umap_result,
                        celltype_labels,
                        fontsize=celltype_fontsize,
                        min_cells=celltype_min_cells,
                        style=celltype_label_style,
                        annotate_contains=celltype_annotate_contains,
                    )

                if panel_layout == "stacked" and pred_col == 0:
                    ax_p.set_ylabel(m_name, fontsize=label_fontsize, fontweight="bold", labelpad=3)

                for sp in ax_p.spines.values():
                    sp.set_visible(True)
                    sp.set_color("gray")
                    sp.set_linewidth(0.8)

        if panel_layout == "stacked":
            for idx in range(n_this, n_blocks * n_cols):
                block_idx = idx // n_cols
                col_idx = idx % n_cols
                row_base = block_idx * rows_per_block

                for r in range(rows_per_block):
                    axes[row_base + r, col_idx].axis("off")

        if panel_layout != "celltype_left":
            _tight_pack_equal_aspect_axes(
                fig,
                axes,
                data_aspect,
                layout_rect,
                wspace=wspace,
                hspace=hspace,
            )

        if panel_layout == "row":
            pos = axes[0, 0].get_position()
            cbar_ax = fig.add_axes([cbar_rect[0], pos.y0, cbar_rect[2], pos.height])
        elif panel_layout == "celltype_left":
            pos_top = axes[0, -1].get_position()
            pos_bot = axes[-1, -1].get_position()
            gap = 0.018
            cbar_w = cbar_rect[2]
            cbar_x = max(float(cbar_rect[0]), float(pos_top.x1) + gap)
            if cbar_x + cbar_w > 0.985:
                cbar_x = max(0.01, 0.985 - cbar_w)
            cbar_ax = fig.add_axes(
                [cbar_x, pos_bot.y0, cbar_w, pos_top.y1 - pos_bot.y0]
            )
        else:
            cbar_ax = fig.add_axes(cbar_rect)
        cbar = fig.colorbar(last_scatter, cax=cbar_ax)
        cbar.set_label("Relative Intensity", rotation=270, labelpad=10, fontsize=cbar_label_fontsize)
        cbar.ax.tick_params(labelsize=cbar_tick_fontsize)

        plt.show()
        figs.append(fig)

    print(f"Total number of proteins: {len(protein_names)}")
    print(f"Number of proteins per figure: {batch_size}")
    print(f"Total number of figures: {math.ceil(len(protein_names) / batch_size)}")

    return figs
