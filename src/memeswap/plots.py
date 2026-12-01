from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def umap_figure(spaces: dict, df, out_path) -> None:
    """One column per embedding space; top row colored by template, bottom row by topic."""
    import umap

    tpl_codes = df.template_id.astype("category").cat.codes.to_numpy()
    topics = df.topic_main.fillna("(none)")
    names = [t for t in sorted(topics.unique()) if t != "(none)"]
    cmap_tpl, cmap_top = plt.get_cmap("gist_ncar"), plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, len(spaces), figsize=(5.2 * len(spaces), 9.6), squeeze=False)
    for j, (name, emb) in enumerate(spaces.items()):
        xy = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="cosine", random_state=0).fit_transform(emb)
        ax = axes[0, j]
        ax.scatter(xy[:, 0], xy[:, 1], c=cmap_tpl(tpl_codes / (tpl_codes.max() + 1)), s=7)
        ax.set_title(f"{name}\ncolored by template", fontsize=11)
        ax = axes[1, j]
        none = (topics == "(none)").to_numpy()
        ax.scatter(xy[none, 0], xy[none, 1], c="#d0d0d0", s=5)
        for k, t in enumerate(names):
            m = (topics == t).to_numpy()
            ax.scatter(xy[m, 0], xy[m, 1], color=cmap_top(k), s=8, label=t)
        ax.set_title(f"{name}\ncolored by topic", fontsize=11)
        if j == len(spaces) - 1:
            ax.legend(fontsize=8, markerscale=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
