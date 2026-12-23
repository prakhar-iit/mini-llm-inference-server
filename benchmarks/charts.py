"""Shared finish for the study charts: legends under the plot, plain numbers on log axes, one save call."""

from pathlib import Path


def finish(fig, path: Path) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log" and not isinstance(axis.get_major_locator(), FixedLocator):
                axis.set_major_locator(LogLocator(subs=(1, 2, 5)))  # 0.5, 1, 2, 5, 10 … not 5×10⁻¹
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
                axis.set_minor_formatter(NullFormatter())
        old = ax.get_legend()
        if old:  # under the axis label, so it never covers the data
            handles, labels = ax.get_legend_handles_labels()
            old.remove()
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1 if len(labels) < 5 else 2,
                      frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"wrote {path}")
