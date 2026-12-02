"""Run the full experiment.

For every seed: train the multitask model (or load its checkpoint), rank
Grad-CAM, Saliency Map and Integrated Gradients by Top-K Overlap, and collect
the training curves. Then print mean ± std over seeds, save the figures to
``plot_results/visualize`` and open the interactive Top-K Overlap dashboard.

Usage:
    python main.py
"""

from config import Config, set_seed
from data.download_dataset import download_and_unzip
from mvt.run_mvt import RunMVT
from plot_results.plot_results import (
    CLASS_NAME_MAP,
    plot_accuracy_across_seeds,
    plot_accuracy_loss_across_seeds,
    plot_winrate_boxplots,
    print_mean_std_metrics,
)

SEEDS = list(range(42, 52))  # 10 runs


def main(seeds=SEEDS, show: bool = True, **config_kwargs):
    """Run the whole pipeline over ``seeds``.

    Args:
        seeds: Seeds to run. The dashboard uses the model of the last seed.
        show: Open the figures and the dashboard in the browser. The dashboard
            starts a Panel server and blocks until it is stopped.
        **config_kwargs: Extra arguments for :class:`config.Config`
            (e.g. ``epochs``, ``data_dir``, ``output_dir``).

    Returns:
        The Top-K Overlap dashboard (a Panel layout).
    """
    download_and_unzip(Config(seed=seeds[0], **config_kwargs))

    dict_metrics_seed, dict_win_rate_seed = {}, {}
    for seed in seeds:
        cf = Config(seed=seed, **config_kwargs)
        set_seed(seed)
        results = RunMVT(cf).get_results()

        dict_win_rate_seed[seed] = {
            "train": results["dict_win_rate_train"],
            "test": results["dict_win_rate_test"],
        }
        dict_metrics_seed[seed] = {
            "train": results["dict_metrics_train"],
            "test": results["dict_metrics_test"],
        }

    print_mean_std_metrics(dict_metrics_seed, dict_win_rate_seed, CLASS_NAME_MAP)

    # cf is the config of the last seed; figures go to its visualize folder
    figures = [
        plot_accuracy_across_seeds(dict_metrics_seed, cf),
        plot_accuracy_loss_across_seeds(dict_metrics_seed, cf),
        plot_winrate_boxplots(dict_win_rate_seed, cf, CLASS_NAME_MAP),
    ]
    dashboard = RunMVT(cf).build_tko_dashboard()

    if show:
        for fig in figures:
            fig.show()
        dashboard.show()
    return dashboard


if __name__ == "__main__":
    main()
