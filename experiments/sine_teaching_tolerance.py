"""Tune how close the discontinuous sine fit must be before it stops teaching."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import signed_activity, sine_jump
from experiments.scalar_quality import fit
from papers import lion, results


INITIAL_TOLERANCES = (.0025, .005, .01, .02)
MAX_RMSE_INCREASE = .10
OUTPUT = lion.RESULTS / "sine-teaching-tolerance"


def measure_validation(trial, seed):
    data = sine_jump.dataset()
    training = fit(trial, data, seed)
    metrics = sine_jump.evaluate(sine_jump.load_model(seed, trial), replace(data, test=data.validation))
    metrics["rmse"] = metrics.pop("test_rmse")
    metrics["max_abs_error"] = metrics.pop("test_max_abs_error")
    expected = np.sqrt(training["validation"]["sse"] / len(data.validation))
    np.testing.assert_allclose(metrics["rmse"], expected, atol=1e-10)
    print(f"{trial.config.teaching_tolerance:g}, seed {seed}, epoch {training['phase_epochs'][0]}, "
          f"validation RMSE {metrics['rmse']:.6f}, slope error {metrics['away_from_jump_slope_rmse']:.4f}",
          flush=True)
    return dict(seed=seed, epoch=training["phase_epochs"][0], **metrics)


def evaluate_test(trial, data):
    rows = [dict(seed=seed, **sine_jump.evaluate(sine_jump.load_model(seed, trial), data))
            for seed in sine_jump.TEST_SEEDS]
    return dict(runs=rows, medians=sine_jump.summarize(rows))


def plot(baseline, selected, tolerance):
    seed = sine_jump.TEST_SEEDS[1]
    models = tuple(sine_jump.load_model(seed, trial) for trial in (baseline, selected))
    styles = (("Zero tolerance", "#546271", "--"), (f"Tolerance {tolerance:g}", "#00767b", "-"))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.8), layout="constrained",
                             gridspec_kw={"height_ratios": [1, .75]})
    axes[1, 1].sharey(axes[1, 0])
    for ax, (left, right), title in zip(
        axes[0], ((-1., 1.), (.235, .265)), ("Full curve", "Near the jump"), strict=True
    ):
        results.sine_target(ax, left, right)
        x = np.linspace(left, right, 8001, dtype=np.float32)
        for model, (label, color, linestyle) in zip(models, styles, strict=True):
            ax.plot(x, sine_jump.curve(model, x), label=label, color=color, ls=linestyle, lw=1.2)
        ax.set(title=title, xlim=(left, right), xlabel="Input", ylabel="Output")
    axes[0, 0].legend(loc="lower right", frameon=False)
    for ax, limits in zip(axes[1], ((-1., .20), (.30, 1.)), strict=True):
        x = np.linspace(*limits, 8001, dtype=np.float32)
        ax.axhline(0., color="#98a1a7", lw=.8)
        for model, (_, color, linestyle) in zip(models, styles, strict=True):
            ax.plot(x, sine_jump.curve(model, x) - sine_jump.target(x), color=color, ls=linestyle, lw=1.)
        ax.set(title="Prediction minus target", xlim=limits, xlabel="Input", ylabel="Error")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"Discontinuous sine fit · initialization seed {seed}")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    data = sine_jump.dataset()
    baseline = signed_activity.trial_for("sine")
    trials = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        def run(tolerances):
            jobs = {}
            for tolerance in tolerances:
                trial = signed_activity.trial_for("sine", teaching_tolerance=tolerance)
                jobs[tolerance] = trial, [pool.submit(measure_validation, trial, seed)
                                          for seed in sine_jump.TEST_SEEDS]
            for tolerance, (trial, futures) in jobs.items():
                rows = [future.result() for future in futures]
                medians = {key: float(np.median([row[key] for row in rows]))
                           for key in ("rmse", "away_from_jump_rmse", "away_from_jump_slope_rmse")}
                trials[tolerance] = trial, dict(runs=rows, medians=medians)
                print(f"Tolerance {tolerance:g} median validation {medians}", flush=True)

        def select():
            return min((tol for tol, (_, result) in trials.items() if result["medians"]["rmse"] <= rmse_limit),
                       key=lambda tol: trials[tol][1]["medians"]["away_from_jump_slope_rmse"])

        run((0., *INITIAL_TOLERANCES))
        rmse_limit = trials[0.][1]["medians"]["rmse"] * (1 + MAX_RMSE_INCREASE)
        for _ in range(2):
            best = select()
            values = sorted(trials)
            index = values.index(best)
            neighbors = values[max(0, index - 1):index] + values[index + 1:index + 2]
            midpoints = [(value + best) / 2 for value in neighbors]
            if index == len(values) - 1:
                midpoints.append(best * 2)
            run(midpoints)

    best = select()
    smoothest = min((tol for tol in trials if tol),
                    key=lambda tol: trials[tol][1]["medians"]["away_from_jump_slope_rmse"])
    # Include the best nonzero fit on the stated criterion even when the control wins.
    shown = best or smoothest
    selected = trials[shown][0]
    test = {f"{tol:g}": evaluate_test(trials[tol][0], data) for tol in sorted({0., shown, smoothest})}
    report = dict(
        baseline_settings=asdict(baseline), validation_rmse_limit=rmse_limit,
        selected_tolerance=best, plotted_tolerance=shown, smoothest_nonzero_tolerance=smoothest,
        validation={f"{tol:g}": entry for tol, (_, entry) in sorted(trials.items())}, test=test,
    )
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(baseline, selected, shown)
    print(json.dumps(dict(selected_tolerance=best, test=test), indent=2), flush=True)


if __name__ == "__main__":
    main()
