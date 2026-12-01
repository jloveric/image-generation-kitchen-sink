"""Train and measure the signed-activity regressors used in the paper."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json

import numpy as np

from experiments import blue_marble_shared_step, sine_jump
from hebbian_fit.data import rgb_data
from papers import lion


RULE = "lion-adaptive-agreement"
PAPER_WIDTH = .16
STEP_RULES = (RULE, "lion-running-power-cancellation", "lion-strong-accumulated-cancellation",
              "lion-steeper-cancellation")


def trial_for(task, rate=None, epochs=None, depth=None, width=None, batch=None, backend="numpy",
              *, sine_center=None, gaussian_width=PAPER_WIDTH, step_rule=RULE, teaching_tolerance=0.):
    if task == "sine":
        trial = lion.comparison_trial(sine_jump.deeper(depth or 24), RULE)
    else:
        trial = blue_marble_shared_step.trial_for(RULE, .004)
    _, starting_rate, size, budget, decay = trial.phases[0]
    config = replace(trial.config, readout="signed-activity", width=width or 2 * trial.config.width)
    if task == "sine":
        gate = {"max-abs": "gaussian", "smooth": "gaussian-smooth"}[sine_center or "max-abs"]
        config = replace(config, gate=gate)
    elif sine_center is not None:
        raise ValueError("The sine center applies only to the sine experiment")
    if gaussian_width is not None:
        if not 0 < gaussian_width < np.inf:
            raise ValueError("Gaussian width must be finite and positive")
        layer_count = depth if depth is not None else config.depth
        config = replace(config, depth=layer_count, layer_gate_widths=(gaussian_width,) * layer_count)
    elif depth is not None and depth != config.depth:
        widths = tuple(round(float(w), 3) for w in np.linspace(
            config.gate_widths[0], config.gate_widths[-1], depth
        ))
        config = replace(config, depth=depth, layer_gate_widths=widths)
    phase = (step_rule, rate or starting_rate, batch or size, epochs or budget, decay)
    config = replace(config, hidden_rule=step_rule)
    if teaching_tolerance:
        if task != "sine":
            raise ValueError("Absolute teaching tolerance applies to the continuous sine fit")
        config = replace(config, teaching_tolerance=teaching_tolerance, teaching_tolerance_measure="absolute")
    name = f"{task}-signed-activity-{config.depth}x{config.units}-{phase[1]:g}-b{phase[2]}-e{phase[3]}"
    if task == "sine" and config.gate == "gaussian":
        name += "-max-abs"
    if backend != "numpy":
        name += f"-{backend}"
    if gaussian_width is not None:
        name += f"-constant-{gaussian_width:g}"
    if step_rule != RULE:
        name += f"-{step_rule}"
    if teaching_tolerance:
        name += f"-tol-{teaching_tolerance:g}"
    return replace(trial, label=name, config=config, phases=(phase,), backend=backend)


def sine(trial):
    with ProcessPoolExecutor(max_workers=len(sine_jump.TEST_SEEDS)) as pool:
        jobs = [pool.submit(lion.measure_sine, trial, seed) for seed in sine_jump.TEST_SEEDS]
        rows, histories = zip(*(job.result() for job in jobs))
    medians = sine_jump.summarize(rows)
    row = sorted(rows, key=lambda entry: entry["test_rmse"])[len(rows) // 2]
    model = sine_jump.load_model(row["seed"], trial)
    sine_jump.render(model, row, [], label="Signed activity", filename=trial.label)
    return dict(settings=asdict(trial), medians=medians, runs=[
        dict(row, history=history) for row, history in zip(rows, histories, strict=True)
    ])


def marble(trial, until):
    result = blue_marble_shared_step.run(trial, until)
    checkpoint = trial.path(lion.MARBLE_SEED) / (
        "checkpoint.npz" if until == trial.phases[0][3] else "phase-1-progress.npz"
    )
    labels = ("Signed activity",)
    lion.render_marble_fits(rgb_data(split=False), (trial,), (result,), labels,
                            f"{trial.label}-fits", checkpoints=(checkpoint,))
    lion.render_marble_convergence((result,), labels, trial.label)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("sine", "marble"))
    parser.add_argument("--rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--width-per-output", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--backend", choices=("numpy", "mojo"), default="numpy")
    parser.add_argument("--gaussian-width", type=float, default=PAPER_WIDTH,
                        help="Use this fixed width in every layer (default: 0.16)")
    parser.add_argument("--step-rule", choices=STEP_RULES, default=RULE)
    parser.add_argument("--sine-center", choices=("max-abs", "smooth"),
                        help="Reference magnitude for Gaussian competition on the sine task (default: max-abs)")
    parser.add_argument("--until", type=int, help="Marble epoch to pause on the scheduled cosine")
    parser.add_argument("--teaching-tolerance", type=float, default=0.,
                        help="Ignore sine errors within this absolute distance in output units")
    args = parser.parse_args()
    if (args.rate is not None and not 0 < args.rate < np.inf
            or any(value is not None and value < 1 for value in
                   (args.epochs, args.depth, args.width_per_output, args.batch))):
        parser.error("Rate, epoch budget, depth, width and batch size must be positive")
    if args.until is not None and args.task != "marble":
        parser.error("--until applies to Blue Marble")
    if args.sine_center is not None and args.task != "sine":
        parser.error("--sine-center applies to the sine task")
    if args.teaching_tolerance and (args.task != "sine" or not 0 < args.teaching_tolerance < np.inf):
        parser.error("--teaching-tolerance requires a finite nonnegative tolerance on the sine task")
    trial = trial_for(args.task, args.rate, args.epochs, args.depth, args.width_per_output,
                      args.batch, args.backend, sine_center=args.sine_center,
                      gaussian_width=args.gaussian_width, step_rule=args.step_rule,
                      teaching_tolerance=args.teaching_tolerance)
    if args.task == "sine":
        result = sine(trial)
        print(f"{trial.label}: median test RMSE {result['medians']['test_rmse']:.8f}", flush=True)
    else:
        result = marble(trial, args.until or trial.phases[0][3])
        print(f"{trial.label}: summed squared RGB error {result['squared_error']:.6f}", flush=True)
    (lion.RESULTS / f"{trial.label}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
