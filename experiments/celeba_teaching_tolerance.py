"""Compare teaching tolerances using the manuscript's CelebA architecture and split."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments import celeba
from experiments.celeba_decoder_search import DATA, read_result
from experiments.celeba_diversity import model_for
from experiments.celeba_patch_feedback import BASELINE, run_trial
from experiments.celeba_prior import fit_components
from hebbian_fit.autoencoder import Generator, SIZE, export_generator, rgb_bytes

INITIAL = (("range", 2.), ("range", 4.), ("range", 1.),
           ("target", 4.), ("target", 8.), ("target", 2.))
BASELINE_LABEL = "Manuscript"


def validation_score(result):
    return result["selected"]["reconstruction_sse"] / result["config"]["validation_images"]


def plot_scores(output, baseline, trials):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, measure, title in zip(axes, ("range", "target"), ("Full intensity range", "Target with a 25% floor")):
        scores = [(0., validation_score(baseline))]
        scores.extend((pct, validation_score(result))
                      for (mode, pct), (_, result) in sorted(trials.items()) if mode == measure)
        percentages, errors = zip(*scores)
        ax.plot(percentages, errors, "o-", color="#00767b")
        best, error = min(scores, key=lambda pair: pair[1])
        ax.annotate(f"{best:g}% · {error:.2f}", (best, error), xytext=(-4, 14),
                    textcoords="offset points", ha="right")
        ax.set(title=title, xlabel="Tolerance (%)")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean summed squared RGB error per image")
    fig.savefig(output / "validation.png", dpi=160)
    plt.close(fig)


def generated_grid(output, winner, label):
    margin, gap, header = 8, 12, 26
    panel = 4 * SIZE
    sheet = Image.new("RGB", (2 * margin + 2 * panel + gap, header + panel + margin), "#fafafa")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    for col, (name, path) in enumerate(((BASELINE_LABEL, BASELINE), (label, winner))):
        generator = Generator(path / "sampler.npz")
        left = margin + col * (panel + gap)
        draw.text((left, 6), name, fill="#17242e", font=font)
        for seed in range(16):
            image = Image.fromarray(generator.generate(seed))
            sheet.paste(image, (left + (seed % 4) * SIZE, header + (seed // 4) * SIZE))
    sheet.save(output / "generated.png")


def finalize(output, baseline, trials, training, validation):
    (measure, pct), (path, winner) = min(trials.items(), key=lambda item: validation_score(item[1][1]))
    expected = validation_score(winner)
    model = model_for(winner["config"], path, backend="mojo")
    if celeba.load_checkpoint(path / "selected.npz", model) != winner["selected"]:
        raise ValueError("Winning checkpoint metadata differs from its validation record")
    center = model.input_center.reshape(-1, 3)
    predictions = model.decode(celeba.encode(model, validation))
    observed = celeba.rgb_sse(predictions, celeba.scale(validation)) / len(validation)
    np.testing.assert_allclose(observed, expected, rtol=1e-6)
    target_codes = validation.astype(np.int16)
    residual = np.abs(rgb_bytes(predictions).astype(np.int16) - target_codes)
    scale = 255 if measure == "range" else np.maximum(target_codes, 255 * .25)
    in_tolerance = (residual != 0) & (residual <= pct / 100 * scale)
    fraction = np.count_nonzero(in_tolerance) / np.count_nonzero(residual)

    test = np.load(DATA / "test.npy", mmap_mode="r")
    assert len(test) == 19962
    test_error = celeba.evaluate(model, test, center, shuffle=False)["reconstruction_sse"] / len(test)
    codes = celeba.encode(model, training).astype(np.float64)
    mixture = fit_components(codes, components=16, local_scale=.85, local_rank=64)
    export_generator(path / "sampler.npz", model.decoder, codes, model.coordinate_scale,
                     model.decoder_hidden, skip=model.decoder_skip, mixture=mixture)
    generated_grid(output, path, f"{pct:g}% of {measure}")
    plot_scores(output, baseline, trials)

    summary = {
        "baseline_validation_error": validation_score(baseline),
        "winner": path.name,
        "validation_error": expected,
        "test_error": test_error,
        "fraction_nonzero_validation_channel_errors_within_tolerance": fraction,
        "trials": [
            {"name": path.name, "measure": mode, "percent": pct, "epoch": result["selected"]["epoch"],
             "validation_error": validation_score(result)}
            for (mode, pct), (path, result) in trials.items()
        ],
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/celeba-teaching-tolerance"))
    parser.add_argument("--screen-only", action="store_true", help="Run only the first six settings")
    args = parser.parse_args()
    baseline = read_result(BASELINE)
    training = np.load(DATA / "full-train.npy", mmap_mode="r")
    validation = np.load(DATA / "validation.npy", mmap_mode="r")
    assert len(training) == baseline["config"]["images"] == 162770
    assert len(validation) == baseline["config"]["validation_images"] == 512
    trials = {}

    def run(measure, pct):
        path = args.output / f"{measure}-{pct:g}pct"
        config = dict(baseline["config"], teaching_tolerance=pct / 100, teaching_tolerance_measure=measure)
        print(f"Training with {pct:g}% of {measure}", flush=True)
        initial = baseline["curve"][0]["reconstruction_sse"]
        result = run_trial(path, config, training, validation, initial)
        trials[measure, pct] = path, result
        print(f"{path.name} selected epoch {result['selected']['epoch']}, "
              f"validation {validation_score(result):.6f}", flush=True)

    for measure, pct in INITIAL:
        run(measure, pct)
    if args.screen_only:
        return

    for measure, resolution in (("range", 2.), ("target", 4.)):
        # Find two tested neighbors around the best result, then narrow the wider side.
        # Zero tolerance is the already-trained manuscript model.
        for _ in range(7):
            scores = {0.: validation_score(baseline)}
            scores.update((pct, validation_score(result))
                          for (mode, pct), (_, result) in trials.items() if mode == measure)
            percentages = sorted(scores)
            best = min(percentages, key=scores.get)
            index = percentages.index(best)
            if best == 0.:
                break
            if index == len(percentages) - 1:
                if best >= 48.:
                    break
                next_pct = min(48., best * 1.5)
            else:
                left, right = percentages[index - 1], percentages[index + 1]
                if right - left <= resolution:
                    break
                edge = right if right - best >= best - left else left
                next_pct = (best + edge) / 2
            run(measure, next_pct)

    finalize(args.output, baseline, trials, training, validation)


if __name__ == "__main__":
    main()
