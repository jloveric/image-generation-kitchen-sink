"""Compare fixed patch feedback with the saved single-pool manuscript run."""

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from experiments import celeba
from experiments.celeba_decoder_search import DATA, read_result, save_checkpoint
from experiments.celeba_diversity import model_for
from experiments.celeba_prior import fit_components
from hebbian_fit.autoencoder import Generator, SIZE, export_generator

BASELINE = Path("runs/celeba-decoder-search/trial-07")
VARIANTS = {
    "decoder": ["decoder"],
    "bottleneck": ["bottleneck"],
    "both": ["bottleneck", "decoder"],
}
LABELS = ("Saved baseline", "Decoder 2×2", "Bottleneck 4×4", "Both layers")


def assert_same_projection(actual, expected):
    for left, right in zip(actual[0], expected[0], strict=True):
        np.testing.assert_array_equal(left, right)
    assert actual[1] is expected[1] is None


def initial_checks(config, validation):
    images = celeba.scale(validation[:128]).reshape(128, -1)
    baseline = model_for(config, BASELINE, backend="mojo")
    baseline_codes = baseline.encode(images)
    baseline_predictions = baseline.decode(baseline_codes)
    baseline_projections = (baseline.encoder_projections, baseline.decoder_projections[0])
    del baseline
    gc.collect()
    replacement_projections = {}
    for layers in VARIANTS.values():
        model = model_for(dict(config, patch_feedback=layers), BASELINE, backend="mojo")
        codes = model.encode(images)
        np.testing.assert_array_equal(codes, baseline_codes)
        np.testing.assert_array_equal(model.decode(codes), baseline_predictions)
        encoder, decoder = baseline_projections
        for actual, expected in zip(model.encoder_projections[:-1], encoder[:-1], strict=True):
            assert_same_projection(actual, expected)
        for layer, actual, expected in (
            ("bottleneck", model.encoder_projections[-1], encoder[-1]),
            ("decoder", model.decoder_projections[0], decoder),
        ):
            if layer in layers:
                assert not np.array_equal(actual[0][0], expected[0][0])
                if layer in replacement_projections:
                    assert_same_projection(actual, replacement_projections[layer])
                replacement_projections[layer] = actual
            else:
                assert_same_projection(actual, expected)
        del model
        gc.collect()
    print("Identical initial codes and predictions. Only the requested projections changed.", flush=True)


def run_trial(path, config, training, validation, initial):
    if (path / "results.json").exists():
        result = read_result(path)
    else:
        args = argparse.Namespace(**config, rate=config["lr"], initialize_from=None, backend="mojo")
        with patch.object(celeba, "save_checkpoint", save_checkpoint):
            model, result, mean = celeba.train(training, validation, path, args)
        celeba.report(path, model, result, training, validation, mean_image=mean, reconstruction_only=True)
    if result["config"] != config:
        raise ValueError(f"Checkpoint settings differ for {path}. Use a new output directory.")
    np.testing.assert_allclose(result["curve"][0]["reconstruction_sse"], initial, rtol=1e-6)
    return result


def validation_curve(output, results):
    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    initial_error = results[0]["curve"][0]["reconstruction_sse"] / 512
    for label, result in zip(LABELS, results, strict=True):
        rows = result["curve"][1:]
        ax.plot([row["epoch"] for row in rows],
                [row["reconstruction_sse"] / 512 for row in rows], "o-", label=label)
    ax.set(xlabel="Epoch", ylabel="Mean summed squared RGB error per image",
           title=f"All four runs started at {initial_error:,.2f} before training")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.savefig(output / "validation.png", dpi=160)
    plt.close(fig)


def generation_grid(output, samplers):
    margin, gutter, header = 8, 12, 25
    panel = 4 * SIZE
    sheet = Image.new("RGB", (2 * margin + 4 * panel + 3 * gutter, header + panel + margin), "#fafafa")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    for index, (label, sampler) in enumerate(zip(LABELS, samplers, strict=True)):
        generator = Generator(sampler)
        offset = margin + index * (panel + gutter)
        draw.text((offset, 4), label, font=font, fill="#17242e")
        for seed in range(16):
            image = Image.fromarray(generator.generate(seed))
            sheet.paste(image, (offset + seed % 4 * SIZE, header + seed // 4 * SIZE))
    sheet.save(output / "generated.png")


def finalize(output, training, validation, baseline, results):
    def score(result):
        return result["selected"]["reconstruction_sse"] / len(validation)

    winner = min(results, key=lambda name: score(results[name]))
    samplers = [BASELINE / "sampler.npz"]
    for name, result in results.items():
        path = output / name
        model = model_for(result["config"], path, backend="mojo")
        if celeba.load_checkpoint(path / "selected.npz", model) != result["selected"]:
            raise ValueError(f"Checkpoint metadata differs for {name}")
        center = model.input_center.reshape(-1, 3)
        measured = celeba.evaluate(model, validation, center, shuffle=False)
        np.testing.assert_allclose(measured["reconstruction_sse"] / len(validation), score(result), rtol=1e-6)
        if name == winner:
            test = np.load(DATA / "test.npy", mmap_mode="r")
            assert len(test) == 19962
            test_error = celeba.evaluate(model, test, center, shuffle=False)["reconstruction_sse"] / len(test)
            print(f"{name} official test mean error {test_error:.6f}", flush=True)
        sampler = path / "sampler.npz"
        codes = celeba.encode(model, training).astype(np.float64)
        mixture = fit_components(codes, components=16, local_scale=.85, local_rank=64)
        export_generator(sampler, model.decoder, codes, model.coordinate_scale,
                         model.decoder_hidden, skip=model.decoder_skip, mixture=mixture)
        samplers.append(sampler)
        del model, codes
        gc.collect()
    generation_grid(output, samplers)
    validation_curve(output, [baseline, *results.values()])
    summary = {
        "reference_validation_error": score(baseline),
        "runs": {
            name: {"epoch": result["selected"]["epoch"], "validation_error": score(result),
                   "difference": score(result) - score(baseline)}
            for name, result in results.items()
        },
        "best_patch_run": winner,
        "test_error": test_error,
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/celeba-patch-feedback"))
    args = parser.parse_args()
    baseline = read_result(BASELINE)
    config = baseline["config"]
    training = np.load(DATA / "full-train.npy", mmap_mode="r")
    validation = np.load(DATA / "validation.npy", mmap_mode="r")
    assert len(training) == config["images"] == 162770
    assert len(validation) == config["validation_images"] == 512
    initial_checks(config, validation)
    initial = baseline["curve"][0]["reconstruction_sse"]
    results = {}
    for name, layers in VARIANTS.items():
        print(f"Training {name} patch feedback", flush=True)
        result = run_trial(args.output / name, dict(config, patch_feedback=layers), training, validation, initial)
        results[name] = result
        print(f"{name} best epoch {result['selected']['epoch']} with mean validation error "
              f"{result['selected']['reconstruction_sse'] / len(validation):.6f}", flush=True)
    finalize(args.output, training, validation, baseline, results)


if __name__ == "__main__":
    main()
