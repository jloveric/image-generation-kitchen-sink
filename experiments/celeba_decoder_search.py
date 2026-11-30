"""Compare single-pool CelebA decoders on the fixed manuscript validation set."""

import argparse
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import celeba


DATA = Path("runs/celeba")
PAPER = Path("runs/celeba-complete-decoder-feedback/full")
CONTROL = Path("runs/celeba-single-hidden-pool/enc-0.9-dec-0.525-epochs-3")


@dataclass(frozen=True)
class Decoder:
    neurons: tuple[int, ...] = (2040,)
    width: float = .525
    keep_fraction: float = 0.

    @property
    def top_k(self):
        return [ceil(self.neurons[0] * self.keep_fraction), *([0] * (len(self.neurons) - 1))]

    def config(self, control):
        config = {
            **control, "fixed_encoder_feedback": True, "vector_hidden_width": 0,
            "vector_hidden_depth": 1, "vector_hidden_widths": [size // 6 for size in self.neurons],
            "decoder_hidden_gate_width": self.width,
        }
        if self.keep_fraction:
            config["decoder_hidden_top_k"] = self.top_k
        return config


INITIAL = (
    Decoder((3072,)),
    Decoder(width=.60),
    Decoder(keep_fraction=.75),
    Decoder(keep_fraction=.50),
    Decoder((2040, 2688)),
    Decoder((2040, 1152, 2688)),
)


def read_result(path):
    return json.loads((path / "results.json").read_text())


def save_checkpoint(path, model, metadata):
    # Uncompressed arrays reduce checkpoint time during the sweep.
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, metadata=json.dumps(metadata), **model.state())
    temporary.replace(path)


def rank(result):
    return result["selected"]["reconstruction_sse"], result["parameters"]


def train_trial(path, decoder, control, training, validation):
    config = decoder.config(control)
    print(f"{path.name} {decoder}", flush=True)
    try:
        result = read_result(path)
    except (FileNotFoundError, json.JSONDecodeError):
        args = argparse.Namespace(**config, rate=config["lr"], initialize_from=None, backend="mojo")
        with patch.object(celeba, "save_checkpoint", save_checkpoint):
            model, result, mean_image = celeba.train(training, validation, path, args)
        celeba.report(path, model, result, training, validation, mean_image=mean_image,
                      reconstruction_only=True)
    if result["config"] != config:
        raise ValueError(f"Run settings differ for {path}. Use a new output directory.")
    print(f"Selected epoch {result['selected']['epoch']}: {rank(result)[0] / len(validation):.4f}", flush=True)
    return result


def sweep(output):
    control = read_result(CONTROL)
    paper = read_result(PAPER)
    training = np.load(DATA / "full-train.npy", mmap_mode="r")
    validation = np.load(DATA / "validation.npy", mmap_mode="r")
    assert len(training) == control["config"]["images"] == 162770
    assert len(validation) == control["config"]["validation_images"] == paper["config"]["validation_images"] == 512

    decoders = [*INITIAL]
    results = []

    def run_trial(decoder):
        path = output / f"trial-{len(results) + 1:02d}"
        results.append(train_trial(path, decoder, control["config"], training, validation))

    for decoder in INITIAL:
        run_trial(decoder)
    architecture = min((0, 4, 5), key=lambda index: rank(results[index]))
    competition = min((1, 2, 3), key=lambda index: rank(results[index]))
    gate = decoders[competition]
    decoders.append(Decoder(decoders[architecture].neurons, gate.width, gate.keep_fraction))
    run_trial(decoders[-1])
    choices = [(Decoder(), control), *zip(decoders, results, strict=True)]
    winner, _ = min(choices, key=lambda item: rank(item[1]))
    if winner.keep_fraction:
        refinement = Decoder(winner.neurons, winner.width, .625)
    else:
        refinement = Decoder(winner.neurons, .45 if winner.width == .525 else .5625)
    decoders.append(refinement)
    run_trial(refinement)
    order = sorted(range(len(results)), key=lambda index: rank(results[index]))
    for index in order:
        print(f"Trial {index + 1}: {rank(results[index])[0] / len(validation):.4f}")
    print(f"Paper: {rank(paper)[0] / len(validation):.4f}", flush=True)


def finalize(output, trial_count):
    # Select on validation before opening the official test split.
    from PIL import Image, ImageDraw, ImageFont

    from experiments.celeba_diversity import model_for
    from experiments.celeba_prior import fit_components
    from hebbian_fit.autoencoder import Generator, SIZE, export_generator

    paths = [output / f"trial-{index:02d}" for index in range(1, trial_count + 1)]
    path, result = min(((path, read_result(path)) for path in paths), key=lambda item: rank(item[1]))
    model = model_for(result["config"], path, backend="mojo")
    if celeba.load_checkpoint(path / "selected.npz", model) != result["selected"]:
        raise ValueError(f"Selected checkpoint metadata differs from {path / 'results.json'}")
    validation = np.load(DATA / "validation.npy", mmap_mode="r")
    center = model.input_center.reshape(-1, 3)
    score = celeba.evaluate(model, validation, center, shuffle=False)["reconstruction_sse"]
    np.testing.assert_allclose(score, rank(result)[0], rtol=5e-4)

    test = np.load(DATA / "test.npy", mmap_mode="r")
    training = np.load(DATA / "full-train.npy", mmap_mode="r")
    test_error = celeba.evaluate(model, test, center, shuffle=False)["reconstruction_sse"] / len(test)
    print(f"Winner {path.name} with mean test error {test_error:.4f}", flush=True)
    codes = celeba.encode(model, training).astype(np.float64)
    mixture = fit_components(codes, components=16, local_scale=.85, local_rank=64)
    sampler = path / "sampler.npz"
    export_generator(sampler, model.decoder, codes, model.coordinate_scale, model.decoder_hidden,
                     skip=model.decoder_skip, mixture=mixture)

    samplers = (
        ("Paper, three pools", PAPER / "decoder-mixture-selected.npz"),
        ("Previous one-pool run", CONTROL / "sampler.npz"),
        (f"Decoder search, {path.name.replace('-', ' ')}", sampler),
    )
    margin, gutter, header = 8, 12, 30
    panel = 4 * SIZE
    sheet = Image.new("RGB", (2 * margin + 3 * panel + 2 * gutter, header + panel + margin), "#fafafa")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    for index, (label, source) in enumerate(samplers):
        generator = Generator(source)
        offset = margin + index * (panel + gutter)
        draw.text((offset, 7), label, font=font, fill="#17242e")
        for seed in range(16):
            image = Image.fromarray(generator.generate(seed))
            sheet.paste(image, (offset + seed % 4 * SIZE, header + seed // 4 * SIZE))
    sheet.save(output / "generated-comparison.png")
    (output / "winner.json").write_text(json.dumps(dict(trial=path.name, test_error=test_error,
                                                      validation_error=score / len(validation)), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/celeba-decoder-search"))
    parser.add_argument("--finalize", type=int, metavar="TRIALS",
                        help="Evaluate and sample the validation winner after this many completed trials")
    args = parser.parse_args()
    if args.finalize is None:
        sweep(args.output)
    elif args.finalize < 1:
        parser.error("The number of completed trials must be positive")
    else:
        finalize(args.output, args.finalize)


if __name__ == "__main__":
    main()
