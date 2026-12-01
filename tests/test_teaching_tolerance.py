from dataclasses import replace
import os
import unittest

import numpy as np

from hebbian_fit.autoencoder import Autoencoder
from hebbian_fit.gpu import MojoModel
from hebbian_fit.model import ModelConfig, NumpyModel


class TeachingToleranceTest(unittest.TestCase):
    def test_absolute_tolerance_on_signed_activity(self):
        config = ModelConfig(width=2, depth=2, gate="none", competition="layer",
                             readout="signed-activity", readout_layers="all",
                             hidden_rule="lion-adaptive-agreement",
                             teaching_tolerance=.03125, teaching_tolerance_measure="absolute")
        backends = [NumpyModel]
        if os.environ.get("HEBBIAN_TEST_GPU") == "1":
            backends.append(MojoModel)
        x = np.ones((2, 1), dtype=np.float32)
        for model_type in backends:
            with self.subTest(backend=model_type.__name__):
                model = model_type(config, seed=7)
                initial = model.state()
                for layer in range(config.depth):
                    initial[f"weight_{layer}"].fill(0)
                    initial[f"weight_{layer}"][-1].fill(.25)
                    initial[f"history_{layer}"].fill(.1)
                model.load(initial)
                prediction = model.predict_values(x)
                edge = np.array([[.03125], [-.03125]], dtype=np.float32)
                signs = model.step(x, prediction + edge, .00075, return_signs=True)
                np.testing.assert_array_equal(signs, 0)
                for name, value in model.state().items():
                    np.testing.assert_array_equal(value, initial[name], err_msg=name)
                target = prediction + 2 * edge
                signs = model.step(x, target, .00075, return_signs=True)
                np.testing.assert_array_equal(signs, [[1], [-1]])

    def test_quantized_teaching_signs_and_updates(self):
        config = ModelConfig(inputs=2, outputs=6, width=1, depth=1, gate="none",
                             competition="output", readout="magnitude",
                             output_bound=1, output_levels=256, hidden_rule="lion")
        x = np.ones((1, 2), dtype=np.float32)
        target = np.array([[4, 4, 50, 128, 204, 200]], dtype=np.float32)
        predicted = np.array([2, 7, 51, 126, 209, 206], dtype=np.float32)
        y = target / np.float32(127.5) - 1
        backends = [NumpyModel]
        if os.environ.get("HEBBIAN_TEST_GPU") == "1":
            backends.append(MojoModel)
        for model_type in backends:
            for measure, tolerance, signs in (
                ("range", 0., [1, -1, -1, 1, -1, -1]),
                ("range", .02, [0, 0, 0, 0, 0, -1]),
                ("target", .025, [1, -1, 0, 0, 0, -1]),
            ):
                with self.subTest(backend=model_type.__name__, measure=measure, tolerance=tolerance):
                    model = model_type(replace(config, teaching_tolerance=tolerance,
                                               teaching_tolerance_measure=measure), seed=7)
                    initial = model.state()
                    initial["weight_0"].fill(0)
                    initial["weight_0"][-1] = predicted / np.float32(255)
                    initial["history_0"].fill(.1)
                    model.load(initial)
                    teaching = model.step(x, y, .0008, return_signs=True)
                    np.testing.assert_array_equal(teaching, [signs])
                    updated = model.state()
                    for col, sign in enumerate(signs):
                        for key, value in initial.items():
                            equal = np.array_equal(value[:, col], updated[key][:, col])
                            self.assertEqual(equal, sign == 0, (key, col))

    def test_no_layer_updates_when_every_channel_is_close(self):
        backends = ["numpy"]
        if os.environ.get("HEBBIAN_TEST_GPU") == "1":
            backends.append("mojo")
        for backend in backends:
            with self.subTest(backend=backend):
                model = Autoencoder(
                    7, backend, inputs=12, encoder_width=12, latent_width=8, images_per_batch=2,
                    decoder_kind="vector", vector_hidden_width=4, single_output_neuron=True,
                    projected_encoder_votes=True, projected_decoder_votes=True,
                    independent_hidden_votes=True, vote_step_power=1., vote_step_normalization=.125,
                    teaching_tolerance=.01, rule="lion",
                )
                images = np.random.default_rng(23).normal(size=(2, 12)).astype(np.float32)
                outputs = model.decode(model.encode(images))
                targets = np.where(outputs < 0, outputs + np.float32(2 / 255), outputs - np.float32(2 / 255))
                previous = model.state()
                model.step(images, None, targets, .0008)
                for key, current in model.state().items():
                    np.testing.assert_array_equal(current, previous[key], err_msg=key)
