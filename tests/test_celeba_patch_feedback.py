from pathlib import Path
import unittest

import numpy as np

from experiments.celeba_diversity import model_for
from experiments.celeba_patch_groups import patch_groups
from hebbian_fit.autoencoder import SIZE, projected_votes


class PatchFeedbackTest(unittest.TestCase):
    def test_patches_and_teaching_votes(self):
        for layer, seed, side, width, votes in (
            ("decoder", 2, 2, 3072, 8),
            ("bottleneck", 0, 4, 256, 96),
        ):
            with self.subTest(layer=layer):
                groups, polarity = patch_groups(layer, seed)
                self.assertEqual(groups.shape, (width, votes))
                np.testing.assert_array_equal(polarity, [1] * (votes // 2) + [-1] * (votes // 2))
                np.testing.assert_array_equal(np.bincount(groups.ravel(), minlength=SIZE**2 * 3), 2)

                pairs = groups.reshape(width, 2, votes // 2)
                y, x, color = np.unravel_index(pairs, (SIZE, SIZE, 3))
                tile = (y // side) * (SIZE // side) + x // side
                if layer == "decoder":
                    np.testing.assert_array_equal(color.min(axis=(1, 2)), color.max(axis=(1, 2)))
                    tile = 3 * tile + color
                np.testing.assert_array_equal(tile.min(axis=-1), tile.max(axis=-1))
                self.assertTrue(np.all(np.diff(np.sort(pairs, axis=-1), axis=-1) > 0))
                unordered_pairs = np.sort(tile[:, :, 0], axis=1)
                self.assertTrue(np.all(unordered_pairs[:, 0] < unordered_pairs[:, 1]))
                self.assertEqual(len(np.unique(unordered_pairs, axis=0)), width)
                np.testing.assert_array_equal(np.bincount(unordered_pairs.ravel(), minlength=width), 2)

                teaching = np.zeros((3, SIZE**2 * 3), dtype=np.float32)
                teaching[:2, groups[0]] = [polarity, -polarity]
                teaching[2, groups[0]] = 1
                totals, counts = projected_votes(teaching, (groups, polarity), None)
                np.testing.assert_array_equal(totals[:, 0], [votes, -votes, 0])
                np.testing.assert_array_equal(counts[:, 0], votes)

    def test_model_loader_recreates_patch_assignments(self):
        config = dict(
            seed=7, rule="lion", encoder_width=12, latent_width=256, vector_hidden_widths=[512],
            projected_encoder_votes=True, projected_decoder_votes=True, single_output_neuron=True,
            independent_hidden_votes=True, complete_decoder_feedback=True,
            patch_feedback=["bottleneck", "decoder"],
        )
        model = model_for(config, Path("."))
        for actual, layer, seed in (
            (model.encoder_projections[-1], "bottleneck", 0),
            (model.decoder_projections[0], "decoder", 2),
        ):
            for left, right in zip(actual[0], patch_groups(layer, seed), strict=True):
                np.testing.assert_array_equal(left, right)
            self.assertIsNone(actual[1])
