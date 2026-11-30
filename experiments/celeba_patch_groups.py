"""Fixed spatial teaching groups for the CelebA patch experiment."""

import numpy as np

from hebbian_fit.autoencoder import SIZE


def patch_groups(layer, seed):
    """Return one balanced pair of patches per neuron, in flattened RGB order."""
    side = 2 if layer == "decoder" else 4
    across = SIZE // side
    pixels = np.arange(SIZE * SIZE * 3).reshape(SIZE, SIZE, 3)
    patches = pixels.reshape(across, side, across, side, 3).transpose(0, 2, 1, 3, 4)
    if layer == "decoder":
        tiles = patches.transpose(4, 0, 1, 2, 3).reshape(3, across**2, side**2)
    elif layer == "bottleneck":
        tiles = patches.reshape(1, across**2, side**2 * 3)
    else:
        raise ValueError(f"Unknown patch feedback layer {layer!r}")

    rng = np.random.default_rng(seed)
    groups = []
    for channel in tiles:
        ring = rng.permutation(channel, axis=0)
        # The two offsets produce distinct partners with two uses of every patch.
        pairs = np.concatenate((ring.reshape(-1, 2, ring.shape[-1]),
                                np.roll(ring, -1, axis=0).reshape(-1, 2, ring.shape[-1])))
        swap = rng.integers(2, size=len(pairs)).astype(bool)
        pairs[swap] = pairs[swap, ::-1]
        groups.append(pairs.reshape(len(pairs), -1))
    indices = rng.permutation(np.concatenate(groups), axis=0)
    votes = indices.shape[1] // 2
    polarity = np.repeat(np.array([1, -1], dtype=np.float32), votes)
    return indices, polarity


def set_patch_feedback(model, layers):
    """Replace only the requested teaching projections."""
    if not layers:
        return
    if len(set(layers)) != len(layers) or set(layers) - {"decoder", "bottleneck"}:
        raise ValueError("Choose decoder, bottleneck, or both once each for patch feedback")
    if model.decoder_kind != "vector" or not model.independent_hidden_votes:
        raise ValueError("Patch feedback requires independent votes and a vector decoder")
    if "bottleneck" in layers:
        model.encoder_projections[-1] = patch_projection(
            "bottleneck", 0, model.encoder_projections[-1])
    if "decoder" in layers:
        if len(model.decoder_projections) != 1:
            raise ValueError("Decoder patch feedback requires a single decoder hidden layer")
        model.decoder_projections[0] = patch_projection(
            "decoder", 2, model.decoder_projections[0])


def patch_projection(layer, seed, original):
    old_groups, pair_index = original
    groups = patch_groups(layer, seed)
    if old_groups is None or pair_index is not None or old_groups[0].shape != groups[0].shape:
        raise ValueError(
            "Patch feedback requires 256 bottleneck neurons with 96 votes each or "
            "3,072 decoder hidden neurons with eight votes each in the requested layer"
        )
    return groups, None
