"""Draw the network and training diagrams in the manuscript."""
from pathlib import Path
from math import exp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
INK, WIRE, TEAL, GOLD = "#223444", "#81919a", "#006e74", "#98531d"
COOL, WARM, LIGHT = "#e2f3f0", "#f9e9d9", "#f0f4f6"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def label(ax, x, y, s, size=11, color=INK, weight="normal", **kwargs):
    ax.text(x, y, s, fontsize=size, color=color, ha="center", va="center",
            fontweight=weight, **kwargs)


def wire(ax, points, color=WIRE, width=1.3, style="-"):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=width, ls=style, zorder=0, solid_capstyle="round")


def arrow(ax, a, b, color=INK, style="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.4,
                                 linestyle=style, color=color, shrinkA=0, shrinkB=0))


def box(ax, x, y, w, h, title, sub=None, color=INK, fill=LIGHT, size=12):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                ec=color, fc=fill, lw=1.1))
    label(ax, x, y + (.12 if sub else 0), title, size, color, "bold")
    if sub:
        label(ax, x, y-.14, sub, 10, color)


def population(ax):
    ys = [1.82, 2.25, 2.68, 3.11]
    for y in ys:
        wire(ax, [(.81, 2.46), (2.03, y)])
        for z in ys:
            wire(ax, [(2.03, y), (4.31, z)], width=.85)
    for x in (2.03, 4.31):
        for y in ys:
            ax.add_patch(Circle((x, y), .163, ec=TEAL, fc=COOL, lw=1.15))
            label(ax, x, y-.003, "$h$", 12, TEAL)
    ax.add_patch(Circle((.81, 2.46), .18, ec=INK, fc="white", lw=1.1))
    label(ax, .81, 2.46, "$x$", 13)


def regressor():
    fig, ax = canvas(9.45, 3.9)
    for x, title in ((.81, "Input"), (2.03, "Layer 1"), (4.31, "Layer 2")):
        label(ax, x, 3.6, title, 13, weight="bold")
    for x in (2.03, 4.31):
        ax.add_patch(FancyBboxPatch((x-.36, 1.58), .72, 1.76,
                                    boxstyle="round,pad=0,rounding_size=.12", zorder=-2,
                                    fc="#f7f9fa", ec="#c5cfd3", lw=.95))
    population(ax)
    for x, i in ((2.03, 1), (4.31, 2)):
        arrow(ax, (x, 1.59), (x, 1.35), TEAL)
        box(ax, x, 1.11, 1.88, .46, rf"$r_{i}=\sum_j h_j$", color=TEAL, fill=COOL)
        wire(ax, [(x, .88), (x, .46), (5.71, .46)], TEAL)
    arrow(ax, (5.71, .46), (5.71, .76), TEAL)
    box(ax, 6.37, 1.11, 1.92, .70, "Prediction", r"$\hat y=(r_1+r_2)/2$", TEAL, COOL)
    arrow(ax, (6.37, 1.46), (6.37, 2.12))
    box(ax, 6.93, 2.49, 2.90, .70, "Compare with target", r"$e=\mathrm{sign}(y-\hat y)$")
    arrow(ax, (7.59, 3.12), (7.59, 2.84))
    label(ax, 7.59, 3.38, "Training target  $y$", 12)
    wire(ax, [(5.67, 2.84), (5.67, 3.45), (2.32, 3.45)], GOLD, style="--")
    for x in (2.32, 4.60):
        arrow(ax, (x, 3.45), (x, 3.30), GOLD)
    label(ax, 5.81, 3.69, r"Error sign $e$", 11, GOLD)
    fig.savefig(OUT / "class-network.pdf")
    plt.close(fig)


def pooling():
    activities = [-1.0, .75, .50, .25]
    cutoff = sorted(map(abs, activities), reverse=True)[1]
    hard = [z if abs(z) >= cutoff else 0 for z in activities]
    maximum = max(map(abs, activities))
    width = .5
    gaussian = [z * exp(-.5 * ((maximum - abs(z)) / (maximum * width)) ** 2)
                for z in activities]
    panels = [
        ("Before competition", activities, "Neuron", 2),
        ("Hard top-2", hard, f"Signed sum = {sum(hard):+.2f}", 2),
        ("Gaussian, $\\tau=0.5$", gaussian, f"Signed sum ≈ {sum(gaussian):+.3f}", 3),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.3), sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.83, bottom=.24, wspace=.16)
    for ax, (title, values, footer, decimals) in zip(axes, panels, strict=True):
        ax.axhline(0, color=WIRE, lw=.9)
        for neuron, value in enumerate(values, start=1):
            ax.bar(neuron, value, width=.56, color=TEAL if value > 0 else GOLD)
            above = value >= 0
            ax.text(neuron, value + (.045 if above else -.045), f"{value:+.{decimals}f}" if value else "0",
                    ha="center", va="bottom" if above else "top", fontsize=10, color=INK)
        ax.set(title=title, xticks=range(1, 5), xlabel=footer, ylim=(-1.32, 1.08),
               xlim=(.42, 4.58), yticks=[-1, 0, 1])
        ax.spines[["top", "left", "right", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Signed activity")
    fig.savefig(OUT / "pooling.pdf")
    plt.close(fig)


def neuron_connection():
    fig, ax = canvas(8.4, 1.9)
    y = .87
    ax.add_patch(FancyBboxPatch((2.45, .28), 4.17, 1.48,
                                boxstyle="round,pad=0,rounding_size=.12",
                                ec=WIRE, fc="white", lw=1.0, zorder=-2))
    label(ax, 4.54, 1.52, r"Hidden neuron $j$", 12, weight="bold")

    label(ax, .82, 1.17, r"Input $i$", 12, TEAL)
    label(ax, .82, y, r"$u_i=1$", 17, TEAL)
    arrow(ax, (1.40, y), (2.87, y), TEAL)
    label(ax, 2.02, 1.11, r"$w_{ij}$", 14, TEAL)
    ax.add_patch(Circle((3.10, y), .22, ec=INK, fc=LIGHT, lw=1.1))
    label(ax, 3.10, y, r"$\sum$", 14)
    label(ax, 1.46, .24, "Other weighted inputs + bias", 10)
    arrow(ax, (2.38, .39), (2.90, .77), WIRE)

    arrow(ax, (3.32, y), (4.57, y))
    label(ax, 3.94, 1.10, r"$z_j$", 14)
    box(ax, 5.45, y, 1.76, .50, "Pool competition", size=11)
    arrow(ax, (6.33, y), (7.04, y), TEAL)
    label(ax, 7.68, 1.17, "Output activity", 12, TEAL)
    label(ax, 7.68, y, r"$h_j=-2$", 17, TEAL)
    fig.savefig(OUT / "neuron-connection.pdf")
    plt.close(fig)


def implicit_image():
    fig, ax = canvas(11.2, 5.27)
    ax.set_ylim(-.52, 4.75)
    inputs = ((.62, 2.84), (.62, 2.14))
    layers = ((2.18, 1), (4.06, 2), (6.44, 12))
    pools = (("R", 3.25, "#f8e9e6"), ("G", 2.49, "#e4f1e8"),
             ("B", 1.73, "#e7eff8"))
    heights = [center for _, center, _ in pools]
    label(ax, .62, 3.89, "Position", 12, weight="bold")
    for (x, y), name in zip(inputs, ("$x$", "$y$"), strict=True):
        for height in heights:
            wire(ax, [(x, y), (layers[0][0], height)], width=.65)
        ax.add_patch(Circle((x, y), .18, ec=INK, fc="white"))
        label(ax, x, y, name, 13)
    for source in heights:
        for dest in heights:
            wire(ax, [(layers[0][0], source), (layers[1][0], dest)], width=.55)
    for x, depth in layers:
        label(ax, x, 3.89, f"Layer {depth}", 12, weight="bold")
        ax.add_patch(FancyBboxPatch((x-.43, 1.28), .86, 2.42,
                                    boxstyle="round,pad=0,rounding_size=.11",
                                    ec=WIRE, fc=LIGHT, lw=.8, zorder=.8))
        for color, y, fill in pools:
            ax.add_patch(FancyBboxPatch((x-.35, y-.34), .70, .68,
                                        boxstyle="round,pad=0,rounding_size=.09",
                                        ec=WIRE, fc=fill, lw=.7))
            label(ax, x, y, color, 12, weight="bold")
        arrow(ax, (x, 1.27), (x, 1.05), TEAL)
        box(ax, x, .81, 1.10, .46, rf"$\mathbf{{r}}_{{{depth}}}$", color=TEAL, fill=COOL)
        wire(ax, [(x, .58), (x, .28)], TEAL)
    label(ax, 5.25, 2.92, "Layers 3–11", 11)
    arrow(ax, (4.47, 2.49), (4.92, 2.49))
    label(ax, 5.25, 2.53, "⋯", 22)
    arrow(ax, (5.56, 2.49), (6.04, 2.49))
    label(ax, 5.25, .82, "⋯", 18, TEAL)

    wire(ax, [(2.18, .28), (9.10, .28)], TEAL)
    arrow(ax, (9.10, .28), (9.10, .54), TEAL)
    box(ax, 9.10, 1.06, 3.62, 1.00, "Predicted RGB at $(x,y)$",
        "Mean of all 12 RGB estimates", TEAL, COOL, 13)
    label(ax, 9.10, .73, "Clip to [−1, 1] and round to 256 levels", 10, TEAL)
    arrow(ax, (9.10, 1.57), (9.10, 2.47))
    box(ax, 9.10, 2.91, 3.62, .86, "Compare each color",
        r"$e_c=\mathrm{sign}(\mathrm{target}_c-\mathrm{prediction}_c)$")
    label(ax, 10.00, 3.91, "Target RGB", 12, weight="bold")
    arrow(ax, (10.00, 3.70), (10.00, 3.35))
    wire(ax, [(8.17, 3.35), (8.17, 4.25), (2.18, 4.25)], GOLD, style="--")
    for x, _ in layers:
        arrow(ax, (x, 4.25), (x, 4.02), GOLD, "--")
    label(ax, 5.14, 4.52, r"At each layer: $e_R$ to red, $e_G$ to green, $e_B$ to blue", 12, GOLD)
    label(ax, 2.82, -.19, "Each color pool has 144 neurons.", 11)
    label(ax, 8.26, -.19, r"Each color estimate sums the signed activities in its pool.", 11)
    fig.savefig(OUT / "implicit-image.pdf")
    fig.savefig(OUT / "implicit-image.png", dpi=160)
    plt.close(fig)


def output_groups():
    fig, ax = canvas(8.3, 3.25)
    label(ax, 3.80, 3.03, "Output error signs in each group", 14, weight="bold")
    label(ax, 7.15, 3.03, "Hidden neuron", 14, weight="bold")

    # Two partitions of the same eight outputs, with the groups assigned in shuffled order.
    rows = (
        (2.55, (3, 8, 1, 6), 3), (1.94, (4, 7, 2, 5), 1),
        (1.12, (5, 3, 8, 4), 4), (.51, (7, 2, 6, 1), 2),
    )
    for y, outputs, neuron in rows:
        for index, output in enumerate(outputs):
            x = 2.42 + .91 * index
            sign = "+" if index % 2 == 0 else "-"
            color, fill = (GOLD, WARM) if output == 3 else (INK, LIGHT)
            box(ax, x, y, .80, .45, rf"${sign}e_{{{output}}}$", color=color, fill=fill, size=15)
        arrow(ax, (5.67, y), (6.32, y))
        box(ax, 7.15, y, 1.50, .45, f"Neuron {neuron}", color=TEAL, fill=COOL)
    for title, top, bottom in (("First shuffle", 2.55, 1.94), ("Second shuffle", 1.12, .51)):
        label(ax, .86, (top + bottom) / 2, title, 12, weight="bold")
        wire(ax, [(1.92, top), (1.82, top), (1.82, bottom), (1.92, bottom)])
    fig.savefig(OUT / "output-groups.pdf")
    plt.close(fig)


def pixel_votes():
    fig, ax = canvas(10.4, 2.85)
    columns = (1.02, 2.72, 4.22, 5.40)
    for x, title in zip(columns, ("Pixel channel", r"Error $e_k$", r"Multiplier $v_k$", r"Vote $v_k e_k$"), strict=True):
        label(ax, x, 2.55, title, 12, weight="bold")
    rows = (
        ("Blue (9, 45)", "too low (+1)", r"$+1$", "+1"),
        ("Red (60, 43)", "too high (−1)", r"$-1$", "+1"),
        ("Blue (48, 59)", "too high (−1)", r"$+1$", "−1"),
        ("Red (31, 63)", "correct (0)", r"$-1$", "0"),
    )
    for y, row in zip((2.03, 1.58, 1.13, .68), rows, strict=True):
        for x, entry in zip(columns, row, strict=True):
            label(ax, x, y, entry, 11)
    wire(ax, [(.15, 2.30), (5.72, 2.30)], width=.8)
    wire(ax, [(5.76, 2.15), (5.87, 2.15), (5.87, .57), (5.76, .57)])
    arrow(ax, (5.87, 1.36), (6.16, 1.36))
    box(ax, 6.82, 1.36, 1.26, .70, "Sum", "+1")
    arrow(ax, (7.45, 1.36), (7.94, 1.36), GOLD)
    box(ax, 9.12, 1.36, 2.30, .76, "One hidden neuron", r"$u_i h_j\cdot(+1)$", GOLD, WARM)
    fig.savefig(OUT / "pixel-votes.pdf")
    plt.close(fig)


def autoencoder():
    from hebbian_fit.autoencoder import vote_assignment

    fig, ax = canvas(12.5, 6.65)
    sheet = plt.imread(OUT / "celeba-reconstruction.png")
    original, reconstruction = sheet[:, :sheet.shape[0]], sheet[:, sheet.shape[0]:]

    def heading(x, y, title):
        ax.text(x, y, title, fontsize=15, va="center", color=INK, weight="bold")

    heading(.15, 6.39, "Image reconstruction and training")
    y = 4.60
    for x, pixels, title in (
        (.67, original, "Input image"),
        (11.30, reconstruction, r"Reconstruction $\hat y$"),
    ):
        ax.imshow(pixels, extent=(x-.41, x+.41, y-.41, y+.41), interpolation="nearest")
        label(ax, x, 3.95, title, 12, weight="bold")

    previous = 1.08
    decoder_width = 3072
    layers = (
        (2.16, "Encoder 1", 3072), (3.98, "Encoder 2", 1536), (5.80, "Bottleneck", 256),
        (7.62, "Decoder hidden", decoder_width), (9.44, "RGB output", 12288),
    )
    for x, title, width in layers:
        box(ax, x, y, 1.60, .84, title, f"{width:,} neurons")
        arrow(ax, (previous+.03, y), (x-.82, y))
        previous = x+.80
    arrow(ax, (previous+.03, y), (10.87, y), TEAL)

    box(ax, 11.30, 5.74, 2.18, .66, "Compare channels",
        r"$e_k=0$ within tolerance", TEAL, COOL)
    arrow(ax, (11.30, 5.02), (11.30, 5.40), TEAL)
    label(ax, 11.30, 6.45, r"Original image $y$", 12, weight="bold")
    arrow(ax, (11.30, 6.31), (11.30, 6.08))

    wire(ax, [(10.21, 5.74), (layers[0][0], 5.74)], GOLD, style="--")
    for x, _, _ in layers:
        arrow(ax, (x, 5.74), (x, 5.03), GOLD, "--")
    label(ax, 4.89, 5.97, "Signed sum of assigned error signs at each hidden neuron", 12, GOLD)
    label(ax, 9.44, 5.97, r"Own sign $e_k$", 12, GOLD)
    wire(ax, [(.15, 3.64), (12.35, 3.64)], width=.75)

    heading(.15, 3.34, "Forward connections")
    heading(6.10, 3.34, "Teaching signals")
    wire(ax, [(5.86, .23), (5.86, 3.46)], width=.75)
    left, right = 1.49, 4.18
    rows = (2.21, 1.16)
    label(ax, left, 2.82, "Bottleneck (B)", 12, weight="bold")
    label(ax, right, 2.82, "Decoder hidden (D)", 12, weight="bold")
    for source in rows:
        for dest in rows:
            arrow(ax, (left+.31, source), (right-.31, dest))
    shown = {"B": (1, 2), "D": (1, 19)}
    for x, layer, dx in ((left, "B", -1), (right, "D", 1)):
        mid = sum(rows)/2
        label(ax, x + dx*1.11, mid, r"$\cdots$", 18)
        for j, row_y in zip(shown[layer], rows, strict=True):
            edge = (x + dx*.88, mid)
            node = (x + dx*.27, row_y + (.11 if row_y < mid else -.11))
            start, end = (edge, node) if dx < 0 else (node, edge)
            arrow(ax, start, end, WIRE)
            ax.add_patch(Circle((x, row_y), .29, ec=TEAL, fc=COOL, lw=1.2))
            label(ax, x, row_y, rf"$h^{{\mathrm{{{layer}}}}}_{{{j}}}$", 14, TEAL)
        label(ax, x, .58, r"$\vdots$", 16)

    columns = (6.70, 8.23, 10.63)
    for x, title in zip(columns, ("Neuron", "Class count", "Teaching signal"), strict=True):
        label(ax, x, 2.82, title, 12, weight="bold")
    wire(ax, [(6.10, 2.63), (12.35, 2.63)], width=.8)
    row_y = 2.36
    for layer, width, assignment_seed in (("B", 256, 0), ("D", decoder_width, 2)):
        groups, polarity = vote_assignment(width // 2, assignment_seed, True, independent=True,
                                         complete=(layer == "D"))
        for neuron in shown[layer]:
            j = neuron - 1
            signs = polarity[j] if polarity.ndim == 2 else polarity
            k, m = groups[j, :2] + 1
            first, second = ("+" if v > 0 else "-" for v in signs[:2])
            label(ax, columns[0], row_y, rf"$h^{{\mathrm{{{layer}}}}}_{{{j+1}}}$", 14, TEAL)
            label(ax, columns[1], row_y, str((signs != 0).sum()), 13)
            label(ax, columns[2], row_y, rf"${first}e_{{{k}}}{second}e_{{{m}}}+\cdots$", 14)
            row_y -= .48
    label(ax, 9.20, .37, r"$e_k$ is the teaching sign at output neuron $k$.", 12)
    fig.savefig(OUT / "autoencoder.pdf")
    fig.savefig(OUT / "autoencoder.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    regressor()
    pooling()
    neuron_connection()
    implicit_image()
    output_groups()
    pixel_votes()
    autoencoder()
