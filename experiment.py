"""Reproduce the polyp segmentation experiment and its two figures."""
from pathlib import Path
from io import BytesIO
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as parquet
from PIL import Image
from scipy.ndimage import uniform_filter
from sklearn.neural_network import MLPClassifier

BASE_URL = "https://huggingface.co/datasets/kowndinya23/Kvasir-SEG/resolve/main/data/"
SIZE = 48


def read_split(filename):
    path = Path(filename)
    if not path.exists():
        urlretrieve(BASE_URL + filename, path)
    features, masks, names = [], [], []
    coords = np.moveaxis(np.indices((SIZE, SIZE)), 0, -1) / (SIZE - 1)
    for row in parquet.read_table(path).to_pylist():
        image = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
        image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        rgb = np.asarray(image, dtype=np.float32) / 255
        mask = Image.open(BytesIO(row["annotation"]["bytes"])).convert("L")
        mask = mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)

        # Each pixel gets RGB, two local RGB means and its row and column.
        small = uniform_filter(rgb, size=(5, 5, 1))
        large = uniform_filter(rgb, size=(15, 15, 1))
        pixels = np.concatenate([rgb, small, large, coords], axis=2)
        features.append(pixels.reshape(-1, 11))
        masks.append(np.asarray(mask).ravel() > 127)
        names.append(row["name"])
    return np.asarray(features, dtype=np.float32), np.asarray(masks), names


def overlap(predicted, reference):
    shared = (predicted & reference).sum(axis=1)
    total = predicted.sum(axis=1) + reference.sum(axis=1)
    union = (predicted | reference).sum(axis=1)
    return 2 * shared / np.maximum(total, 1), shared / np.maximum(union, 1)


def run():
    train, labels, names = read_split("train-00000-of-00001-7a33e3aba9046bad.parquet")
    test, reference, held_out = read_split("validation-00000-of-00001-4d65c2d2950bdc96.parquet")
    assert set(names).isdisjoint(held_out)

    # Both networks see the same 128 sampled pixels per training frame.
    rng = np.random.default_rng(42)
    frames = np.arange(len(train))[:, None]
    pixels = rng.integers(SIZE ** 2, size=(len(train), 128))
    inputs = train[frames, pixels].reshape(-1, 11)
    targets = labels[frames, pixels].ravel()

    usual_mask = labels.mean(axis=0) > 0.5
    predictions = {"Location": np.broadcast_to(usual_mask, reference.shape)}
    for name, channels in [("RGB", 3), ("Context", 11)]:
        model = MLPClassifier((32, 16), random_state=42, max_iter=25, batch_size=256)
        model.fit(inputs[:, :channels], targets)
        output = model.predict(test[:, :, :channels].reshape(-1, channels))
        predictions[name] = output.reshape(reference.shape)

    scores = {}
    print("Model      Mean Dice   Mean IoU   Median Dice   Zero overlap")
    for name, predicted in predictions.items():
        dice, iou = overlap(predicted, reference)
        scores[name] = dice
        print(f"{name:10} {dice.mean():.3f}       {iou.mean():.3f}      "
              f"{np.median(dice):.3f}         {(dice == 0).sum()}")

    plt.boxplot(list(scores.values()), tick_labels=list(scores))
    plt.ylabel("Dice per image")
    plt.ylim(-0.03, 1.03)
    plt.tight_layout()
    plt.savefig("scores.png", dpi=150)
    plt.close()

    # Fixed ranks from the report, near the 10th, 50th and 90th percentiles.
    selected = np.argsort(scores["Context"])[[12, 60, 107]]
    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    for row, index in enumerate(selected):
        views = [test[index, :, :3].reshape(SIZE, SIZE, 3),
                 reference[index].reshape(SIZE, SIZE),
                 predictions["Context"][index].reshape(SIZE, SIZE)]
        for axis, view in zip(axes[row], views):
            axis.imshow(view, cmap="gray", vmin=0, vmax=1)
            axis.set_xticks([])
            axis.set_yticks([])
        axes[row, 0].set_ylabel(f"Dice {scores['Context'][index]:.2f}")
    for axis, title in zip(axes[0], ["Image", "Reference", "Prediction"]):
        axis.set_title(title)
    fig.tight_layout()
    fig.savefig("cases.png", dpi=180)


if __name__ == "__main__":
    run()
