import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def image_to_tensor(filepath):
    img = Image.open(filepath).convert("L")
    return torch.from_numpy(np.array(img)/255)

def display_images(images, width, height):
    fig = plt.figure(figsize=(10,10))
    for image_idx in range(len(images)):
        ax = fig.add_subplot(width, height, image_idx+1)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(axis="both", which="both", length = 0)
        plt.imshow(images[image_idx], cmap="gray")
    plt.show()