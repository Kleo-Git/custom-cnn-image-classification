import torch, torchvision
import matplotlib.pyplot as plt
from torchvision.transforms import v2

dataset = torchvision.datasets.CIFAR10(root="data/", download=False, transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]))

labels_map = {
    0 : "airplane",
    1 : "automobile",
    2 : "bird",
    3 : "cat",
    4 : "deer",
    5 : "dog",
    6 : "frog",
    7 : "horse",
    8 : "ship",
    9 : "truck",
}

figure = plt.figure(figsize=(8,8))
cols, rows = 3,3
for i in range(1, cols*rows+1):
    sample_idx = torch.randint(len(dataset), size=(1,)).item()
    image, label = dataset[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(image.permute(1, 2, 0))
plt.show()