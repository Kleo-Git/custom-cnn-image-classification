import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from filter_classes import mean_filter

class Convolution():

    #Output size = ((I - F + 2P)/S) + 1
    def __init__(self, padding, stride):

        self.padding = padding
        self.stride = stride

    def image_convolution(self, filter, input_tensor):
        self.filter = filter
        self.filter_width = filter.size()[-1]
        self.filter_height = filter.size()[-2]

        inp_width = input_tensor.size()[-1]
        inp_height = input_tensor.size()[-2]

        output_tensor = torch.zeros(inp_height - self.filter_height + 1, inp_width - self.filter_width + 1)

        for x in range(inp_height-self.filter_height+1):
            for y in range(inp_width-self.filter_width+1):
                tensor_subset = input_tensor[ x : self.filter_height + x, y : self.filter_width + y]
                output_tensor[x, y] = self.convolute(tensor_subset, filter=filter)
        return output_tensor

    def convolute(self, input_tensor, filter):
        output = torch.sum(input_tensor * filter)
        return output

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

if __name__ == "__main__":
    # img = image_to_tensor("images/test3x4.png")
    # img2 = image_to_tensor("images/test3x3.png")
    # img3 = image_to_tensor("images/test2x2.png")
    # display_images([img, img2, img3], 1, 3)

    myconv = Convolution(1,1)
    img = image_to_tensor("images/tyranid.jpg")
    filter = mean_filter(3, 3)
    out = myconv.image_convolution(filter, img)
    filter = mean_filter(5, 5)
    out2 = myconv.image_convolution(filter, img)
    filter = mean_filter(9, 9)
    out3 = myconv.image_convolution(filter, img)
    filter = mean_filter(21, 21)
    out4 = myconv.image_convolution(filter, img)
    display_images([img, out, out2, out3, out4], 1, 5)