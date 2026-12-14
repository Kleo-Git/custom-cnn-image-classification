import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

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

def display_image(filepath):
    img = Image.open(filepath).convert("L")
    # plt.imshow(img)
    # plt.show()
    return np.array(img)


if __name__ == "__main__":
    img = display_image("images/test3x4.png")
    img = torch.from_numpy(img/255)
    plt.imshow(img, cmap="gray")
    plt.show()

    # filter = torch.tensor([[0,1],[0,1]])
    # filter2 = torch.tensor([[-2,-1,0],[-1,1,1],[0,1,2]])

    # myconv = Convolution(1,1)
    # output_tensor = myconv.image_convolution(filter, img)
    # output_tensor2 = myconv.image_convolution(filter2, img)
    # plt.subplot(1, 2, 1)
    # plt.imshow(output_tensor, cmap="gray")
    # plt.subplot(1,2,2)
    # plt.imshow(output_tensor2, cmap="gray")
    # plt.show()
    myconv = Convolution(1,1)
    filter = torch.tensor([[-1,1],[-1,1], [-1,1]])
    output_tensor = myconv.image_convolution(filter, img)
    plt.imshow(output_tensor, cmap="gray")
    plt.show()