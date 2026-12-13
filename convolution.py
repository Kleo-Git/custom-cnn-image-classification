import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

class Convolution():

    #Output size = ((I - F + 2P)/S) + 1
    def __init__(self, filter_size, padding, stride):
        self.filter_size = filter_size
        self.padding = padding
        self.stride = stride

    def image_convolution(self):
        pass

    def convolute(self, input_tensor, filter):
        output = torch.sum(input_tensor * filter)
        return output

def display_image(filepath):
    img = Image.open(filepath).convert("L")
    img = np.asarray(img)
    plt.imshow(img)
    plt.show()
    return img


if __name__ == "__main__":
    img = display_image("images/test2x2.png")
    img = torch.from_numpy(img)
    print(img)
    print(img.size())

    myconv = Convolution(1,1,1)
    myfilter = torch.tensor([[0,0],[1,1]])
    print(myfilter)
    new_img = myconv.convolute(img, myfilter).unsqueeze(0)
    print(new_img)
    print(new_img.size())