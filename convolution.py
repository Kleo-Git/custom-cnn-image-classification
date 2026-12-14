import torch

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
