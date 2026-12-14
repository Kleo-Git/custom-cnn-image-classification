import torch

def mean_filter(height, width):
    filter_out = torch.ones(height, width) / (height*width)
    return filter_out



if __name__ == "__main__":
    print(mean_filter(3,3))