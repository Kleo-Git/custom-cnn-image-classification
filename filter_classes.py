import torch
import numpy as np

def mean_filter(height, width):
    filter_out = torch.ones(height, width) / (height*width)
    return filter_out

def gaussian_filter(height, width, std_dev):
    """
    Creates a normalised 2D gaussian filter tensor of shape (height, width).

    Args:
        height (int) : Filter height 
        width (int) : Filter width
        std_dev (float | int | Sequence[float | int]) : Standard deviation for the Gaussian distribution. 
            Pass a single number for standard smoothing, or a 2-element sequence (std_dev_y, std_dev_x) 
            for seperate vertical and horizontal standard deviations.

    Returns:
        torch.Tensor : Tensor of shape (height, width) centered at ((heigh-1)/2, (width-1)/2) and normalised
        to sum 1.

    Raises:
        TypeError : If std_dev is a string or unsupported type
    """
    filter = torch.ones(height, width)

    if isinstance(std_dev, (float, int)):
        d_x = d_y = 2*(std_dev**2)
    elif isinstance(std_dev, str):
        raise TypeError("Std dev type not supported")
    else:
        try:
            iter(std_dev)
            d_x = 2*(std_dev[1]**2)
            d_y = 2*(std_dev[0]**2)
        except(TypeError):
            raise TypeError("Std dev type not supported")
        
    centre = ((height-1)/2, (width-1)/2)

    for y in range(height):
        for x in range(width):
            filter[y,x] = np.exp(-(((y-centre[0])**2)/d_y + ((x-centre[1])**2)/d_x))

    filter = filter/torch.sum(filter)
    return filter


if __name__ == "__main__":
    #print(mean_filter(3,3))
    print(gaussian_filter(5,5,1))
