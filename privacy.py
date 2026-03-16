import torch

def add_dp_noise(grad, sigma=0.01):
    noise = torch.normal(0, sigma, size=grad.shape)
    return grad + noise