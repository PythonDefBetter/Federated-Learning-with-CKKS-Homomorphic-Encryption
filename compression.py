import torch


def adaptive_topk(grad, round_num, total_rounds):
    """
    Adaptive Top-k sparsification
    """
    ratio = 0.1 if round_num < total_rounds // 2 else 0.3

    k = max(1, int(len(grad) * ratio))

    _, indices = torch.topk(torch.abs(grad), k)

    sparse = torch.zeros_like(grad)

    sparse[indices] = grad[indices]

    return sparse


def quantize_gradients(grad, bits=8):
    """
    Uniform gradient quantization
    """
    grad_min = grad.min()
    grad_max = grad.max()

    scale = (2 ** bits) - 1

    normalized = (grad - grad_min) / (grad_max - grad_min + 1e-8)

    quantized = torch.round(normalized * scale)

    dequantized = quantized / scale * (grad_max - grad_min) + grad_min

    return dequantized


def adaptive_segmentation(grad, segment_size=200):
    """
    Split gradient vector into segments
    """
    segments = []

    for i in range(0, len(grad), segment_size):
        segments.append(grad[i:i + segment_size])

    return segments