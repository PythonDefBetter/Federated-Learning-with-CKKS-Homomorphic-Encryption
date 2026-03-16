import copy
import torch
import torch.optim as optim

from compression import adaptive_topk, quantize_gradients, adaptive_segmentation
from privacy import add_dp_noise
from encryption import encrypt_segments


def flatten_gradients(model):
    grads = []

    for p in model.parameters():
        grads.append(p.grad.view(-1))

    return torch.cat(grads)


def client_update(model, X, y, criterion, context, round_num, total_rounds):

    local_model = copy.deepcopy(model)

    optimizer = optim.SGD(local_model.parameters(), lr=0.01)

    optimizer.zero_grad()

    outputs = local_model(X)

    loss = criterion(outputs, y)

    loss.backward()

    grad = flatten_gradients(local_model)

    # Top-k compression
    grad = adaptive_topk(grad, round_num, total_rounds)

    # Differential privacy
    grad = add_dp_noise(grad)

    # Quantization
    grad = quantize_gradients(grad, bits=8)

    # Segmentation
    segments = adaptive_segmentation(grad, segment_size=200)

    # Encryption
    enc_segments = encrypt_segments(context, segments)

    return enc_segments


def secure_aggregate(enc_segments_list):

    num_clients = len(enc_segments_list)

    num_segments = len(enc_segments_list[0])

    agg_segments = []

    for s in range(num_segments):

        agg = enc_segments_list[0][s]

        for c in range(1, num_clients):
            agg += enc_segments_list[c][s]

        agg *= (1 / num_clients)

        agg_segments.append(agg)

    return agg_segments