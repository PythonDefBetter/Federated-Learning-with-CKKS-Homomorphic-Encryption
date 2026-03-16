import torch
import torch.optim as optim

def flatten_gradients_from_list(grad_list):
    return torch.cat([g.view(-1) for g in grad_list])

def dlg_attack(model, true_grad, criterion, input_dim, iterations=200):
    model.eval()

    dummy_input = torch.randn(1, input_dim, requires_grad=True)
    dummy_label = torch.tensor([1])

    optimizer = optim.Adam([dummy_input], lr=0.1)

    for _ in range(iterations):
        optimizer.zero_grad()

        output = model(dummy_input)
        loss = criterion(output, dummy_label)

        dummy_grads = torch.autograd.grad(
            loss,
            model.parameters(),
            create_graph=True
        )

        dummy_grad_flat = flatten_gradients_from_list(dummy_grads)

        grad_diff = torch.norm(dummy_grad_flat - true_grad)

        grad_diff.backward()
        optimizer.step()

    return dummy_input.detach()