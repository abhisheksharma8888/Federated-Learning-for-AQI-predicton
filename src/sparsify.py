import torch


def topk_sparsify_tensor(tensor: torch.Tensor, k: int):
    """
    Keep top-k absolute values in flattened tensor, return dense tensor with zeros elsewhere.
    """
    if k <= 0 or k >= tensor.numel():
        return tensor.detach().clone()
    flat = tensor.view(-1)
    vals = flat.abs()
    kth_index = max(1, flat.numel() - k + 1)
    thresh = torch.kthvalue(vals, kth_index).values.item()
    mask = vals >= thresh
    sparse = flat * mask.float()
    return sparse.view_as(tensor)


def sparsify_gradients(model, k: int):
    """
    Apply top-k sparsification to gradients in-place. Returns dict of original grads.
    """
    orig = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        orig[n] = p.grad.detach().clone()
        p.grad = topk_sparsify_tensor(p.grad.detach(), k).to(p.grad.device)
    return orig
