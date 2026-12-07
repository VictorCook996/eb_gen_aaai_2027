import torch

def calculate_rdi(generated_labels):
    """Calculate Replay Diversity Index (Shannon entropy)."""
    classes, counts = torch.unique(generated_labels, return_counts=True)
    probs = counts.float() / len(generated_labels)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10))  # Add small epsilon to avoid log(0)
    return entropy.item()

def calculate_relative_rdi(generated_labels, nb_classes:int):
    classes, counts = torch.unique(generated_labels, return_counts=True)
    probs = counts.float() / len(generated_labels)
    max_rdi_probs = torch.tensor([1/nb_classes for _ in range(nb_classes)])
    entropy = -torch.sum(probs * torch.log(probs + 1e-10))  # Add small epsilon to avoid log(0)
    max_entropy = -torch.sum(max_rdi_probs * torch.log(max_rdi_probs + 1e-10))
    return (entropy/max_entropy).item()
