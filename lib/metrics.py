import torch
import torch.nn as nn
from torchvision.models import inception_v3
from scipy.linalg import sqrtm
from sklearn.metrics import pairwise_distances
import numpy as np
import lib.config as config

def calculate_fid(real_features, generated_features):
    """Calculate FID between real and generated features."""
    mu_real = torch.mean(real_features, dim=0)
    mu_gen = torch.mean(generated_features, dim=0)

    sigma_real = torch.cov(real_features.T)
    sigma_gen = torch.cov(generated_features.T)

    # Compute sqrt of product of covariances
    covmean = torch.sqrt(torch.matmul(sigma_real, sigma_gen))

    # Numerical stability
    if torch.is_complex(covmean):
        covmean = covmean.real

    fid = torch.sum((mu_real - mu_gen) ** 2) + torch.trace(sigma_real + sigma_gen - 2 * covmean)
    return fid.item()

def extract_features(images, model, device):
    """Extract features from images using a pre-trained model."""
    # if hasattr(model, "eval"):
    model.eval()
    features = []
    with torch.no_grad():
        for img in images:
            img = img.unsqueeze(0).to(device)
            feature = model(img)
            features.append(feature.squeeze().cpu())
    return torch.stack(features)


def calculate_prd(real_features, generated_features, k=3):
    """Calculate Precision and Recall for Distributions."""
    # Compute pairwise distances
    real_real_distances = torch.cdist(real_features, real_features)
    gen_gen_distances = torch.cdist(generated_features, generated_features)
    real_gen_distances = torch.cdist(real_features, generated_features)

    # For each real sample, find the nearest real samples
    real_real_nearest = torch.topk(real_real_distances, k, dim=1, largest=False).values

    # For each generated sample, find the nearest generated samples
    gen_gen_nearest = torch.topk(gen_gen_distances, k, dim=1, largest=False).values

    # For each real sample, find the nearest generated samples
    real_gen_nearest = torch.topk(real_gen_distances, k, dim=1, largest=False).values

    # Precision: fraction of real samples that have at least one nearest generated sample
    precision = torch.mean((real_gen_nearest <= real_real_nearest.max(dim=1).values.unsqueeze(1)).float())

    # Recall: fraction of generated samples that have at least one nearest real sample
    recall = torch.mean((real_gen_nearest.T <= gen_gen_nearest.max(dim=1).values.unsqueeze(1)).float())

    return precision.item(), recall.item()


from lib.metrics.rdi import calculate_rdi

def calculate_is(generated_features, splits=10):
    """Calculate Inception Score."""
    scores = []
    for i in range(splits):
        part = generated_features[i * (len(generated_features) // splits): (i + 1) * (len(generated_features) // splits), :]
        kl = part * (torch.log(part) - torch.log(torch.mean(part, dim=0).unsqueeze(0)))
        kl = torch.mean(torch.sum(kl, dim=1))
        scores.append(torch.exp(kl))
    return torch.mean(torch.tensor(scores)).item(), torch.std(torch.tensor(scores)).item()

def evaluate_generated_data(real_images, generated_images, generated_labels, device):
    """Evaluate generated data using FID, PRD, RDI, and IS."""
    # Load pre-trained Inception model
    inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
    inception_model.fc = nn.Identity()

    # Extract features
    real_features = extract_features(real_images, inception_model, device)
    generated_features = extract_features(generated_images, inception_model, device)

    # Calculate metrics
    fid = calculate_fid(real_features, generated_features)
    precision, recall = calculate_prd(real_features, generated_features)
    rdi = calculate_rdi(generated_labels)
    is_mean, is_std = calculate_is(generated_features)

    return {
        "FID": fid,
        "Precision": precision,
        "Recall": recall,
        "RDI": rdi,
        "Inception Score": f"{is_mean:.2f} ± {is_std:.2f}"
    }

def compare_image_samples(real_images, gen_images, gen_labels, inception_model=None, device=config.device):

    if inception_model is not None:
        real_features = extract_features(real_images, inception_model, device)
        generated_features = extract_features(gen_images, inception_model, device)
    else:
        real_features = real_images
        generated_features = gen_images

    fid = calculate_fid(real_features, generated_features)
    print(f"FID: {fid:.2f}")

    precision, recall = calculate_prd(real_features, generated_features)
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}")


    rdi = calculate_rdi(gen_labels)
    print(f"RDI: {rdi:.2f}")

    is_mean, is_std = calculate_is(generated_features)
    print(f"Inception Score: {is_mean:.2f} ± {is_std:.2f}")

    # Example usage
    results = evaluate_generated_data(real_images, gen_images, gen_labels, device)
    for metric, value in results.items():
        print(f"{metric}: {value}")


