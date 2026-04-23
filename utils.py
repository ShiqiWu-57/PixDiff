import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from dataset import Hyperloader


def plot_images(images):
    plt.figure(figsize=(32, 32))
    plt.imshow(torch.cat([
        torch.cat([i for i in images.cpu()], dim=-1),
    ], dim=-2).permute(1, 2, 0).cpu())
    plt.show()


def get_data(args):
    dataset = Hyperloader(args)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    return dataloader


def setup_logging(run_name):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)


def mosaic(image, scale):
    b, c, h, w = image.shape

    pad_h = (scale - h % scale) % scale
    pad_w = (scale - w % scale) % scale

    if pad_h > 0 or pad_w > 0:
        image = F.pad(image, (0, pad_w, 0, pad_h), mode='reflect')

    new_h = h + pad_h
    new_w = w + pad_w

    pooled = F.avg_pool2d(image, kernel_size=scale, stride=scale)
    # pooled = gaussian_blur(pooled, kernel_size=[3, 3], sigma=[1.0, 1.0])

    mosaic_image = F.interpolate(pooled, size=(new_h, new_w), mode='nearest')

    if pad_h > 0 or pad_w > 0:
        mosaic_image = mosaic_image[:, :, :h, :w]

    return mosaic_image


def mosaic_expand(img, scale):
    h, w = img.shape

    mosaic_pooled = img.unsqueeze(0).unsqueeze(0)
    mosaic_pooled = F.max_pool2d(
    # mosaic_pooled = F.avg_pool2d(
        mosaic_pooled, 
        kernel_size=scale, 
        stride=scale
    )
    mosaic_processed = F.interpolate(
        mosaic_pooled, 
        size=(h, w), 
        mode='nearest'
    ).squeeze()

    return mosaic_processed


def calculate_weight(mse, lamb):
    # mse = (mse - mse.min()) / (mse.max() - mse.min())    

    original_mse = mse[0]
    mosaic4_mse = mse[1]
    mosaic8_mse = mse[2]

    
    original_mse = (original_mse - original_mse.min()) / (original_mse.max() - original_mse.min()) 
    mosaic4_mse = (mosaic4_mse - mosaic4_mse.min()) / (mosaic4_mse.max() - mosaic4_mse.min()) 
    mosaic8_mse = (mosaic8_mse - mosaic8_mse.min()) / (mosaic8_mse.max() - mosaic8_mse.min())

    mosaic4_processed = mosaic_expand(mosaic4_mse, 4)
    mosaic8_processed = mosaic_expand(mosaic8_mse, 8)

    # original_minus_mosaic4 = torch.zeros_like(original_mse).to(device)
    # original_minus_mosaic8 = torch.zeros_like(original_mse).to(device)
    # ano4 = original_mse - mosaic4_processed
    # ano4[ano4<0] = 0
    # ano8 = original_mse - mosaic8_processed
    # ano8[ano8<0] = 0
    bg4 = original_mse * mosaic4_processed
    bg8 = original_mse * mosaic8_processed
    # bg4 = (bg4 - bg4.min()) / (bg4.max() - bg4.min()) * (original_mse.max() - original_mse.min()) + original_mse.min()
    # bg8 = (bg8 - bg8.min()) / (bg8.max() - bg8.min()) * (original_mse.max() - original_mse.min()) + original_mse.min()
    bg = lamb * bg4 + (1-lamb) * bg8

    ano = original_mse - bg
    ano[ano<0] = 0

    weight_org = bg - ano
    # weight_4 = mosaic4_processed - ano4
    # weight_8 = mosaic8_processed - ano8

    ano_4_mosaic = mosaic_expand(ano, 4)
    weight_4_mosaic = mosaic4_processed - ano_4_mosaic
    # weight_4_mosaic[weight_4_mosaic<0] = 0
    ano_8_mosaic = mosaic_expand(ano, 8)
    weight_8_mosaic = mosaic8_processed - ano_8_mosaic
    # weight_8_mosaic[weight_8_mosaic<0] = 0

    save_ano = torch.stack([original_mse, bg, ano], dim=0)
    save_ano = save_ano.unsqueeze(1)

    return weight_org, weight_4_mosaic, weight_8_mosaic, save_ano


def calculate_3d(mse, lamb):
    # mse = (mse - mse.min()) / (mse.max() - mse.min())    

    original_mse = mse[0]
    mosaic4_mse = mse[1]
    mosaic8_mse = mse[2]

    original_mse = (original_mse - original_mse.min()) / (original_mse.max() - original_mse.min()) 
    mosaic4_mse = (mosaic4_mse - mosaic4_mse.min()) / (mosaic4_mse.max() - mosaic4_mse.min()) 
    mosaic8_mse = (mosaic8_mse - mosaic8_mse.min()) / (mosaic8_mse.max() - mosaic8_mse.min())

    mosaic4_processed = mosaic_expand(mosaic4_mse, 4)
    mosaic8_processed = mosaic_expand(mosaic8_mse, 8)

    # original_minus_mosaic4 = torch.zeros_like(original_mse).to(device)
    # original_minus_mosaic8 = torch.zeros_like(original_mse).to(device)
    # ano4 = original_mse - mosaic4_processed
    # ano4[ano4<0] = 0
    # ano8 = original_mse - mosaic8_processed
    # ano8[ano8<0] = 0
    bg4 = original_mse * mosaic4_processed
    bg8 = original_mse * mosaic8_processed
    # bg4 = (bg4 - bg4.min()) / (bg4.max() - bg4.min()) * (original_mse.max() - original_mse.min()) + original_mse.min()
    # bg8 = (bg8 - bg8.min()) / (bg8.max() - bg8.min()) * (original_mse.max() - original_mse.min()) + original_mse.min()

    bg = lamb * bg4 + (1-lamb) * bg8

    ano = original_mse - bg
    ano[ano<0] = 0

    return ano