import os
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
import time
from tqdm import tqdm
from torch import optim
from spectral import rx, calc_stats
from utils import *
from modules import UNet
import logging
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
from ROC_AUC import ROC_AUC
import scipy.io as sio
import spectral.io.envi as envi

def get_groundtruth(args):
    dataset = args.dataset
    subdata = args.subdata
    if dataset == 'Sandiego':
        groundtruthfile = sio.loadmat(os.path.join(args.dataset_path, "Sandiego/PlaneGT.mat"))
        groundtruth = np.array(groundtruthfile["PlaneGT"])
    elif dataset == 'HYDICE':
        groundtruth = envi.open(os.path.join(args.dataset_path, "HYDICE/mask_urban.hdr"), os.path.join(args.dataset_path, "HYDICE/mask_urban.img"))
        groundtruth = np.asarray(groundtruth._memmap).squeeze()
    elif dataset == 'Cri':
        groundtruth = envi.open(os.path.join(args.dataset_path, "Cri/cri_mask.hdr"), os.path.join(args.dataset_path, "Cri/cri_mask.img"))
        groundtruth = np.asarray(groundtruth._memmap).squeeze()
    elif dataset == 'WHU':
        groundtruth = envi.open(os.path.join(args.dataset_path, "WHU-Hi-River/Target_mask.hdr"), os.path.join(args.dataset_path, "WHU-Hi-River/Target_mask.img"))
        groundtruth = np.asarray(groundtruth._memmap).squeeze()
    elif dataset == 'AVIRIS-1':
        groundtruth = envi.open(os.path.join(args.dataset_path, "AVIRIS-1/label.hdr"), os.path.join(args.dataset_path, "AVIRIS-1/label.img"))
        groundtruth = np.asarray(groundtruth._memmap).squeeze()
    elif dataset == 'ABU':
        data_path = os.path.join(args.dataset_path, "ABU/abu-" + subdata + ".mat")
        data = sio.loadmat(data_path)
        groundtruth = np.array(data["map"])
    return groundtruth

logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%I:%M:%S")


class Diffusion:
    def __init__(self, noise_steps=1000, beta_start=1e-4, beta_end=0.02, img_size=256, device="cuda:1"):
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.img_size = img_size
        self.device = device

        self.beta = self.prepare_noise_schedule().to(device)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_images(self, x, t):
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None]
        sqrt_one_minus_alpha_hat = sqrt_one_minus_alpha_hat
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

    def sample(self, model, n):
        logging.info(f"Sampling {n} new images....")
        model.eval()
        with torch.no_grad():
            x = torch.randn((n, 20, self.img_size, self.img_size)).to(self.device)
            t = (torch.IntTensor([999])).long().to(self.device)
            predicted_image = model(x, t)
        model.train()
        return predicted_image


def train(args):
    setup_logging(args.run_name)
    savepath_root = './results/' + args.title + '_' + args.dataset
    ckpt_root = './models/' + args.title + '_' + args.dataset
    if args.subdata:
        savepath_root = savepath_root + '_' + args.subdata
        ckpt_root = ckpt_root + '_' + args.subdata
    os.makedirs(savepath_root)
    device = args.device
    dataloader = get_data(args)
    model = UNet(c_in=args.input_size, c_out=args.input_size, device=device).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    diffusion = Diffusion(img_size=args.image_size, device=device)
    logger = SummaryWriter(os.path.join("runs", args.run_name))
    l = len(dataloader)
    weight = torch.ones(3, args.image_size, args.image_size).to(device)

    print('Creating Pixelized Images...')
    for i, (images, _, _) in enumerate(dataloader):
        images = images.to(device)
        images4 = mosaic(images, 4)
        images8 = mosaic(images, 8)
        
    best_auc = 0.0
    pbar = tqdm(range(args.epochs))
    for j, epoch in enumerate(pbar):
        for i, (images, _, _) in enumerate(dataloader):
            images = images.to(device)
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            images = torch.cat([images, images4, images8], dim=0)
            x_t, noise = diffusion.noise_images(images, t)
            predicted_image = model(x_t, t)

            mse = torch.square(images - predicted_image)
            mse = torch.mean(mse, dim=1)
            
            loss = torch.mean(weight * mse)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % args.update_weight == 0:
                weight = torch.ones_like(mse).to(device)
                weight_org, weight_4_mosaic, weight_8_mosaic, ano_save = calculate_weight(mse, args.lamb)
                weight[0] = weight[0] + weight_org
                weight[1] = weight[1] - weight_4_mosaic
                weight[2] = weight[2] - weight_8_mosaic
                weight = weight.detach()
                '''
                weight_save = weight.unsqueeze(1)
                mse_save = mse.unsqueeze(1)
                weightpath = savepath_root + '/weight_{}.pt'.format(str(epoch + 1))
                msepath = savepath_root + '/mse_{}.pt'.format(str(epoch + 1))
                anopath = savepath_root + '/bg_{}.pt'.format(str(epoch + 1))
                torch.save(weight_save.cpu(), weightpath)
                torch.save(mse_save.cpu(), msepath)
                torch.save(ano_save.cpu(), anopath)'''

        pbar.set_postfix(MSE=loss.item())
        logger.add_scalar("MSE", loss.item(), global_step=epoch * l + i)

        if (epoch + 1) % args.test_epochs == 0:
            all_xstart = []
            for i, (images_org, _, _) in enumerate(dataloader):
                images = images_org.to(device)
                images4 = mosaic(images, 4)
                images8 = mosaic(images, 8)
                images_multi = torch.cat([images, images4, images8], dim=0)
                t = torch.IntTensor([999]).to(device)
                for j in range(10):
                    x_start = diffusion.sample(model, 3)
                    all_xstart.append(x_start)
                    
            if len(all_xstart) == 1:
                x_start = all_xstart[0]
            else:
                x_start = torch.stack(all_xstart, dim=0)
                x_start = x_start.mean(dim=0)
                
            groundtruth = get_groundtruth(args)
            resize = transforms.Resize((groundtruth.shape[0], groundtruth.shape[1]))
            
            x_predict = x_start[:, 0:args.input_size, :, :].cpu()
            x_predict = resize(x_predict)
            x_predict = x_predict.squeeze()
            
            datacube_multi = resize(images_multi.cpu())
            datacube_multi = datacube_multi.squeeze()
            
            mse = torch.square(datacube_multi - x_predict)
            mse = mse.mean(dim=1)
            mse = calculate_3d(mse, args.lamb)
            mse = mse.squeeze()
            
            mse_np = np.asarray(mse)
            auc, ap = ROC_AUC(mse_np, groundtruth)
            
            print(f'\nEpoch: {epoch + 1}, AUC Score: {auc:.4f}, AP Score: {ap:.4f}')
            
            if auc > best_auc:
                best_auc = auc
                savepath = savepath_root + '/best_map.pt'
                torch.save(mse.cpu(), savepath)
                print(f'New best AUC: {best_auc:.4f} at epoch {epoch + 1}, map saved to {savepath}')

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", type=str, default="test")
    parser.add_argument("--run_name", type=str, default="DDPM_Uncondtional")
    parser.add_argument("--dataset", type=str, default="WHU", help="Dataset name: WHU or ABU")
    parser.add_argument("--subdata", type=str, default="", help="Subdata name for ABU")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--input_size", type=int, default=20)
    parser.add_argument("--lamb", type=float, default=0.2)
    parser.add_argument("--update_weight", type=int, default=300)
    parser.add_argument("--test_epochs", type=int, default=100)
    parser.add_argument("--dataset_path", type=str, default=r"../../data")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lr", type=float, default=1e-6)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    if args.subdata == "":
        args.subdata = None
    train(args)
