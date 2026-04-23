import os
import numpy as np
import scipy.io as sio
import random
import torch
import torch.utils.data as Data
import torchvision.transforms as transforms
from spectral import rx, calc_stats
import spectral.io.envi as envi
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler


def pca_dr(x, n_compo):
    pca = PCA(n_compo)
    out = pca.fit_transform(x)
    return out


def pca_norm(x, n_compo):
    pca = PCA(n_compo)
    out = pca.fit_transform(x)
    spectral_max = np.max(out, axis=0)
    spectral_min = np.min(out, axis=0)
    spectral_range = spectral_max - spectral_min
    out = (out - spectral_min) / spectral_range
    return out


def pca_stnd(x, n_compo):
    pca = PCA(n_compo)
    out = pca.fit_transform(x)
    mu = np.mean(out, axis=0)
    sigma = np.std(out, axis=0)
    out = (out - mu) / sigma
    return out


def hyperconvert2d(data3d):
    rows, cols, channels = data3d.shape
    data2d = data3d.reshape(rows * cols, channels)
    return data2d.transpose()

def hyperconvert3d(data2d, rows, cols, channels):
    channels, pixnum = data2d.shape
    data3d = data2d.transpose().reshape(rows, cols, channels)
    return data3d

def hypernorm(data2d, flag):
    normdata = np.zeros(data2d.shape)
    if flag == "minmax":
        scaler = MinMaxScaler(feature_range=(0, 1))
        normdata = scaler.fit_transform(data2d.transpose()).transpose()
    elif flag == "L2_norm":
        scaler = Normalizer()
        normdata = scaler.fit_transform(data2d.transpose()).transpose()
    elif flag == "zscore":
        scaler = StandardScaler()
        normdata = scaler.fit_transform(data2d.transpose()).transpose()
    else:
        print("normalization wrong!")
        exit()
    return normdata


def data_preprocess(args, data3d, groundtruth):
    rows, cols, bands = data3d.shape
    data2d = hyperconvert2d(data3d)
    data2d = pca_stnd(data2d.transpose(), n_compo=args.input_size)
    datacube = hyperconvert3d(data2d.transpose(), rows, cols, args.input_size)

    datacube = torch.from_numpy(datacube)
    datacube = torch.permute(datacube, (2, 0, 1))

    groundtruth = np.expand_dims(groundtruth, 2)
    groundtruth = hyperconvert2d(groundtruth)
    groundtruth = groundtruth.squeeze()

    return datacube, groundtruth


def SandiegoDataset(args):
    data = sio.loadmat(os.path.join(args.dataset_path, "Sandiego/Sandiego.mat"))
    data3d = np.array(data["Sandiego"], dtype=float)
    data3d = data3d[0:100, 0:100, :]
    remove_bands = np.hstack(
        (range(6), range(32, 35, 1), range(93, 97, 1), range(106, 113), range(152, 166), range(220, 224)))
    data3d = np.delete(data3d, remove_bands, axis=2)
    groundtruthfile = sio.loadmat(os.path.join(args.dataset_path, "Sandiego/PlaneGT.mat"))
    groundtruth = np.array(groundtruthfile["PlaneGT"])
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


def CriDataset(args):
    data = envi.open(os.path.join(args.dataset_path, "Cri/Cri.hdr"), os.path.join(args.dataset_path, "Cri/Cri.img"))
    data3d = np.asarray(data._memmap, dtype=float)
    data3d = data3d.transpose((1, 2, 0))
    groundtruth = envi.open(os.path.join(args.dataset_path, "Cri/cri_mask.hdr"), os.path.join(args.dataset_path, "Cri/cri_mask.img"))
    groundtruth = np.asarray(groundtruth._memmap)
    groundtruth = groundtruth.squeeze()
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


def HydiceDataset(args):
    data = envi.open(os.path.join(args.dataset_path, "HYDICE/image.hdr"), os.path.join(args.dataset_path, "HYDICE/image.img"))
    data3d = np.asarray(data._memmap, dtype=float)
    data3d = data3d.transpose((1, 2, 0))
    groundtruth = envi.open(os.path.join(args.dataset_path, "HYDICE/mask_urban.hdr"), os.path.join(args.dataset_path, "HYDICE/mask_urban.img"))
    groundtruth = np.asarray(groundtruth._memmap)
    groundtruth = groundtruth.squeeze()
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


def ABU(args):
    data_name = args.subdata

    data_path = os.path.join(args.dataset_path, "ABU/abu-" + data_name + ".mat")
    data = sio.loadmat(data_path)
    data3d = np.array(data["data"], dtype=float)
    groundtruth = np.array(data["map"])
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)

    return data2d, groundtruth


def WHU_dataset(args):
    data = envi.open(os.path.join(args.dataset_path, "WHU-Hi-River/WHU-Hi-River.hdr"), os.path.join(args.dataset_path, "WHU-Hi-River/WHU-Hi-River.img"))
    data3d = np.asarray(data._memmap, dtype=float)
    data3d = data3d.transpose((1, 2, 0))
    groundtruth = envi.open(os.path.join(args.dataset_path, "WHU-Hi-River/Target_mask.hdr"), os.path.join(args.dataset_path, "WHU-Hi-River/Target_mask.img"))
    groundtruth = np.asarray(groundtruth._memmap)
    groundtruth = groundtruth.squeeze()
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


def LongKouDataset(args):
    data = sio.loadmat(os.path.join(args.dataset_path, "WHU_Hi_LongKou.mat"))
    data3d = np.array(data["WHU_Hi_LongKou"], dtype=float)
    groundtruthfile = sio.loadmat(os.path.join(args.dataset_path, "WHU_Hi_LongKou_gt.mat"))
    groundtruth = np.array(groundtruthfile["WHU_Hi_LongKou_gt"])
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


def AVIRIS(args):
    data = envi.open(os.path.join(args.dataset_path, "AVIRIS-1/image.hdr"), os.path.join(args.dataset_path, "AVIRIS-1/image.img"))
    data3d = np.asarray(data._memmap, dtype=float)
    data3d = data3d.transpose((1, 2, 0))
    groundtruth = envi.open(os.path.join(args.dataset_path, "AVIRIS-1/label.hdr"), os.path.join(args.dataset_path, "AVIRIS-1/label.img"))
    groundtruth = np.asarray(groundtruth._memmap)
    groundtruth = groundtruth.squeeze()
    data2d, groundtruth = data_preprocess(args, data3d, groundtruth)
    return data2d, groundtruth


class Hyperloader():
    def __init__(self, args):
        if args.dataset == 'Sandiego':
            data3d, groundtruth = SandiegoDataset(args)
        elif args.dataset == 'Cri':
            data3d, groundtruth = CriDataset(args)
        elif args.dataset == 'HYDICE':
            data3d, groundtruth = HydiceDataset(args)
        elif args.dataset == 'ABU':
            data3d, groundtruth = ABU(args)
        elif args.dataset == 'WHU':
            data3d, groundtruth = WHU_dataset(args)
        elif args.dataset == 'AVIRIS-1':
            data3d, groundtruth = AVIRIS(args)
        elif args.dataset == 'LongKou':
            data3d, groundtruth = LongKouDataset(args)
        else:
            raise NotImplementedError


        resize = transforms.Resize([args.image_size, args.image_size])

        data3d = data3d.unsqueeze(0)
        data3d = resize(data3d)

        self.data = data3d.float()
        self.label = torch.from_numpy(groundtruth)

    def __getitem__(self, idx):
        x, y = self.data[idx], self.label[idx]
        return x, y, idx

    def __len__(self):
        return len(self.data)


def test_preprocess(args, data3d, groundtruth):
    rows, cols, bands = data3d.shape
    data2d = hyperconvert2d(data3d)
    data2d = pca_stnd(data2d.transpose(), n_compo=args.input_size)
    datacube = hyperconvert3d(data2d.transpose(), rows, cols, bands)
    datacube = torch.from_numpy(datacube)
    datacube = torch.permute(datacube, (2, 0, 1))

    groundtruth = np.expand_dims(groundtruth, 2)
    groundtruth = hyperconvert2d(groundtruth)
    groundtruth = groundtruth.squeeze()

    return datacube, groundtruth