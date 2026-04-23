# PixDiff

This is the official repository for [PixDiff: Multiresolution Diffusion Network With Pixelization for Hyperspectral Anomaly Detection](https://ieeexplore.ieee.org/document/11361166).

## Requirements

- torch
- torchvision
- numpy
- scipy
- matplotlib
- sklearn
- tqdm
- **spectral**

## Usage

### Configuration

All configurations, hyperparameters, and dataset settings are managed within the `run_main.sh` script. 

### Running Experiments

```bash
bash run_main.sh
```

This script will automatically execute the main `main.py` script for each sub-datasets.

## Citation

If this repository is helpful in your research, please consider citing our work:

    @ARTICLE{11361166,
        author={Wu, Shiqi and Zhang, Xiangrong and Wang, Guanchun and Han, Xiao and Zhu, Jin and Cheng, Xina and Jiao, Licheng},
        journal={IEEE Transactions on Geoscience and Remote Sensing}, 
        title={PixDiff: Multiresolution Diffusion Network With Pixelization for Hyperspectral Anomaly Detection}, 
        year={2026},
        volume={64},
        number={},
        pages={1-13},
        doi={10.1109/TGRS.2026.3657039}}
