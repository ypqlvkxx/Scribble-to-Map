# Scribble-to-Map

This repository accompanies **Scribble-to-Map**, a weakly supervised framework for geomorphological mapping of multi-class Martian landforms from high-resolution DEMs and scribble annotations. The released code is a [RandLA-Net](https://github.com/QingyongHu/RandLA-Net) point-cloud semantic segmentation pipeline (PyTorch Lightning), with a pretrained checkpoint and test scenes.

---

## Paper

**Scribble-to-map: Geomorphological mapping of multi-class Martian landforms using scribble annotations and high-resolution DEMs**   
*Planetary and Space Science*, Volume 270, January 2026.

Optical-image mapping is sensitive to brightness and shadows, and it lacks direct 3D shape cues. This work converts high-resolution DEMs into point clouds and trains with **scribble labels** (about 1% of a full mask) to reduce annotation cost. The framework uses a **Mean Teacher** strategy with reliable / unreliable pseudo labels so that unlabeled points can still supervise training. Mapping results can be used for landing-site analysis through landscape-pattern metrics.

---

## Method

The backbone is RandLA-Net. Labeled points are trained with cross-entropy. Unlabeled points are used through teacher-generated pseudo labels and a consistency loss between student and teacher predictions.

<p align="center">
  <img src="architecture.png" width="90%"/>
  <br/>
  <em>Figure 1. Overview of the Scribble-to-Map model.</em>
</p>

---

## Results

Experiments are conducted on a self-constructed Martian landform dataset with **18 categories**: impact crater, crater ejecta, channel, delta, mesa, polygons, wrinkle ridge, lava tube, lava flow, transverse sand ridges, crescent dunes, yardangs, gullies, dark slope streak, mounds, ridges, cliff, and smooth terrain.

With **1% scribble annotation**, Scribble-to-Map reaches **92.1% OA** and **77.1% mIoU** on the test set. This is **+1.6% OA** and **+6.0% mIoU** over a network trained only on the same sparse labels, and is close to full supervision.

| Method | Labels | OA (%) | mIoU (%) |
| --- | --- | ---: | ---: |
| Sparse supervision only | 1% scribbles | 90.5 | 71.1 |
| **Scribble-to-Map (ours)** | **1% scribbles** | **92.1** | **77.1** |
| Gain over sparse-only | — | **+1.6** | **+6.0** |

<p align="center">
  <img src="visualization.png" width="90%"/>
  <br/>
  <em>Figure 2. Qualitative segmentation results.</em>
</p>

---

## Requirements

```bash
conda create -n scribble2map python=3.8 -y
conda activate scribble2map

pip install torch torchvision torchaudio
pip install pytorch-lightning==1.6.5 torchmetrics==0.9.3
pip install -r requirements.txt
pip install cython
```

Compile the C++ / Cython operators:

```bash
cd utils/nearest_neighbors
python setup.py install --home="."
cd ../cpp_wrappers
bash compile_wrappers.sh
```

Set `dataset.root_dir` in `config/training.yaml` to your data root (use `test_data` for the provided test scenes).

---

## Training

```bash
python train.py \
  --config_path config/training.yaml \
  --dataset_config_path config/datasetconfig.yaml
```

---

## Testing

```bash
python test.py \
  --config_path config/training.yaml \
  --dataset_config_path config/datasetconfig.yaml \
  --ckpt_path checkpoint/checkpoint.ckpt
```

---

## Citation

```bibtex
@article{huang2026scribble,
  title   = {Scribble-to-map: Geomorphological mapping of multi-class Martian landforms using scribble annotations and high-resolution DEMs},
  author  = {Huang, R. and Xu, Y. and Tong, X. and others},
  journal = {Planetary and Space Science},
  volume  = {270},
  year    = {2026}
}

@inproceedings{hu2020randla,
  title     = {RandLA-Net: Efficient Semantic Segmentation of Large-Scale Point Clouds},
  author    = {Hu, Qingyong and Yang, Bo and Xie, Linhai and Rosa, Stefano and Guo, Yulan and Wang, Zhihua and Trigoni, Niki and Markham, Andrew},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020}
}
```
