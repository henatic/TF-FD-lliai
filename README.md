# Teacher-free Feature Distillation

This project provides Pytorch implementation for [Self-Regulated Feature Learning via Teacher-free Feature Distillation](https://lilujunai.github.io/Teacher-free-Distillation/).

**News!** A submission in my review replies to Tf-FD results on semantic segmentation, as follows, best wishes for this work！(Update： this paper has been accepted by AAAI22 under my strong recommendation!)

We have evaluated `Tf-FD' (ECCV'22) with DeepLabV3-resnet18 on Cityscapes and CamVid, as shown in the table:

| Method | Dataset | mIoU |
| --- | --- | --- |
| Student | Cityscapes| 69.19 |
| Tf-KD | Cityscapes| 70.35 |
| SAD | Cityscapes| 70.10 |
| Tf-FD | Cityscapes| 70.83 |
| Student | CamVid | 65.90 |
| Tf-KD | CamVid | 66.14 |
| SAD | CamVid | 66.50 |
| Tf-FD | CamVid | 67.01 |


![03287-Poster](03287-Poster.jpg)

## Requirements
```
` Python == 3.7, PyTorch == 1.3.1`
```

## Core Code
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TfFD(nn.Module):
  '''
  Teacher-free Feature Distillation
  '''
  def __init__(self, lambda_intra, lambda_inter):
    super(TfFD, self).__init__()
    self.lambda_intra = lambda_intra
    self.lambda_inter = lambda_inter
    
  def forward(self, f1, f2, f3):
    loss = (intra_fd(f1)+intra_fd(f2)+intra_fd(f3))*self.lambda_intra
    loss += (inter_fd(f1,f2)+inter_fd(f2,f3)+inter_fd(f1,f3))*self.lambda_intra
    
  def intra_fd(f_s):
    sorted_s, indices_s = torch.sort(F.normalize(f_s, p=2, dim=(2,3)).mean([0, 2, 3]), dim=0, descending=True)
    f_s = torch.index_select(f_s, 1, indices_s)
    intra_fd_loss = F.mse_loss(f_s[:, 0:f_s.shape[1]//2, :, :], f_s[:, f_s.shape[1]//2: f_s.shape[1], :, :])
    return intra_fd_loss
    
  def inter_fd(f_s, f_t):
    s_C, t_C, s_H, t_H = f_s.shape[1], f_t.shape[1], f_s.shape[2], f_t.shape[2]
    if s_H > t_H:
      f_s = F.adaptive_avg_pool2d(f_s, (t_H, t_H))
    elif s_H < t_H:
      f_t = F.adaptive_avg_pool2d(f_t, (s_H, s_H))
    else:
      pass
    inter_fd_loss = F.mse_loss(f_s[:, 0:min(s_C,t_C), :, :], f_t[:, 0:min(s_C,t_C), :, :].detach())
    return inter_fd_loss 

  return loss
```


## Training
Run train_kd.py for training Tf-FD in CIFAR datasets. 

### Pretrained models and NAS

Torch Hub models can be used as pretrained TFD students by passing the Hub repository and model entry-point name. The classifier is adapted to `--num_class`, and spatial feature stages are discovered from the model graph. For example, with the default torchvision Hub repository:

```bash
python train_kd.py --s_name mobilenet_v3_large --kd_mode tfd --input_size 224 --normalization imagenet --note pretrained-mobilenet-tfd
```

Use `--hub_repo` and `--hub_source` to select a different Hub repository or a local Hub checkout. For a model whose FX graph cannot be discovered automatically, pass JSON node maps using `--s_return_nodes` and, when needed, `--t_return_nodes`. Each map must associate FX node names with unique aliases: one or more `stage_*` aliases, plus `feat` and `out`. TFD currently requires CNN-style 4D spatial feature stages.

The `--use_pretrained_vgg --s_name vgg19_slim --student_config <json>` path applies a VGG19-specific channel-width configuration. Its JSON must contain 16 integer widths bounded by the VGG19 layer maxima; `nas_vgg19_config.json` is an example. The current `search.py` searches the separate `EdgeSupernet` choice space and does not produce this VGG channel configuration. NAS for other pretrained architectures requires a model-specific search space and a configuration format that can be applied to that model; the generic TFD feature discovery does not itself make their architectures searchable.

Example of applying the VGG19 channel configuration during TFD:

```bash
python train_kd.py --use_pretrained_vgg --s_name vgg19_slim --student_config nas_vgg19_config.json --kd_mode tfd --note pretrained-vgg19-tfd
```

The distilled student is saved as `model_best.pth.tar` under the experiment directory. Pure `tfd` does not construct or run a teacher. Use `--kd_mode tfd+` when teacher logits should also contribute to the loss; this mode requires student and teacher classifiers to have matching class dimensions.

### Tf-FD tuple count and runtime

`--num_tuples` selects the number of intermediate feature stages used by Tf-FD, up to the number exposed by the model. Intra-stage regularization scales approximately linearly with the selected stages. Inter-stage regularization compares every stage pair, so it performs `k * (k - 1) / 2` pairwise comparisons for `k` stages (quadratic growth). The memory and time cost also depends on each stage's feature-map size.

More tuples do not guarantee higher accuracy: they add constraints and compute, but can help or hurt depending on the model, dataset, and loss weights. Compare tuple counts using the same seed, data split, training budget, and evaluation procedure; record both elapsed time and validation accuracy rather than assuming accuracy improves monotonically.

Tf-FD:

```python
python -u train_kd.py --save_root "./results/tfd/" --kd_mode tfd --lambda_inter 0.0005 --lambda_intra 0.0008 --note tfd-r20-inter-0.0005-intra-0.0008
```

Tf-FD+(Tf-FD):

```python
python -u train_kd.py --save_root "./results/tfd+/" --kd_mode tfd+ --lambda_inter 0.0005 --lambda_intra 0.0008 --note tfd+-r20-inter-0.0005-intra-0.0008
```

## Results
Most pretrained models and logs have been released on Baidu Netdisk:

link: https://pan.baidu.com/s/1F3QSX6MicA5qG5fxMOaCEg 

pwd: tffd

## Acknowledgements
This repo is partly based on the following repos, thank the authors a lot.
- [HobbitLong/RepDistiller](https://github.com/HobbitLong/RepDistiller)
- [Knowledge-Distillation-Zoo](https://github.com/AberHu/Knowledge-Distillation-Zoo)

## Citation
If you find that this project helps your research, please consider citing some of the following papers:

```
@inproceedings{li2022TfFD,
    title={Self-Regulated Feature Learning via Teacher-free Feature Distillation},
    author={Lujun, Li},
    booktitle={European Conference on Computer Vision (ECCV)},
    year={2022}
}
```

