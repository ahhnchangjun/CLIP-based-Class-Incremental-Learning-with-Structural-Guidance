<div align="center">

# CLIP-based Class-Incremental Learning with Structural Guidance

</div>

<p align="center">
  <img src="assets/intuition.jpg" width="55%" alt="Figure 1"/>
  <br><em><b>Figure 1.</b> Our intuition. CLIP produces entangled prototypes for semantically similar classes, while SSL models keep them dispersed.</em>
</p>

## Abstract

CLIP has recently shown strong potential in Class-Incremental Learning (CIL) due to its zero-shot capability and transferability. However, its similarity-based training objective does not explicitly enforce fine-grained class separation in the visual feature space, leading to ambiguous class boundaries and increasing entanglement between old and new classes as incremental learning progresses. To address this issue, we investigate whether structural information from Self-Supervised Learning (SSL) models can provide complementary guidance for CLIP, and propose leveraging a pretrained SSL model as an external reference model to provide structural guidance for CLIP-based CIL. Specifically, we estimate class-specific prototypes and covariance matrices from pretrained SSL features to provide structural information that complements the semantic representations of CLIP. By leveraging this structural guidance, the proposed approach selectively mitigates representation drift and improves class discrimination while preserving semantic consistency. Extensive experiments on CIFAR-100, ImageNet, CUB-200, VTAB, and X-TAIL demonstrate that we achieve state-of-the-art performance.

<p align="center">
  <img src="assets/overview.jpg" width="100%" alt="Figure 2"/>
  <br><em><b>Figure 2.</b> Overview of Structural Guidance (SG): (a) framework, (b) SPACE, (c) Structure-aware Guidance loss.</em>
</p>

## Experimental Results

### Standard CIL benchmarks (%)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2">Venue</th>
      <th rowspan="2">Replay</th>
      <th colspan="2">CIFAR&#8209;100</th>
      <th colspan="2">ImageNet&#8209;100</th>
      <th colspan="2">ImageNet&#8209;1K</th>
      <th colspan="2">CUB&#8209;200</th>
      <th colspan="2">VTAB</th>
    </tr>
    <tr>
      <th>Last</th><th>Avg</th>
      <th>Last</th><th>Avg</th>
      <th>Last</th><th>Avg</th>
      <th>Last</th><th>Avg</th>
      <th>Last</th><th>Avg</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="left">PROOF</td><td align="center">TPAMI'25</td><td align="center">✓</td><td align="center">76.29</td><td align="center">84.88</td><td align="center">72.48</td><td align="center">84.71</td><td align="center">65.26</td><td align="center">76.23</td><td align="center">75.50</td><td align="center">83.10</td><td align="center">83.97</td><td align="center">89.09</td></tr>
    <tr><td align="left">CLAP</td><td align="center">NeurIPS'24</td><td align="center">✓</td><td align="center">78.21</td><td align="center">86.13</td><td align="center">79.16</td><td align="center">87.76</td><td align="center">73.19</td><td align="center">81.72</td><td align="center">80.70</td><td align="center">85.80</td><td align="center">89.67</td><td align="center">91.37</td></tr>
    <tr><td align="left">SLCA</td><td align="center">ICCV'23</td><td align="center"></td><td align="center">67.58</td><td align="center">80.53</td><td align="center">59.92</td><td align="center">78.63</td><td align="center">68.27</td><td align="center">79.10</td><td align="center">60.40</td><td align="center">73.30</td><td align="center">82.54</td><td align="center">84.25</td></tr>
    <tr><td align="left">RAPF</td><td align="center">ECCV'24</td><td align="center"></td><td align="center">79.04</td><td align="center">86.19</td><td align="center">80.23</td><td align="center">87.51</td><td align="center">72.58</td><td align="center">81.73</td><td align="center">76.20</td><td align="center">82.70</td><td align="center">82.31</td><td align="center">90.88</td></tr>
    <tr><td align="left">L2P++</td><td align="center">CVPR'22</td><td align="center"></td><td align="center">73.08</td><td align="center">81.90</td><td align="center">67.22</td><td align="center">80.51</td><td align="center">69.60</td><td align="center">79.30</td><td align="center">63.00</td><td align="center">71.90</td><td align="center">38.37</td><td align="center">63.23</td></tr>
    <tr><td align="left">DualPrompt</td><td align="center">ECCV'22</td><td align="center"></td><td align="center">72.51</td><td align="center">81.45</td><td align="center">67.38</td><td align="center">80.65</td><td align="center">69.79</td><td align="center">79.39</td><td align="center">63.10</td><td align="center">71.70</td><td align="center">37.58</td><td align="center">61.89</td></tr>
    <tr><td align="left">CODA</td><td align="center">CVPR'23</td><td align="center"></td><td align="center">62.25</td><td align="center">76.98</td><td align="center">34.76</td><td align="center">64.13</td><td align="center">66.96</td><td align="center">76.99</td><td align="center">50.90</td><td align="center">66.60</td><td align="center">38.25</td><td align="center">62.51</td></tr>
    <tr><td align="left">Continual&#8209;CLIP</td><td align="center">–</td><td align="center"></td><td align="center">66.68</td><td align="center">75.15</td><td align="center">75.40</td><td align="center">84.98</td><td align="center">64.44</td><td align="center">72.96</td><td align="center">51.16</td><td align="center">60.60</td><td align="center">31.50</td><td align="center">53.64</td></tr>
    <tr><td align="left">Aper&#8209;Adapter</td><td align="center">IJCV'24</td><td align="center"></td><td align="center">65.50</td><td align="center">75.76</td><td align="center">76.40</td><td align="center">85.84</td><td align="center">68.74</td><td align="center">76.60</td><td align="center">–</td><td align="center">–</td><td align="center">71.21</td><td align="center">80.75</td></tr>
    <tr><td align="left">MoE4CL</td><td align="center">CVPR'24</td><td align="center"></td><td align="center">78.37</td><td align="center">85.36</td><td align="center">76.66</td><td align="center">86.39</td><td align="center">72.73</td><td align="center">81.29</td><td align="center">–</td><td align="center">–</td><td align="center">61.70</td><td align="center">68.49</td></tr>
    <tr><td align="left">CLAP</td><td align="center">NeurIPS'24</td><td align="center"></td><td align="center">63.45</td><td align="center">74.19</td><td align="center">72.00</td><td align="center">81.07</td><td align="center">67.36</td><td align="center">75.85</td><td align="center">80.70</td><td align="center">85.80</td><td align="center">80.11</td><td align="center">82.11</td></tr>
    <tr><td align="left">MagMax</td><td align="center">ECCV'24</td><td align="center"></td><td align="center">79.00</td><td align="center">85.63</td><td align="center">75.92</td><td align="center">86.33</td><td align="center">71.31</td><td align="center">80.74</td><td align="center">–</td><td align="center">–</td><td align="center">53.90</td><td align="center">64.63</td></tr>
    <tr><td align="left">DMNSP</td><td align="center">ICCV'25</td><td align="center"></td><td align="center">79.90</td><td align="center">87.10</td><td align="center">75.34</td><td align="center">85.83</td><td align="center">73.23</td><td align="center">81.77</td><td align="center">–</td><td align="center">–</td><td align="center">91.61</td><td align="center">95.53</td></tr>
    <tr><td align="left">MG&#8209;CLIP</td><td align="center">ICCV'25</td><td align="center"></td><td align="center">80.57</td><td align="center">87.00</td><td align="center">78.38</td><td align="center">87.31</td><td align="center">73.68</td><td align="center">81.88</td><td align="center">72.00</td><td align="center">80.60</td><td align="center">91.53</td><td align="center">94.67</td></tr>
    <tr><td align="left"><b>SG&nbsp;(Ours)</b></td><td align="center"></td><td align="center"></td><td align="center"><b>87.15</b></td><td align="center"><b>91.40</b></td><td align="center"><b>83.18</b></td><td align="center"><b>90.41</b></td><td align="center"><b>78.19</b></td><td align="center"><b>84.76</b></td><td align="center"><b>85.16</b></td><td align="center"><b>87.75</b></td><td align="center">95.28</td><td align="center">97.45</td></tr>
    <tr><td align="left"><b>SG&nbsp;(Ours)&nbsp;w/&nbsp;iBOT</b></td><td align="center"></td><td align="center"></td><td align="center">84.57</td><td align="center">89.57</td><td align="center">81.26</td><td align="center">89.44</td><td align="center">77.12</td><td align="center">83.79</td><td align="center">77.79</td><td align="center">81.07</td><td align="center"><b>97.45</b></td><td align="center"><b>98.56</b></td></tr>
  </tbody>
</table>

## Experimental Setup

### Benchmarks

| Dataset | Split | Config | Path |
|:--|:--|:--|:--|
| CIFAR-100 | 10 tasks × 10 classes | `cifar100_10-10` | `$DATA_ROOT/cifar100` (auto-downloaded) |
| ImageNet-100 | 10 tasks × 10 classes | `imagenet100_10-10` | `$DATA_ROOT/imagenet` (splits in `dataset_reqs/`) |
| ImageNet-1K | 10 tasks × 100 classes | `imagenet1000_100-100` | `$DATA_ROOT/imagenet1000` (ILSVRC 2012) |
| CUB-200 | 10 tasks × 20 classes | `cub200_20-20` | `$DATA_ROOT/cub200` (CUB-200-2011) |

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=1.13`, `torchvision`, `hydra-core`, `timm`, `open_clip_torch`

## Running

Set `DATA_ROOT` to your dataset root and select a GPU via `CUDA_VISIBLE_DEVICES`.

```bash
# CIFAR-100
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cifar100.sh

# ImageNet-100
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet100.sh

# ImageNet-1K
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet1000.sh

# CUB-200
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cub200.sh
```
