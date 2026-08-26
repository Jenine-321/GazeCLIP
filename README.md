# GazeCLIP: Gaze-Guided CLIP with Adaptive-Enhanced Fine-Grained Language Prompt for Deepfake Attribution and Detection
</div>
<div align="center">
  <a href="https://arxiv.org/abs/2603.29295">
    GazeCLIP: Gaze-Guided CLIP with Adaptive-Enhanced Fine-Grained Language Prompt for Deepfake Attribution and Detection
  </a>
</div>

## Abstract
The challenge of tracing the source attribution and
authenticity of forged faces has attracted significant attention.
Current deepfake attribution or deepfake detection works tend to
exhibit poor generalization to novel generative methods due to the
limited exploration in visual modalities alone. They tend to assess
the attribution or detection performance of models on unseen
advanced generators, coarsely, and fail to consider the synergy of
the two tasks. To this end, we propose a novel gaze-guided CLIP
with adaptive-enhanced fine-grained language prompts for finegrained
deepfake attribution and detection (DFAD). Specifically,
we conduct a novel and fine-grained benchmark to evaluate
the DFAD performance of networks on novel generators like
diffusion and flow models. Additionally, we introduce a gazeaware
model based on CLIP, namely GazeCLIP, which enhances
the generalization to unseen face forgery attacks. Built upon the
novel observation of significant distribution differences between
pristine and forged gaze embeddings, and the preservation
distinction of the target gaze in GAN and diffusion-synthesized
facial images, we design a visual perception encoder (VPE) to
employ the inherent gaze differences to mine global forgery
embeddings across appearance and gaze domains. We propose
a gaze-aware image encoder (GIE) that fuses forgery gaze
prompts extracted via a gaze encoder with common forged image
embeddings to capture general attribution patterns, allowing
features to be transformed into a more stable and common
DFAD feature space. We build a language refinement encoder
(LRE) to generate dynamically enhanced language embeddings
via an adaptive-enhanced word selector (AWS) for precise visionlanguage 
matching. The plug-and-play AWS can be applied to
any transformer-based language models with a slight growth in parameters and computational cost. Extensive experiments on
our benchmark show that our model outperforms the state-of-the-
art by 6.56% ACC and 5.32% AUC in average performance
under the attribution and detection settings, respectively



## Environmental requirements

- Python version：3.10.16  CUDA version: 11.7
- Dependent libraries：
  - torch=2.0.1+cu117
  - scikit-image=0.25.2
  - scikit-learn=1.6.1
  - scipy==1.15.3
  - tokenizers==0.20.3
  - torchvision=0.15.2+cu117
  - transformers==4.46.3
  - numpy==1.26.4
  - peft=0.4.0

## Install packages
```bash
git clone https://github.com/Jenine-321/GazeCLIP.git
cd GazeCLIP
conda create -n GazeCLIP python=3.10.16
conda activate GazeCLIP

conda install pytorch==2.0.1 torchvision==0.15.2 -c pytorch 

pip install -r requirements.txt
```





## Train
```bash
python train_gazeclip.py
```
## Evaluate
```bash
python test_unseen_dfa_gazeclip.py
python test_unseen_dfd_gazeclip.py
```
## Citation
If you find this work useful for your research, please consider citing the following:
```bibtex
@article{zhang2026gazeclip,
  title={GazeCLIP: Gaze-Guided CLIP with Adaptive-Enhanced Fine-Grained Language Prompt for Deepfake Attribution and Detection},
  author={Zhang, Yaning and Shen, Linlin and Yu, Zitong and Ma, Chunjie and Gao, Zan},
  journal={arXiv preprint arXiv:2603.29295},
  year={2026}
}

```
