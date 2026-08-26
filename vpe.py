import torch
from torch import nn
from einops import rearrange
from skimage import io, color
import skimage
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
import face_alignment
from torchvision.transforms.functional import to_pil_image
from ethxgaze import gaze_network


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.scale = dim ** -0.5

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x)
        q, k, v = rearrange(qkv, 'b n (qkv h d) -> qkv b h n d', qkv=3, h=h)

        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale

        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, float('-inf'))
            del mask

        attn = dots.softmax(dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads))),
                Residual(PreNorm(dim, FeedForward(dim, mlp_dim)))
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x


class VisualPerceptionEncoder(nn.Module):
    def __init__(self, image_size=224, patch_size=7, num_classes=10, channels=512,
                 dim=1024, depth=6, heads=8, mlp_dim=2048):
        super().__init__()
        assert image_size % patch_size == 0, 'image dimensions must be divisible by the patch size'

        self.AppearanceEncoder = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features_SRM = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        num_patches = (7 // patch_size) ** 2
        patch_dim = channels * patch_size ** 2
        patch_dim_srm = 28 * 28 * 64

        self.patch_size = patch_size
        self.dim = dim
        self.patch_to_embedding = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = Transformer(dim, depth, heads, mlp_dim)
        self.cls_token_rm = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer_srm = Transformer(dim, 3, heads, mlp_dim)
        self.patchsrm_to_embedding = nn.Linear(patch_dim_srm, dim)
        self.GazeAdapter = nn.Linear(2, dim)  # gaze projection
        self.to_cls_token = nn.Identity()

        self.GazeEstimator = gaze_network()

        self.mlp_head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(dim, 11)
        )
        self.mlp_head_dec = nn.Sequential(
            nn.ReLU(),
            nn.Linear(dim, 2)
        )
        self.gaze_pro = nn.Linear(dim, 768)

    def forward(self, img_ori, image_gaze, mask=None):
        p = self.patch_size 
        # print(img_ori_nor.shape)
        
        pre_trained_model_path = '/home/zyn/disk1/FaceManipulationDetection/deepfake/DFA_DFD_baseline/ablation/gaze_estimator/ETH-XGaze/ckpt/epoch_24_ckpt.pth.tar'

        ckpt = torch.load(pre_trained_model_path)
        self.GazeEstimator.load_state_dict(ckpt['model_state'], strict=True)  # load the pre-trained model
        self.GazeEstimator.cuda()
        self.GazeEstimator.eval()

        for param in self.GazeEstimator.parameters():
            param.requires_grad = False

        gaze_emb = self.GazeEstimator(image_gaze)
        gaze_emb_ada = self.GazeAdapter(gaze_emb)  # b,1024
        #print( batch_targ_left_gaze_align.shape)
        gaze_emb_ada = gaze_emb_ada.unsqueeze(1)
        
        gaze_emb_ada_pro = self.gaze_pro(gaze_emb_ada)
    
        app_emb = self.AppearanceEncoder(img_ori)
        app_emb_pat = rearrange(app_emb, 'b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=p, p2=p)
        app_emb_pat = self.patch_to_embedding(app_emb_pat)
        self.pos_embedding = nn.Parameter(torch.randn(app_emb.shape[0], 3, self.dim)).cuda()

        app_gaze = torch.cat((app_emb_pat, gaze_emb_ada), dim=1)
        cls_tokens = self.cls_token.expand(app_emb.shape[0], -1, -1)
        app_gaze_cls = torch.cat((cls_tokens, app_gaze), 1)
        shape = app_emb.shape[0]  # batchsize number

        # print( 'batch_label.shape',    batch_label.shape )
        app_gaze_cls += self.pos_embedding[0:shape]
        #print(self.pos_embedding[0:shape].shape)
        app_gaze_fusion = self.transformer(app_gaze_cls, mask)
        app_gaze_fusion_cls = self.to_cls_token(app_gaze_fusion[:, 0])

        return app_gaze_fusion_cls, gaze_emb_ada_pro

      