import copy
import math
import logging

import torch
import torch.nn as nn
import numpy as np

from torch.nn import Linear, Dropout, Softmax, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage

from os.path import join as pjoin

from .modeling_resnet import ResNetV2
import models.configs as configs


# ---------------------------------------
# Attention
# ---------------------------------------

class Attention(nn.Module):
    def __init__(self, config, vis):
        super().__init__()
        self.vis = vis
        self.num_attention_heads = config.transformer['num_heads']  # d_model
        self.attention_head_size = int(config.hidden_size / self.num_attention_heads)  # d_model / num_head
        self.all_head_size = self.num_attention_heads * self.attention_head_size  # = d_model

        # W_q, W_k, W_v are linear mapping of the size of (d_model, d_model).
        self.query = Linear(config.hidden_size, self.all_head_size)
        self.key = Linear(config.hidden_size, self.all_head_size)
        self.value = Linear(config.hidden_size, self.all_head_size)

        # out layer is also (d_model, d_model)
        self.out = Linear(self.all_head_size, config.hidden_size)

        # dropout
        self.attn_dropout = Dropout(config.transformer['attention_dropout_rate'])  # for attention weights
        self.proj_dropout = Dropout(config.transformer['attention_dropout_rate'])  # for attention output

        self.softmax = Softmax(dim = -1)

    def transpose_for_scores(self, x):
        # x.size (B, N, D) -> x.size()[:-1] (B, N) -> + (H, d) = (B, N, H, d)
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        # (B, N, H, d) → (B, H, N, d)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        # Q, K, V, (B, N, D)
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        # divide Q, K, V into heads, (B, H, N, d)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # (B, H, N, d) * (B, H, d, N) = (B, H, N, N)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)  # scale factor
        attention_probs = self.softmax(attention_scores)
        # vis == True: visualize, vis == False: training or inference
        weights = attention_probs if self.vis else None
        attention_probs = self.attn_dropout(attention_probs)

        # (B, H, N, N) * (B, H, N, d) = (B, H, N, d)
        context_layer = torch.matmul(attention_probs, value_layer)
        # (B, H, N, d) -> (B, N, H, d)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # (B, N) + (D,) = (B, N, D)
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)  # (,): int -> tuple
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)

        return attention_output, weights


# ---------------------------------------
# MLP (FNN in Encoder)
# ---------------------------------------

# define activation function
def swish(x):
    return x * torch.sigmoid(x)


# ACT2FN dict provides multiple activation function for different usage.
ACT2FN = {"gelu": torch.nn.functional.gelu, "relu": torch.nn.functional.relu, "swish": swish}

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # (B, N, D) -> (B, N, mlp_dim) -> (B, N, D)
        self.fc1 = Linear(config.hidden_size, config.transformer['mlp_dim'])
        self.fc2 = Linear(config.transformer['mlp_dim'], config.hidden_size)
        self.act_fn = ACT2FN['gelu']
        self.dropout = Dropout(config.transformer['dropout_rate'])

        # weights: xavier uniform random, bias: normal random
        nn.init.xavier_uniform_(self.fc1.weight)  # '_' means in-place operation
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# ---------------------------------------
# Embeddings
# ---------------------------------------

# Construct the embeddings from patch and position embeddings.
class Embeddings(nn.Module):
    def __init__(self, config, img_size, in_channels=3):
        super().__init__()
        self.hybrid = None
        img_size = _pair(img_size)  # _pair(x) -> (x, x)

        # CNN + ViT hybrid or Just ViT
        if config.patches.get('grid') is not None:
            grid_size = config.patches['grid']
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid = True
        else:
            patch_size = _pair(config.patches['size'])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units = config.resnet.num_layers,
                                         width_factor = config.resnet.width_factor)
            in_channels = self.hybrid_model.width * 16

        # Convolution: (B, C, H, W) -> (B, D, H/P, W/P). patches -> embedding vectors
        self.patch_embeddings = Conv2d(in_channels = in_channels,
                                       out_channels = config.hidden_size,
                                       kernel_size = patch_size,
                                       stride = patch_size)

        # nn.parameters() registers this tensor as learnable model parameters
        # initialize all position embeddings as 0-vector: (1, N + 1, D)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches + 1, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer['dropout_rate'])

    def forward(self, x):
        B = x.shape[0]
        # (1, 1, D) -> (B, 1, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)

        if self.hybrid:
            x = self.hybrid_model(x)

        x = self.patch_embeddings(x)
        # (B, D, H/P, W/P) -> (B, D, (H/P) × (W/P)) = (B, D, N)
        x = x.flatten(2)  # flatten(2) means merge all dims after 2
        x = x.transpose(-1, -2)  # (B, N, D)

        # merge cls and patch tokens: (B, 1, D) + (B, N, D) -> (B, N + 1, D)
        x = torch.cat((cls_tokens, x), dim = 1)

        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)
        return embeddings


# ---------------------------------------
# Block
# ---------------------------------------

def np2th(weights, conv=False):
    if conv:
        weights = weights.transpose([3, 2, 0, 1])  # Possibly convert (H, W, I, O) to (O, I, H, W)
    return torch.from_numpy(weights)


ATTENTION_Q = 'MultiHeadDotProductAttention_1/query'
ATTENTION_K = 'MultiHeadDotProductAttention_1/key'
ATTENTION_V = 'MultiHeadDotProductAttention_1/value'
ATTENTION_OUT = 'MultiHeadDotProductAttention_1/out'
FC_0 = "MlpBlock_3/Dense_0"
FC_1 = "MlpBlock_3/Dense_1"
ATTENTION_NORM = "LayerNorm_0"
MLP_NORM = "LayerNorm_2"

# NumPy pre-training weights to pytorch tensor
class Block(nn.Module):
    def __init__(self, config, vis):
        super().__init__()
        self.hidden_size = config.hidden_size

        # attention input size: (B, N, D)
        self.attention_norm = LayerNorm(config.hidden_size, eps=1e-6)
        # fnn input size: (B, N, D)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=1e-6)

        self.ffn = MLP(config)
        self.attn = Attention(config, vis)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h  # ResNet

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h  # ResNet
        return x, weights

    def load_from(self, weights, n_block):
        ROOT = f'Transformer/encoderblock_{n_block}'
        with torch.no_grad():
            # weight shape = (out_dim, in_dim), so need to transpose
            query_weight = np2th(weights[pjoin(ROOT, ATTENTION_Q, 'kernel')]).view(self.hidden_size, self.hidden_size).t()
            key_weight = np2th(weights[pjoin(ROOT, ATTENTION_K, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            value_weight = np2th(weights[pjoin(ROOT, ATTENTION_V, "kernel")]).view(self.hidden_size, self.hidden_size).t()
            out_weight = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "kernel")]).view(self.hidden_size, self.hidden_size).t()

            # (D, 1) or (1, D) -> (D,)
            query_bias = np2th(weights[pjoin(ROOT, ATTENTION_Q, "bias")]).view(-1)
            key_bias = np2th(weights[pjoin(ROOT, ATTENTION_K, "bias")]).view(-1)
            value_bias = np2th(weights[pjoin(ROOT, ATTENTION_V, "bias")]).view(-1)
            out_bias = np2th(weights[pjoin(ROOT, ATTENTION_OUT, "bias")]).view(-1)

            # load attention parameters into model
            self.attn.query.weight.copy_(query_weight)
            self.attn.key.weight.copy_(key_weight)
            self.attn.value.weight.copy_(value_weight)
            self.attn.out.weight.copy_(out_weight)
            self.attn.query.bias.copy_(query_bias)
            self.attn.key.bias.copy_(key_bias)
            self.attn.value.bias.copy_(value_bias)
            self.attn.out.bias.copy_(out_bias)

            # load FFN parameters into model
            mlp_weight_0 = np2th(weights[pjoin(ROOT, FC_0, "kernel")]).t()
            mlp_weight_1 = np2th(weights[pjoin(ROOT, FC_1, "kernel")]).t()
            mlp_bias_0 = np2th(weights[pjoin(ROOT, FC_0, "bias")]).view(-1)
            mlp_bias_1 = np2th(weights[pjoin(ROOT, FC_1, "bias")]).view(-1)

            self.ffn.fc1.weight.copy_(mlp_weight_0)
            self.ffn.fc2.weight.copy_(mlp_weight_1)
            self.ffn.fc1.bias.copy_(mlp_bias_0)
            self.ffn.fc2.bias.copy_(mlp_bias_1)

            # load LN parameters into model (LN is also learnable)
            self.attention_norm.weight.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "scale")]))
            self.attention_norm.bias.copy_(np2th(weights[pjoin(ROOT, ATTENTION_NORM, "bias")]))
            self.ffn_norm.weight.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "scale")]))
            self.ffn_norm.bias.copy_(np2th(weights[pjoin(ROOT, MLP_NORM, "bias")]))


# ---------------------------------------
# Encoder
# ---------------------------------------

class Encoder(nn.Module):
    def __init__(self, config, vis):
        super().__init__()
        self.vis = vis
        self.encoder_norm = LayerNorm(config.hidden_size, eps=1e-6)
        self.layer = nn.ModuleList([
            Block(config, vis)
            for _ in range(config.transformer['num_layers'])
        ])

    def forward(self, hidden_states):
        attn_weights = []
        for layer_block in self.layer:
            hidden_states, weights = layer_block(hidden_states)
            if self.vis:
                attn_weights.append(weights)
        encoded = self.encoder_norm(hidden_states)
        return encoded, attn_weights


# ---------------------------------------
# Transformer
# ---------------------------------------

class Transformer(nn.Module):
    def __init__(self, config, img_size, vis):
        super().__init__()
        self.embeddings = Embeddings(config, img_size=img_size)
        self.encoder = Encoder(config, vis)

    def forward(self, input_ids):
        embedding_output = self.embeddings(input_ids)
        encoded, attn_weights = self.encoder(embedding_output)
        return encoded, attn_weights


# ---------------------------------------
# Vision Transformer
# ---------------------------------------

logger = logging.getLogger(__name__)

class VisionTransformer(nn.Module):
    # zero_head=True means the parameters of MLP_head are initialized as 0, for fine-tuning
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=True):
        super().__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.classifier = config.classifier

        self.transformer = Transformer(config, img_size, vis)
        # CLS token: (B, D) -> (B, num_classes), it will be logits-vector
        self.head = Linear(config.hidden_size, num_classes)

    def forward(self, x, labels=None):
        x, attn_weights = self.transformer(x)
        # x: (B, N + 1, D) -> x[:, 0]: = x[:, 0, :] = (B, D)
        logits = self.head(x[:, 0])

        if labels is not None:
            # training
            loss_fct = nn.CrossEntropyLoss()
            # logits.view(-1, self.num_classes) ensures that there are two dim totally, and 2nd is num_classes.
            loss = loss_fct(logits.view(-1, self.num_classes), labels.view(-1))
            return loss
        else:
            # inference
            return logits, attn_weights

    def load_from(self, weights):
        with torch.no_grad():
            if self.zero_head:
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)
            else:
                self.head.weight.copy_(np2th(weights['head/kernel']).t())
                self.head.bias.copy_(np2th(weights["head/bias"]).t())

            # load transformer parameters
            self.transformer.embeddings.patch_embeddings.weight.copy_(np2th(weights["embedding/kernel"], conv=True))
            self.transformer.embeddings.patch_embeddings.bias.copy_(np2th(weights["embedding/bias"]))
            self.transformer.embeddings.cls_token.copy_(np2th(weights["cls"]))
            self.transformer.encoder.encoder_norm.weight.copy_(np2th(weights["Transformer/encoder_norm/scale"]))
            self.transformer.encoder.encoder_norm.bias.copy_(np2th(weights["Transformer/encoder_norm/bias"]))

            # load position embedding parameters
            posemb = np2th(weights["Transformer/posembed_input/pos_embedding"])
            posemb_new = self.transformer.embeddings.position_embeddings
            if posemb.size() == posemb_new.size():
                # N_old == N_new and D_old == D_new, we can load directly.
                self.transformer.embeddings.position_embeddings.copy_(posemb)
            else:
                # if not, we can't load directly.
                logger.info(f"load_pretrained: resized variant: {posemb.size()} to {posemb_new.size()}")  # write it into log
                ntok_new = posemb_new.size(1)  # num(tokens)

                # extract patch pos embeddings
                if self.classifier == 'token':
                    posemb_tok = posemb[:, :1]  # CLS pos emb: (1, 1, D)
                    posemb_grid = posemb[:, 1:]  # patch pos emb: (1, N_old, D)
                    ntok_new -= 1
                else:
                    posemb_tok = posemb[:, :0]  # no CLS
                    posemb_grid = posemb  # (1, N_old, D)
                posemb_grid = posemb_grid.squeeze(0)  # -> (N_old, D)

                gs_old = int(np.sqrt(len(posemb_grid)))  # grid_size_old = sqrt(N_old)
                gs_new = int(np.sqrt(ntok_new))  # grid_size_new = sqrt(N_new)
                print(f"load_pretrained: grid-size from {gs_old} to {gs_new}")
                posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)  # (N_old, D) -> (gs_old, gs_old, D)

                # interpolation to change from N_old to N_new
                zoom = (gs_new / gs_old, gs_new / gs_old, 1)  # scale ratio
                # (gs_old, gs_old, D) -> (gs_new, gs_new, D)
                posemb_grid = ndimage.zoom(posemb_grid, zoom, order=1)  # order=1 means Linear interpolation.
                posemb_grid = posemb_grid.reshape(1, gs_new * gs_new, -1)  # (gs_new, gs_new, D) -> (1, N_new, D)

                # concatenate cls and patch position embeddings back to a tensor
                posemb = np.concatenate([posemb_tok, posemb_grid], axis=1)
                self.transformer.embeddings.position_embeddings.copy_(np2th(posemb))

            # load all Encoder blocks' parameters
            # named_children: return submodules below the module
            for bname, block in self.transformer.encoder.named_children():  # traverse all blocks in Encoder
                for uname, unit in block.named_children():  # traverse all units in every block
                    unit.load_from(weights, n_block = uname)

            if self.transformer.embeddings.hybrid:
                self.transformer.embeddings.hybrid_model.root.conv.weight.copy_(np2th(weights["conv_root/kernel"], conv=True))
                gn_weight = np2th(weights["gn_root/scale"]).view(-1)
                gn_bias = np2th(weights["gn_root/bias"]).view(-1)
                self.transformer.embeddings.hybrid_model.root.gn.weight.copy_(gn_weight)
                self.transformer.embeddings.hybrid_model.root.gn.bias.copy_(gn_bias)

                for bname, block in self.transformer.embeddings.hybrid_model.body.named_children():
                    for uname, unit in block.named_children():
                        unit.load_from(weights, n_block=bname, n_unit=uname)

CONFIGS = {
    'ViT-B_16': configs.get_b16_config(),
    'ViT-B_32': configs.get_b32_config(),
    'ViT-L_16': configs.get_l16_config(),
    'ViT-L_32': configs.get_l32_config(),
    'ViT-H_14': configs.get_h14_config(),
    'R50-ViT-B_16': configs.get_r50_b16_config(),
    'testing': configs.get_testing(),
}