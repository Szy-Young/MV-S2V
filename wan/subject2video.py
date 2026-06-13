# Copyright 2024-2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import json
import logging
import math
import os
import random
import sys
import types
from contextlib import contextmanager
from functools import partial

import torch
import torch.cuda.amp as amp
import torch.distributed as dist
from tqdm import tqdm
import torchvision.transforms.functional as TF

from .distributed.fsdp import shard_model
from .modules.model import WanModel
from .modules.t5 import T5EncoderModel
from .modules.vae import WanVAE
from .utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


class WanS2V:

    def __init__(
        self,
        config,
        checkpoint_dir,
        phantom_ckpt,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        rpe_mode="vanilla"
    ):
        r"""
        Initializes the MV-S2V (Multi-View Subject-to-Video) generation pipeline.

        Args:
            config (EasyDict):
                Object containing model parameters initialized from config.py
            checkpoint_dir (`str`):
                Path to directory containing model checkpoints
            phantom_ckpt (`str`):
                Path of the MV-S2V DiT checkpoint
            device_id (`int`, *optional*, defaults to 0):
                Id of target GPU device
            rank (`int`, *optional*, defaults to 0):
                Process rank for distributed training
            t5_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for T5 model
            dit_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for DiT model
            use_usp (`bool`, *optional*, defaults to False):
                Enable distribution strategy of USP.
            t5_cpu (`bool`, *optional*, defaults to False):
                Whether to place T5 model on CPU. Only works without t5_fsdp.
            rpe_mode (`str`, *optional*, defaults to "vanilla"):
                RoPE position encoding mode for multi-view reference images.
                Options: "vanilla", "ss_rope", "ts_rope"
        """
        self.device = torch.device(f"cuda:{device_id}")
        self.config = config
        self.rank = rank
        self.t5_cpu = t5_cpu
        self.rpe_mode = rpe_mode

        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype

        shard_fn = partial(shard_model, device_id=device_id)
        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device('cpu'),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=shard_fn if t5_fsdp else None)

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = WanVAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint),
            device=self.device)

        self.model = WanModel(
            dim=config.dim,
            ffn_dim=config.ffn_dim,
            freq_dim=config.freq_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            window_size=config.window_size,
            qk_norm=config.qk_norm,
            cross_attn_norm=config.cross_attn_norm,
            eps=config.eps)

        # Load checkpoint
        logging.info(f"Creating WanModel from {phantom_ckpt}")
        if phantom_ckpt.endswith('.pth'):
            logging.info(f"Loading checkpoint.")
            state = torch.load(phantom_ckpt, map_location=self.device)
            logging.info(f"Loading state dict.")
            self.model.load_state_dict(state, strict=False)
        else:
            from safetensors.torch import load_file

            def load_custom_sharded_weights(model_dir, base_name, device="cpu"):
                index_path = f"{model_dir}/{base_name}.safetensors.index.json"
                with open(index_path, "r") as f:
                    index = json.load(f)
                weight_map = index["weight_map"]
                shard_files = set(weight_map.values())
                state_dict = {}
                for shard_file in shard_files:
                    shard_path = f"{model_dir}/{shard_file}"
                    shard_state = load_file(shard_path)
                    shard_state = {k: v.to(device) for k, v in shard_state.items()}
                    state_dict.update(shard_state)
                return state_dict

            if os.path.exists(f"{phantom_ckpt}.safetensors.index.json"):
                model_dir, base_name = os.path.dirname(phantom_ckpt), os.path.basename(phantom_ckpt)
                state = load_custom_sharded_weights(model_dir, base_name, self.device)
            elif os.path.exists(f"{phantom_ckpt}.safetensors"):
                state = load_file(f"{phantom_ckpt}.safetensors")
            else:
                raise ValueError(f"Checkpoint file not found for {phantom_ckpt}!")

            missing_keys, unexpected_keys = self.model.load_state_dict(state, strict=False)
            all_keys = [i for i, _ in self.model.named_parameters()]
            num_updated_keys = len(all_keys) - len(missing_keys)
            num_unexpected_keys = len(unexpected_keys)
            num_all_keys = len(all_keys)
            logging.info(
                f"{num_updated_keys} / {num_all_keys} parameters are loaded from {phantom_ckpt}. "
                f"{num_unexpected_keys} parameters are unexpected."
            )

        self.model.eval().requires_grad_(False)

        if use_usp:
            from xfuser.core.distributed import \
                get_sequence_parallel_world_size

            from .distributed.xdit_context_parallel import (usp_attn_forward,
                                                            usp_dit_forward)
            for block in self.model.blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)
            self.model.forward = types.MethodType(usp_dit_forward, self.model)
            self.sp_size = get_sequence_parallel_world_size()
        else:
            self.sp_size = 1

        if dist.is_initialized():
            dist.barrier()
        if dit_fsdp:
            self.model = shard_fn(self.model)
        else:
            self.model.to(self.device)

        self.sample_neg_prompt = config.sample_neg_prompt

    def get_vae_latents(self, ref_images, device):
        ref_vae_latents = []
        for ref_image in ref_images:
            ref_image = TF.to_tensor(ref_image).sub_(0.5).div_(0.5).to(self.device)
            img_vae_latent = self.vae.encode([ref_image.unsqueeze(1)])
            ref_vae_latents.append(img_vae_latent[0])

        return torch.cat(ref_vae_latents, dim=1)

    def get_rpe_vanilla(self, seq_len, ref_len):
        """Vanilla RoPE: reference views get sequential temporal positions after video frames."""
        tpe = torch.arange(seq_len + ref_len).long()
        hpe = torch.zeros(seq_len + ref_len).long()
        wpe = torch.zeros(seq_len + ref_len).long()
        return tpe, hpe, wpe

    def get_rpe_ss_rope(self, seq_len, ref_len, height, width):
        """SS-RoPE: reference views positioned at spatial width offsets (Spatial-Shift RoPE)."""
        tpe = torch.cat([
            torch.arange(seq_len),
            torch.tensor([seq_len, seq_len, seq_len, seq_len, seq_len + 1])
        ]).long()
        hpe = torch.cat([
            torch.zeros(seq_len),
            torch.arange(0, 4 * height, height),
            torch.zeros(1)
        ]).long()
        wpe = torch.cat([
            torch.zeros(seq_len),
            torch.arange(0, 4 * width, width),
            torch.zeros(1)
        ]).long()
        if ref_len == 4:
            tpe = tpe[:-1]
            hpe = hpe[:-1]
            wpe = wpe[:-1]
        return tpe, hpe, wpe

    def get_rpe_ts_rope(self, seq_len, ref_len):
        """TS-RoPE: reference views shifted away from video in temporal dimension (Time-Shift RoPE)."""
        shift = 10
        tpe, hpe, wpe = self.get_rpe_vanilla(seq_len, ref_len)
        tpe[-ref_len:] += (shift - 1)
        if ref_len == 5:
            tpe[-1] = seq_len - 1 + 2 * shift
        return tpe, hpe, wpe

    def generate(self,
                 input_prompt,
                 ref_images,
                 size=(1280, 720),
                 frame_num=81,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=50,
                 guide_scale_img=5.0,
                 guide_scale_text=7.5,
                 n_prompt="",
                 seed=-1,
                 offload_model=True,
                 view_number=-1):
        r"""
        Generates video frames from text prompt and multi-view reference images.

        Args:
            input_prompt (`str`):
                Text prompt for content generation
            ref_images ([`PIL.Image`]):
                Reference images for subject generation (multi-view).
            size (tuple[`int`], *optional*, defaults to (1280, 720)):
                Controls video resolution, (width, height).
            frame_num (`int`, *optional*, defaults to 81):
                How many frames to sample. The number should be 4n+1
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter.
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 50):
                Number of diffusion sampling steps.
            guide_scale_img (`float`, *optional*, defaults to 5.0):
                Classifier-free guidance scale for reference images.
            guide_scale_text (`float`, *optional*, defaults to 7.5):
                Classifier-free guidance scale for text.
            n_prompt (`str`, *optional*, defaults to ""):
                Negative prompt. If not given, use `config.sample_neg_prompt`
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed.
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM.
            view_number (`int`, *optional*, defaults to -1):
                Number of reference views to use. -1 means use all.

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, N, H, W)
        """
        # Encode reference images to VAE latents
        ref_latent = self.get_vae_latents(ref_images, self.device)

        # Construct RoPE position indicators
        seq_len = frame_num // self.vae_stride[0] + 1
        ref_len = ref_latent.shape[1]
        height = size[1] // (self.vae_stride[1] * self.patch_size[1])
        width = size[0] // (self.vae_stride[2] * self.patch_size[2])

        if self.rpe_mode == "vanilla":
            tpe, hpe, wpe = self.get_rpe_vanilla(seq_len, ref_len)
        elif self.rpe_mode == "ss_rope":
            tpe, hpe, wpe = self.get_rpe_ss_rope(seq_len, ref_len, height, width)
        elif self.rpe_mode == "ts_rope":
            tpe, hpe, wpe = self.get_rpe_ts_rope(seq_len, ref_len)
        else:
            raise ValueError(f"Unknown rpe_mode: {self.rpe_mode}")

        # Varying number of views
        if view_number > 0:
            if ref_len == 5:
                ref_latent = torch.cat([
                    ref_latent[:, :(view_number)],
                    ref_latent[:, -1:]
                ], 1)
                ref_latent_neg = torch.zeros_like(ref_latent)
                tpe = torch.cat([tpe[:seq_len], tpe[seq_len:(seq_len + view_number)], tpe[-1:]])
                hpe = torch.cat([hpe[:seq_len], hpe[seq_len:(seq_len + view_number)], hpe[-1:]])
                wpe = torch.cat([wpe[:seq_len], wpe[seq_len:(seq_len + view_number)], wpe[-1:]])
                ref_len = view_number + 1
            else:
                ref_latent = ref_latent[:, :(view_number)]
                ref_latent_neg = torch.zeros_like(ref_latent)
                tpe = torch.cat([tpe[:seq_len], tpe[seq_len:(seq_len + view_number)]])
                hpe = torch.cat([hpe[:seq_len], hpe[seq_len:(seq_len + view_number)]])
                wpe = torch.cat([wpe[:seq_len], wpe[seq_len:(seq_len + view_number)]])
                ref_len = view_number
        else:
            ref_latent_neg = torch.zeros_like(ref_latent)

        F = frame_num
        target_shape = (self.vae.model.z_dim, (F - 1) // self.vae_stride[0] + 1 + ref_latent.shape[1],
                        size[1] // self.vae_stride[1],
                        size[0] // self.vae_stride[2])

        seq_len = math.ceil((target_shape[2] * target_shape[3]) /
                            (self.patch_size[1] * self.patch_size[2]) *
                            target_shape[1] / self.sp_size) * self.sp_size

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt
        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder(input_prompt, self.device)[0]
            context_null = self.text_encoder(n_prompt, self.device)[0]
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder(input_prompt, torch.device('cpu'))[0].to(self.device)
            context_null = self.text_encoder(n_prompt, torch.device('cpu'))[0].to(self.device)

        noise = torch.randn(
            target_shape[0],
            target_shape[1],
            target_shape[2],
            target_shape[3],
            dtype=torch.float32,
            device=self.device,
            generator=seed_g
        )

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        # evaluation mode
        with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():

            if sample_solver == 'unipc':
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sample_scheduler.set_timesteps(
                    sampling_steps, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps
            else:
                raise NotImplementedError("Unsupported solver.")

            # sample videos
            latent = noise

            arg_it = {'context': context, 'seq_len': seq_len, 'y': ref_latent}
            arg_i = {'context': context_null, 'seq_len': seq_len, 'y': ref_latent}
            arg_null = {'context': context_null, 'seq_len': seq_len, 'y': ref_latent_neg}

            for _, t in enumerate(tqdm(timesteps)):

                timestep = [t]
                timestep = torch.stack(timestep)

                self.model.to(self.device)
                # Three-way classifier-free guidance
                pos_it = self.model(
                    torch.cat([latent[:, :-ref_latent.shape[1]], ref_latent], dim=1),
                    t=timestep, tpe=tpe, hpe=hpe, wpe=wpe, **arg_it
                )
                pos_i = self.model(
                    torch.cat([latent[:, :-ref_latent.shape[1]], ref_latent], dim=1),
                    t=timestep, tpe=tpe, hpe=hpe, wpe=wpe, **arg_i
                )
                neg = self.model(
                    torch.cat([latent[:, :-ref_latent_neg.shape[1]], ref_latent_neg], dim=1),
                    t=timestep, tpe=tpe, hpe=hpe, wpe=wpe, **arg_null
                )

                # Three-way CFG: image guidance + text guidance
                noise_pred = neg + guide_scale_img * (pos_i - neg) + guide_scale_text * (pos_it - pos_i)

                temp_x0 = sample_scheduler.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=seed_g)[0]
                latent = temp_x0.squeeze(0)

            x0 = latent
            x0 = x0[:, :-ref_latent.shape[1]]

            if offload_model:
                self.model.cpu()
            if self.rank == 0:
                videos = self.vae.decode([x0])

        del noise, latent
        del sample_scheduler
        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        return videos[0] if self.rank == 0 else None
