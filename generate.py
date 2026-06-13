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

import argparse
from datetime import datetime
import logging
import os
import random
import sys
import warnings

warnings.filterwarnings('ignore')

import torch
import torch.distributed as dist
from PIL import Image, ImageOps

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
from wan.utils.utils import cache_video, str2bool


def _validate_args(args):
    # Basic check
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    assert args.phantom_ckpt is not None, "Please specify the MV-S2V checkpoint."
    assert args.task in WAN_CONFIGS, f"Unsupported task: {args.task}"

    # The default sampling steps
    if args.sample_steps is None:
        args.sample_steps = 50

    if args.sample_shift is None:
        args.sample_shift = 5.0

    # The default number of frames
    if args.frame_num is None:
        args.frame_num = 81

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(
        0, sys.maxsize)

    # Size check
    assert args.size in SUPPORTED_SIZES[
        args.task], (
        f"Unsupported size {args.size} for task {args.task}, "
        f"supported sizes are: {', '.join(SUPPORTED_SIZES[args.task])}"
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a video from multi-view reference images using MV-S2V"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="s2v-14B",
        choices=list(WAN_CONFIGS.keys()),
        help="The task to run.")
    parser.add_argument(
        "--size",
        type=str,
        default="1280*720",
        choices=list(SIZE_CONFIGS.keys()),
        help="The area (width*height) of the generated video.")
    parser.add_argument(
        "--frame_num",
        type=int,
        default=None,
        help="How many frames to generate. The number should be 4n+1")
    parser.add_argument(
        "--sample_fps",
        type=int,
        default=None,
        help="The fps of the generated video.")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="The path to the base model checkpoint directory.")
    parser.add_argument(
        "--phantom_ckpt",
        type=str,
        default=None,
        help="The path to the MV-S2V checkpoint.")
    parser.add_argument(
        "--offload_model",
        type=str2bool,
        default=None,
        help="Whether to offload the model to CPU after each forward pass.")
    parser.add_argument(
        "--ulysses_size",
        type=int,
        default=1,
        help="The size of the ulysses parallelism in DiT.")
    parser.add_argument(
        "--ring_size",
        type=int,
        default=1,
        help="The size of the ring attention parallelism in DiT.")
    parser.add_argument(
        "--t5_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for T5.")
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        default=False,
        help="Whether to place T5 model on CPU.")
    parser.add_argument(
        "--dit_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for DiT.")
    parser.add_argument(
        "--save_file",
        type=str,
        default=None,
        help="The file to save the generated video to.")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="The text prompt to generate the video from.")
    parser.add_argument(
        "--ref_image",
        type=str,
        default=None,
        help="Comma-separated paths to reference images.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=-1,
        help="The seed for generation.")
    parser.add_argument(
        "--sample_solver",
        type=str,
        default='unipc',
        choices=['unipc'],
        help="The solver used to sample.")
    parser.add_argument(
        "--sample_steps",
        type=int,
        default=None,
        help="The sampling steps.")
    parser.add_argument(
        "--sample_shift",
        type=float,
        default=None,
        help="Sampling shift factor for flow matching schedulers.")
    parser.add_argument(
        "--sample_guide_scale_img",
        type=float,
        default=5.0,
        help="Classifier free guidance scale for reference images.")
    parser.add_argument(
        "--sample_guide_scale_text",
        type=float,
        default=7.5,
        help="Classifier free guidance scale for text.")
    parser.add_argument(
        "--rpe_mode",
        type=str,
        default="vanilla",
        choices=["vanilla", "ss_rope", "ts_rope"],
        help="The RoPE mode for multi-view reference images.")
    parser.add_argument(
        "--view_number",
        type=int,
        default=-1,
        help="The number of reference view images to use. -1 means use all.")

    args = parser.parse_args()
    _validate_args(args)
    return args


def _init_logging(rank):
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)


def load_ref_images(path, size):
    """Load and preprocess reference images with padding to target size."""
    h, w = size[1], size[0]
    ref_paths = path.split(",")
    ref_images = []
    for image_path in ref_paths:
        with Image.open(image_path) as img:
            img = img.convert("RGB")

            # Resize keeping aspect ratio
            img_ratio = img.width / img.height
            target_ratio = w / h

            if img_ratio > target_ratio:
                new_width = w
                new_height = int(new_width / img_ratio)
            else:
                new_height = h
                new_width = int(new_height * img_ratio)

            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Pad to target size
            delta_w = w - img.size[0]
            delta_h = h - img.size[1]
            padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
            new_img = ImageOps.expand(img, padding, fill=(255, 255, 255))
            ref_images.append(new_img)

    return ref_images


def generate(args):
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(rank)

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True
        logging.info(
            f"offload_model is not specified, set to {args.offload_model}.")
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size)
    else:
        assert not (
            args.t5_fsdp or args.dit_fsdp
        ), "t5_fsdp and dit_fsdp are not supported in non-distributed environments."
        assert not (
            args.ulysses_size > 1 or args.ring_size > 1
        ), "context parallel is not supported in non-distributed environments."

    if args.ulysses_size > 1 or args.ring_size > 1:
        assert args.ulysses_size * args.ring_size == world_size, \
            "The number of ulysses_size * ring_size should equal the world size."
        from xfuser.core.distributed import (initialize_model_parallel,
                                             init_distributed_environment)
        init_distributed_environment(
            rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=args.ring_size,
            ulysses_degree=args.ulysses_size,
        )

    cfg = WAN_CONFIGS[args.task]
    if args.ulysses_size > 1:
        assert cfg.num_heads % args.ulysses_size == 0, \
            "`num_heads` must be divisible by `ulysses_size`."

    if args.sample_fps is not None:
        cfg.sample_fps = args.sample_fps

    logging.info(f"Generation job args: {args}")
    logging.info(f"Generation model config: {cfg}")

    if dist.is_initialized():
        base_seed = [args.base_seed] if rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    # Load reference images
    ref_images = load_ref_images(args.ref_image, SIZE_CONFIGS[args.size])

    logging.info("Creating MV-S2V pipeline.")
    wan_s2v = wan.WanS2V(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        phantom_ckpt=args.phantom_ckpt,
        device_id=device,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
        t5_cpu=args.t5_cpu,
        rpe_mode=args.rpe_mode
    )

    logging.info("Generating video ...")
    video = wan_s2v.generate(
        args.prompt,
        ref_images,
        size=SIZE_CONFIGS[args.size],
        frame_num=args.frame_num,
        shift=args.sample_shift,
        sample_solver=args.sample_solver,
        sampling_steps=args.sample_steps,
        guide_scale_img=args.sample_guide_scale_img,
        guide_scale_text=args.sample_guide_scale_text,
        seed=args.base_seed,
        offload_model=args.offload_model,
        view_number=args.view_number)

    if rank == 0:
        if args.save_file is None:
            formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            formatted_prompt = args.prompt.replace(" ", "_").replace("/", "_")[:50]
            args.save_file = f"s2v_{args.size}_{formatted_prompt}_{formatted_time}.mp4"

        os.makedirs(os.path.dirname(os.path.abspath(args.save_file)), exist_ok=True)
        logging.info(f"Saving generated video to {args.save_file}")
        cache_video(
            tensor=video[None],
            save_file=args.save_file,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1))

    logging.info("Finished.")


if __name__ == "__main__":
    args = _parse_args()
    generate(args)
