#!/bin/bash
# MV-S2V Inference Script
# Usage: bash infer.sh

# ============ Configuration ============
# Paths (modify these to match your setup)
WAN_CKPT="/opt/dlami/nvme/ziyang/models/Wan2.1-T2V-14B"                    # Base model checkpoint directory
DIT_CKPT="/opt/dlami/nvme/ziyang/MV-S2V/checkpoints/diffusion_pytorch_model"  # MV-S2V checkpoint

# Generation parameters
NUM_FRAMES=121
FPS=24
WIDTH=640
HEIGHT=640
RPE_MODE="ts_rope"    # Options: vanilla, ss_rope, ts_rope
CFG_SCALE=2.5         # Image guidance scale
BASE_SEED=42

# ============ Object-Centric Examples ============

torchrun --nproc_per_node=2 --master-port 14435 generate.py \
    --task s2v-14B \
    --size ${WIDTH}*${HEIGHT} \
    --frame_num ${NUM_FRAMES} \
    --sample_fps ${FPS} \
    --ckpt_dir ${WAN_CKPT} \
    --phantom_ckpt ${DIT_CKPT} \
    --dit_fsdp --t5_fsdp --ulysses_size 2 \
    --ref_image "examples/object_images/box_multi_door_colored/object_0.png,examples/object_images/box_multi_door_colored/object_1.png,examples/object_images/box_multi_door_colored/object_2.png,examples/object_images/box_multi_door_colored/object_3.png" \
    --prompt "The video starts with a small, wooden activity cube with colorful panels and metal locks, topped with a teal plastic handle, sitting on a child's playroom floor with a soft rug and scattered toys in the background. As the camera smoothly orbits around the activity cube, the background gradually reveals a low bookshelf filled with children's books and puzzles on one side, and a painted wall adorned with cheerful animal decals and a cozy reading nook with cushions on the other." \
    --save_file examples/videos/box_multi_door_colored.mp4 \
    --base_seed ${BASE_SEED} \
    --rpe_mode ${RPE_MODE} \
    --sample_guide_scale_img ${CFG_SCALE}

torchrun --nproc_per_node=2 --master-port 14435 generate.py \
    --task s2v-14B \
    --size ${WIDTH}*${HEIGHT} \
    --frame_num ${NUM_FRAMES} \
    --sample_fps ${FPS} \
    --ckpt_dir ${WAN_CKPT} \
    --phantom_ckpt ${DIT_CKPT} \
    --dit_fsdp --t5_fsdp --ulysses_size 2 \
    --ref_image "examples/object_images/schleich_bald_eagle/object_0.png,examples/object_images/schleich_bald_eagle/object_1.png,examples/object_images/schleich_bald_eagle/object_2.png,examples/object_images/schleich_bald_eagle/object_3.png" \
    --prompt "The video starts with a detailed figurine of a bald eagle with wings spread wide, perched on a textured wooden base in a well-lit rustic study room filled with shelves of old leather-bound books and antique globes. As the camera smoothly orbits around the eagle figurine, the background gradually reveals a vintage wooden desk adorned with an old brass lamp, a leather-bound journal, and a dried flower arrangement in a ceramic vase." \
    --save_file examples/videos/schleich_bald_eagle.mp4 \
    --base_seed ${BASE_SEED} \
    --rpe_mode ${RPE_MODE} \
    --sample_guide_scale_img ${CFG_SCALE}


# ============ Human-Object Interaction Examples ============

torchrun --nproc_per_node=2 --master-port 14435 generate.py \
    --task s2v-14B \
    --size ${WIDTH}*${HEIGHT} \
    --frame_num ${NUM_FRAMES} \
    --sample_fps ${FPS} \
    --ckpt_dir ${WAN_CKPT} \
    --phantom_ckpt ${DIT_CKPT} \
    --dit_fsdp --t5_fsdp --ulysses_size 2 \
    --ref_image "examples/object_images/remote_control_toy_car_s-square/object_0.png,examples/object_images/remote_control_toy_car_s-square/object_1.png,examples/object_images/remote_control_toy_car_s-square/object_2.png,examples/object_images/remote_control_toy_car_s-square/object_3.png,examples/human_images/00146.png" \
    --prompt "In a modern living room with a sleek sofa, a geometric-patterned rug, and bright sunlight coming from a large window, a young woman wearing a lavender sweatshirt holds a small red and yellow toy race car in her hands. She smoothly rotates the car, showcasing its vibrant colors and detailed design from various angles. She then looks down at the toy with a gentle smile, clearly delighted by its charming craftsmanship." \
    --save_file examples/videos/remote_control_toy_car_s.mp4 \
    --base_seed ${BASE_SEED} \
    --rpe_mode ${RPE_MODE} \
    --sample_guide_scale_img ${CFG_SCALE}
    
torchrun --nproc_per_node=2 --master-port 14435 generate.py \
    --task s2v-14B \
    --size ${WIDTH}*${HEIGHT} \
    --frame_num ${NUM_FRAMES} \
    --sample_fps ${FPS} \
    --ckpt_dir ${WAN_CKPT} \
    --phantom_ckpt ${DIT_CKPT} \
    --dit_fsdp --t5_fsdp --ulysses_size 2 \
    --ref_image "examples/object_images/soldier_wood_showpiece/object_0.png,examples/object_images/soldier_wood_showpiece/object_1.png,examples/object_images/soldier_wood_showpiece/object_2.png,examples/object_images/soldier_wood_showpiece/object_3.png,examples/human_images/00129.png" \
    --prompt "In a classic living room in front of a cozy fireplace with a decorated mantelpiece, a young man wearing a cream and black striped knit cardigan holds a wooden nutcracker soldier. He gently rotates the nutcracker with both hands, showcasing its detailed blue uniform, furry hat, and painted features, then looks down at the figure with an appreciative smile." \
    --save_file examples/videos/soldier_wood_showpiece.mp4 \
    --base_seed ${BASE_SEED} \
    --rpe_mode ${RPE_MODE} \
    --sample_guide_scale_img ${CFG_SCALE}
