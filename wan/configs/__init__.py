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

import os

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

from .wan_s2v_14B import s2v_14B

WAN_CONFIGS = {
    's2v-14B': s2v_14B,
}

SIZE_CONFIGS = {
    '720*1280': (720, 1280),
    '1280*720': (1280, 720),
    '480*832': (480, 832),
    '832*480': (832, 480),
    '1024*1024': (1024, 1024),
    '832*1104': (832, 1104),
    '960*960': (960, 960),
    '640*640': (640, 640),
}

MAX_AREA_CONFIGS = {
    '720*1280': 720 * 1280,
    '1280*720': 1280 * 720,
    '960*960': 960 * 960,
    '480*832': 480 * 832,
    '832*480': 832 * 480,
    '640*640': 640 * 640,
}

SUPPORTED_SIZES = {
    's2v-14B': ('832*480', '480*832', '1280*720', '720*1280', '832*1104', '960*960', '640*640'),
}
