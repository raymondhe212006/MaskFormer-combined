"""JIT-builds the custom attention extension from a chosen kernel file (run in a CUDA *devel* image).

    python build_custom_attn.py <ext name> <kernel .cu file name> <build dir>

The kernel file is looked up next to custom_attention_binding.cpp (/hepattn/src/hepattn/models). The result is
<build dir>/<ext name>.so, which attncmp_cb.py loads in the runtime image (no nvcc needed there).
"""
import sys

import torch
from torch.utils.cpp_extension import load

name, kernel, build = sys.argv[1:4]
src = "/hepattn/src/hepattn/models"
load(
    name=name,
    sources=[f"{src}/custom_attention_binding.cpp", f"{src}/{kernel}"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    build_directory=build,
    verbose=True,
)
print(f"built {build}/{name}.so from {kernel} (torch {torch.__version__}, cuda {torch.version.cuda}, {torch.cuda.get_device_name()})")
