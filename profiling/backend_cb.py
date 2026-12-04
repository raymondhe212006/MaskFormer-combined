"""Switch every decoder attention to one backend before training (used by run_step_cmp.ps1).

Env:
  STEPCMP_BACKEND  flex | torch | custom
                   flex   = compiled flex_attention + BlockMask (the skip decoder builds it)
                   torch  = dense mask, SDPA efficient / math (attn_type 'torch')
                   custom = the custom CUDA kernel (needs STEPCMP_EXT)
  STEPCMP_EXT      path of the prebuilt custom attention extension .so (the project image has no nvcc)

Always sets the backend explicitly, so the attn_type written in the config does not matter.
"""
import importlib.util
import os

from lightning.pytorch.callbacks import Callback

from hepattn.models.attention import Attention


class SetBackend(Callback):
    def on_train_start(self, trainer, pl_module):
        backend = os.environ["STEPCMP_BACKEND"]
        assert backend in ("flex", "torch", "custom"), backend
        if backend == "custom":
            import hepattn.models.custom_attention as ca

            path = os.environ["STEPCMP_EXT"]
            spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
            ca._ext_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ca._ext_module)
            print(f"[SetBackend] custom kernel extension: {path}", flush=True)
        dec = pl_module.model.decoder
        for m in dec.modules():
            if isinstance(m, Attention):
                m.set_backend(backend, torch_compile=backend == "flex")  # flex is compiled, as in the configs
        dec.attn_type = backend
        for layer in dec.decoder_layers:
            layer.attn_type = backend
        print(f"[SetBackend] decoder attention backend: {backend}", flush=True)
