# Build llama.cpp with the K/V pager

The K/V pager moves the K/V rows of sparse attention layers out of VRAM into a block cache, and from there to host memory, a file or an SSD. It is in this fork only, on the `mflashkv` branch, and it is compiled only when the build is given an [MFlashKV](https://github.com/dimon777/MFlashKV) checkout.

**A build without `-DLLAMA_MFLASHKV_DIR` has no pager.** It builds and runs, and it ignores the `LLAMA_KV_PAGER` variables without a message.

For everything the pager does not change, see [build.md](build.md).

## What you need

- This fork on the `mflashkv` branch.
- A checkout of MFlashKV on its `feat/amd-rdna4-support` branch. As of December 2026 the block cache that the pager uses is on that branch and not on `main`. The headers are enough for the `mem` and `file:` stores.
- For the `ssd:` store, MFlashKV's library for your GPU vendor, built before llama.cpp is configured (step 1).
- CMake 3.21 or newer, and the CUDA toolkit or ROCm as for any GPU build of llama.cpp.

## 1. Build MFlashKV's library

Skip this step if you only want the `mem` and `file:` stores.

```bash
cd /path/to/MFlashKV
git checkout feat/amd-rdna4-support

# NVIDIA
make cuda-local

# AMD Radeon
make -j hip                              # ROCm in /opt/rocm
make -j hip ROCM=/opt/rocm/core-10.2     # ROCm somewhere else
```

The HIP library is compiled for `gfx1201` (Radeon RX 9070 and AI PRO R9700), the only architecture it has run on. `ARCH=<arch>` compiles it for another.

| Vendor | Library that llama.cpp looks for |
|---|---|
| NVIDIA | `build/cuda-local/libmflashkv_cuda_local.a` |
| AMD | `build/hip/<ARCH>/libmflashkv_hip.a` |

## 2. Configure and build llama.cpp

### NVIDIA

```bash
cd /path/to/llama.cpp
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DLLAMA_MFLASHKV_DIR=/path/to/MFlashKV
cmake --build build -j $(nproc)
```

### AMD Radeon

```bash
cd /path/to/llama.cpp
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build-hip \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DGPU_TARGETS=gfx1201 \
    -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
    -DLLAMA_MFLASHKV_DIR=/path/to/MFlashKV
cmake --build build-hip -j $(nproc)
```

`HIPCXX`, `HIP_PATH` and `CMAKE_PREFIX_PATH` tell CMake where ROCm is. With ROCm installed in `/opt/rocm` CMake finds it without them.

### Options

| Option | What it does |
|---|---|
| `-DLLAMA_MFLASHKV_DIR=<path>` | Compiles the pager. Also links the `ssd:` store if the library of step 1 is there |
| `-DLLAMA_MFLASHKV_HIP_ARCH=<arch>` | The `ARCH` that MFlashKV's HIP library was built with, when it is not `gfx1201` |
| `-DGPU_TARGETS=<arch>` | The Radeon architecture to compile the GPU code for. `-DAMDGPU_TARGETS` is an older name for the same option |
| `-DGGML_HIP_MMQ_MFMA=OFF` | Not needed on Radeon. See below |
| `-DGGML_HIP_ROCWMMA_FATTN=ON` | Does nothing. See below |

**`GGML_HIP_ROCWMMA_FATTN`.** Older guides for Radeon ask for this option. llama.cpp removed it in July 2026 (#26046), together with the rocWMMA library it switched on. The attention kernels now use the WMMA instructions directly, and they are compiled in whenever the GPU target is an RDNA3 or RDNA4 architecture, so `-DGPU_TARGETS=gfx1201` is all that is needed.

**`GGML_HIP_MMQ_MFMA`.** This switch turns off kernels that use the MFMA instructions of AMD's datacenter GPUs (CDNA: the Instinct MI series). The code reads it in two places, and both apply to CDNA only. Radeon GPUs (RDNA) use the WMMA kernels, which the switch does not touch. Checked on `gfx1201` with ROCm 10.2: a build with `-DAMDGPU_TARGETS=gfx1201 -DGGML_HIP_MMQ_MFMA=OFF` and one with `-DGPU_TARGETS=gfx1201` alone contain the same GPU machine code, byte for byte.

## 3. Check the build

CMake prints this line while configuring when it links the `ssd:` store:

```
-- K/V pager: SSD store from /path/to/MFlashKV/build/hip/gfx1201/libmflashkv_hip.a
```

If the line is missing, the pager is still compiled but accepts only `mem` and `file:<path>`. To confirm that the pager is compiled at all:

```bash
grep LLAMA_MFLASHKV_DIR build-hip/CMakeCache.txt    # must show the path, not an empty value
```

When a paged model starts with `LLAMA_KV_PAGER` set, the log has a line that begins with `pager_create: store =` and gives the store and the cache size.

## Rebuilding

- **After a source change:** `cmake --build <dir> -j $(nproc)` again. Configuring again is not needed.
- **After building MFlashKV's library for the first time:** configure again. CMake looks for the library when it configures, so a build configured before the library existed has no `ssd:` store.
- **To try other options:** configure into a new folder (`-B build-other`). A start script that names `build-hip/bin/llama-server` then keeps running the build it was tested with.

## Running

The pager is off until `LLAMA_KV_PAGER` is set. The variables, the models that have a hook and the measured speeds are in MFlashKV's [DESIGN.md](https://github.com/dimon777/MFlashKV/blob/feat/amd-rdna4-support/DESIGN.md#open-weight-models-and-llamacpp) and [MODELS.md](https://github.com/dimon777/MFlashKV/blob/feat/amd-rdna4-support/MODELS.md). The `ssd:` store also needs MFlashKV's kernel module to hold the drive, which that repository's README describes.

## Keeping up with upstream llama.cpp

The pager is 2,875 added lines in 22 files on top of upstream (December 2026). Where they are decides how much work an upstream merge is:

| Part | Lines added | Conflicts with upstream |
|---|---|---|
| The pager (`src/llama-kv-pager.cpp`, `.h`) and this page | 1,367 | Never: the files are ours alone |
| MiniMax-M3 hook in `src/models/minimax-m3.cpp` | 873 | When upstream edits that file |
| Qwen4 hook in `src/models/qwen4exp.cpp` and `models.h` | 276 | When upstream edits those files |
| K/V cache window, memory classes, model and server glue | about 280 | When upstream edits the same functions |
| GPU backend: the scheduler's input order, the row-list attention kernel on Radeon | 79 | When upstream edits the same functions |

The merge of upstream `master` of 18 December 2026 (364 commits) conflicted in five files. Upstream had not touched `minimax-m3.cpp`. The largest conflict was the Qwen4 hook.

Putting the whole pager behind a switch, so that upstream never has to be merged, was considered and not done. The last two rows change shared code that the pager cannot work without. And code in files of our own still calls llama.cpp's graph, K/V cache and attention functions, so a change to those breaks it whether or not git reports a conflict. A private copy of a model's graph would also stop receiving upstream's fixes to that model.

### Open decisions

These were set aside in December 2026. None is done.

1. **Merge upstream rarely and on purpose.** Merge only when the fork needs something from upstream, for example before work on the DSpark draft head, whose code upstream is still changing. Each merge is checked on both GPU vendors before it becomes the main line.
2. **Drop the Qwen4 hook if Qwen4 is no longer paged.** It is 276 lines, and it caused the largest conflict of the December merge. Qwen4 was the first model the pager ran and the pager's row verification is still tested with it, so dropping it also means moving that test to MiniMax-M3.
3. **Move the MiniMax-M3 paged code into a file of its own, called from a few places in `minimax-m3.cpp`.** About a day of work including the checks. It pays off only once upstream starts editing `minimax-m3.cpp`, which it did not do between 7 and 18 December 2026.
