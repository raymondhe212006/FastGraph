# FastGraph — GPU-Optimized Differentiable kNN for GNNs

This repository contains my contributions to **FastGraphCompute**, a high-performance PyTorch extension that implements a GPU-accelerated, fully differentiable k-nearest-neighbor (kNN) algorithm optimized for low-dimensional spaces and Graph Neural Network (GNN) workloads.

## Overview

Standard kNN libraries (FAISS, ScaNN) are designed for high-dimensional approximate search. FastGraphCompute targets a different regime: **exact kNN in low-dimensional spaces (D = 2–15)** where GNN layers like GravNet learn spatial coordinates during training. In this regime, spatial binning allows the search to be sublinear in practice, and the exact result enables meaningful gradients to flow back through the graph structure.

**Key results (benchmarked on NVIDIA RTX 4080, up to 10M+ points):**
- 20–50x speedup over FAISS and ScaNN on GNN-representative workloads
- Full PyTorch autograd support — gradients propagate through neighbor indices and distances
- Scalable from 100K to 5M+ points at D = 3 and D = 5, K = 10 / 40 / 100

---

## My Contributions

### 1. CUDA Kernels for Binned kNN Search

`FastGraph-Plotting/workspace/FastGraphCompute/fastgraphcompute/extensions/`

The core search is implemented in two CUDA kernels inside `binned_select_knn_cuda_kernel.cu`:

- **`setDefaults`** — initializes the output index and distance tensors in parallel, one thread per (vertex, neighbor) pair.
- **`select_knn_kernel<N_bin_dims, T>`** — template-parameterized over the number of spatial binning dimensions (2–5). Each thread handles one query point and performs a spiraling search outward through neighboring bins, maintaining a running max-heap of the K closest distances. The early-exit condition (`bin_width * distance² > maxdistsq`) terminates the search as soon as the surrounding shell is guaranteed to be farther than the current K-th neighbor.

Distance computation uses a local register cache (`coord_i_v[10]`) to reduce global memory traffic for the query point, while candidates are streamed from global memory.

The kernel is dispatched from a C++ host function that selects between GPU and CPU code paths at runtime based on tensor device placement.

### 2. Gradient Kernels for End-to-End Backpropagation

`binned_select_knn_grad_cuda_kernel.cu`

Two complementary CUDA kernels implement the backward pass through the kNN distances:

- **`select_knn_grad_selfloop_kernel`** — for each query vertex `i`, accumulates the gradient contribution from all of its K neighbors into `grad_coord[i]` (self-loop term: `−2 * g_ik * (x_k − x_i)` summed over k).
- **`select_knn_grad_neighloop_kernel`** — for each query vertex `i`, scatters gradient contributions to each neighbor `m` using `atomicAdd` (cross-term: `+2 * g_im * (x_m − x_i)`).

These two kernels together produce the correct gradient of the squared-distance function with respect to input coordinates, enabling learnable spatial embeddings inside GNN layers.

### 3. PyTorch Autograd Integration

`binned_knn_autograd_kernel.cpp`

Wraps the full pipeline as a `torch::autograd::Function<BinnedKNNAutograd>`:

- **Forward**: computes optimal bin counts, sorts points by bin assignment, calls the CUDA kNN kernel on the sorted data, then scatters results back to original order using `index_replacer`.
- **Backward**: invokes the gradient kernels using saved tensors from the forward pass.
- Registered as a PyTorch custom operator (`fastgraphcompute_custom_ops::binned_select_knn_autograd`) so it is fully compatible with `torch.compile`, `torch.jit`, and higher-order gradient APIs.

The bin count is chosen automatically as a function of dataset size and K, clamped to [5, 30] bins per dimension.

### 4. GravNet Integration

`fastgraphcompute/gnn_ops.py`

Integrated `binned_select_knn` into a complete `GravNetOp` PyTorch module. The layer:
1. Projects input features into a learned low-dimensional space (`space_transformations`).
2. Calls `binned_select_knn` to find K neighbors in that space.
3. Aggregates neighbor features using a Gaussian-kernel weighting (`exp(−10 · dist²)`).
4. Concatenates mean- and max-pooled messages with the original features for the output.

Because the kNN distances are differentiable, gradients flow back into `space_transformations`, allowing the network to learn where to route information.

### 5. Benchmarking Infrastructure

`FastGraph-Plotting/`

Built a full benchmarking and visualization pipeline to measure and compare FGC against FAISS, ScaNN, HNSWLib, Annoy, and GGNN:

- **`Performance-Files/generate_gpu_fgc.py`** — GPU benchmarking driver for FGC. Reads a queue of `(dim, points, k)` run configurations, executes each on GPU with `torch.cuda.synchronize()` timing, writes per-run CSV results, and optionally computes recall against an exact CPU reference.
- **`Performance-Files/generate_gpu_faiss.py`, `generate_gpu_ggnn.py`, `generate_gpu_cuvs_cagra.py`** — equivalent drivers for competing libraries.
- **`process_csvs.py`** — data processing pipeline that standardizes column names, applies count-weighted averaging over repeated runs, merges all algorithm CSVs into a master dataset, and generates publication-ready comparison plots (speedup vs. dataset size, speedup vs. dimension, K-value ablations).
- **`Performance-Files/run_gpu_bench.slurm`** and **`build_env.slurm`** — SLURM job scripts for running benchmarks on HPC clusters with GPU nodes.

Benchmark configurations swept: D = 2–10, sizes 100K–5M, K = 10 / 40 / 100.

---

## Repository Structure

```
FGTest/
├── FastGraph-Plotting/
│   ├── workspace/FastGraphCompute/         # Core library source
│   │   ├── fastgraphcompute/
│   │   │   ├── extensions/
│   │   │   │   ├── binned_select_knn_cuda_kernel.cu       # kNN CUDA kernel
│   │   │   │   ├── binned_select_knn_grad_cuda_kernel.cu  # gradient CUDA kernels
│   │   │   │   ├── binned_knn_autograd_kernel.cpp          # autograd integration
│   │   │   │   ├── bin_by_coordinates_cuda_kernel.cu       # spatial binning kernel
│   │   │   │   ├── index_replacer_cuda_kernel.cu           # index scatter kernel
│   │   │   │   └── ...                                     # CPU fallback impls
│   │   │   ├── gnn_ops.py                 # GravNetOp layer
│   │   │   ├── object_condensation.py     # OC loss
│   │   │   └── torch_geometric_interface.py
│   │   ├── performance/                   # Performance comparison scripts
│   │   ├── tests/                         # Unit and integration tests
│   │   └── setup.py                       # Build system (torch.utils.cpp_extension)
│   ├── Performance-Files/                 # GPU benchmark drivers and run configs
│   ├── process_csvs.py                    # Data processing and plot generation
│   ├── *_data_cleaned.csv                 # Cleaned benchmark results
│   └── master_data.csv                    # Merged comparison dataset
└── extra_data/                            # Sample physics detector data (CLIC)
```

---

## Build & Installation

**Prerequisites:** CUDA 12.1, PyTorch 2.5.0+cu121, CMake, Python 3.10+

```bash
# Install PyTorch with CUDA support
pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121

# Install FastGraphCompute
pip install git+https://github.com/jkiesele/FastGraphCompute

# Or build locally
cd FastGraph-Plotting/workspace/FastGraphCompute
pip install .
```

Supported CUDA architectures: `5.2, 7.0, 7.5, 8.0, 8.6, 8.9+PTX, 9.0` (compiled multi-arch by default).

---

## Usage

### Differentiable kNN

```python
import torch
from fastgraphcompute import binned_select_knn

coords = torch.randn(1_000_000, 4, device='cuda', requires_grad=True)
row_splits = torch.tensor([0, 1_000_000], dtype=torch.int64, device='cuda')

indices, distances = binned_select_knn(k=40, coords=coords, row_splits=row_splits)

# distances is differentiable — gradients flow back to coords
loss = distances.mean()
loss.backward()
```

### GravNet Layer

```python
from fastgraphcompute.gnn_ops import GravNetOp

layer = GravNetOp(in_channels=17, out_channels=32, space_dimensions=4,
                  propagate_dimensions=8, k=20).cuda()

x = torch.randn(50_000, 17, device='cuda')
row_splits = torch.tensor([0, 50_000], dtype=torch.int32, device='cuda')

out, neighbor_idx, distsq, learned_space = layer(x, row_splits)
```

### Running Benchmarks

```bash
cd FastGraph-Plotting/Performance-Files

# Edit gpu-runs-fgc_gpu.txt to set (dim, points, k) configurations
# Then run:
python generate_gpu_fgc.py

# Generate comparison plots after collecting all algorithm data:
cd ..
python process_csvs.py
```

---

## Technical Notes

**Why binning?** In low-dimensional spaces, spatial binning assigns each point to a grid cell. The kNN search then only needs to look at nearby cells, making the average complexity sublinear rather than O(N·D). The bin count per dimension is auto-tuned as `clamp(⌈(N/RS)^(1/D) / (K/32)⌉, 5, 30)`.

**Why two gradient kernels?** The self-loop kernel handles the `∂dist(i,k)/∂x_i` terms for each query vertex in parallel without conflicts. The neighbor kernel handles the `∂dist(i,k)/∂x_k` terms, which do require atomics since multiple queries may share a neighbor.

**Exact vs. approximate:** FGC returns exact nearest neighbors (within the binning guarantee). This matters for GNN training where approximate neighbors introduce bias into the gradient signal.

---

## License

MIT License — see the [FastGraphCompute repository](https://github.com/jkiesele/FastGraphCompute) for details.
