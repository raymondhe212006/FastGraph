# FastGraph: differentiable GPU kNN for graph neural networks

My work with Aarush Agarwal on [FastGraphCompute](https://github.com/jkiesele/FastGraphCompute), a PyTorch extension for exact k-nearest-neighbor search in low dimensions. GNN layers such as GravNet use it to rebuild their graph at every step and backpropagate through the neighbor distances.

## Credit

FastGraphCompute was created by Jan Kieseler, Ayman Ratey, Shah Rukh Qasim and collaborators. **Jan Kieseler wrote the original binned kNN search and gradient kernels.** Aarush Agarwal and I worked together on the parts below, and Aarush committed our work upstream, so the upstream history shows it under his name.

`FastGraph-Plotting/workspace/FastGraphCompute/` is a copy of the upstream library. Use the upstream repo for the maintained version.

## What we worked on

- **Autograd integration** (`binned_knn_autograd_kernel.cpp`): binning, sorting, search and index mapping in one C++ `torch::autograd::Function`, with a backward pass that calls the gradient kernels.
- **Kernel changes** (`binned_select_knn_cuda_kernel.cu`, `binned_select_knn_grad_cuda_kernel.cu`, `bin_by_coordinates_cuda_kernel.cu`, `index_replacer_cuda_kernel.cu`): 64-bit indexing in the existing search, gradient, binning and index-replacement kernels, with added bounds, input and launch-error checks.
- **Tests** (`tests/`): extended coverage of binning, kNN search and the GNN layers.
- **Benchmarks** (`FastGraph-Plotting/`): drivers, run configurations and plots comparing the library with FAISS, ScaNN, HNSWLib, Annoy and GGNN.

## How the search works

1. Points are assigned to a grid over up to 5 dimensions and sorted by bin.
2. Each thread handles one query point and visits bins in growing shells around it, keeping the K closest points so far.
3. The search stops once K neighbors are found and the next shell is farther away than the worst of them.
4. In the backward pass, one kernel accumulates each point's own gradient terms and a second adds the neighbor terms with atomics, since many queries can share a neighbor.

## Benchmarks

Median speedup of FastGraphCompute over each library, from the paired timings in `FastGraph-Plotting/*_data_cleaned.csv` (K = 10, 40, 100). Below 1x means FastGraphCompute is slower.

| Compared with | 2-5 dims, 100k-1M points | 2-5 dims, 1M+ points | 6+ dims, 1M+ points |
|---|---|---|---|
| FAISS | 8.3x | 28x | 1.4x |
| ScaNN | 55x | 31x | 2.7x |
| HNSWLib | 4.9x | 5.2x | 0.46x |
| Annoy | 113x | 56x | 2.7x |
| GGNN | 15x | 20x | 0.41x |

Binning pays off with many points in few dimensions. With under 100k points FAISS is usually faster, and above 5 dimensions the advantage mostly disappears. Some of these libraries are approximate or run on the CPU, so this compares running times, not equal hardware or recall.

## Usage

```shell
pip install git+https://github.com/jkiesele/FastGraphCompute
```

```python
import torch
from fastgraphcompute import binned_select_knn

coords = torch.randn(1_000_000, 4, device="cuda", requires_grad=True)
row_splits = torch.tensor([0, 1_000_000], dtype=torch.int64, device="cuda")

indices, distances = binned_select_knn(K=40, coords=coords, row_splits=row_splits)
distances.mean().backward()
```
