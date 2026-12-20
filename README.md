# FastGraph: differentiable GPU kNN for graph neural networks

Exact k-nearest-neighbor search in low dimensions, with gradients, and benchmarks against five other libraries. GNN layers such as GravNet use it to rebuild their graph at every step and backpropagate through the neighbor distances.

- **Fast where GNNs need it:** a median 28x faster than FAISS and 31x faster than ScaNN with 1M+ points in 2-5 dimensions.
- **Exact and differentiable:** no approximation, with CUDA kernels for both search and gradients.
- **PyTorch native:** one C++ autograd function covers binning, sorting, search and index mapping.
- **Benchmarked widely:** against FAISS, ScaNN, HNSWLib, Annoy and GGNN, across point counts, dimensions and K.

For just the kernels, see [binned-knn-cuda](https://github.com/raymondhe212006/binned-knn-cuda).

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

## How it works

1. Points are assigned to a grid over up to 5 dimensions and sorted by bin.
2. Each thread handles one query point and visits bins in growing shells around it, keeping the K closest points so far.
3. The search stops once K neighbors are found and the next shell is farther away than the worst of them.
4. In the backward pass, one kernel accumulates each point's own gradient terms and a second adds the neighbor terms with atomics.

## Layout

| Path | Contents |
|---|---|
| `FastGraph-Plotting/Performance-Files/` | Benchmark drivers and run configurations |
| `FastGraph-Plotting/*_data_cleaned.csv` | Paired timings behind the table above |
| `FastGraph-Plotting/process_csvs.py` | Data processing and plots |
| `FastGraph-Plotting/workspace/FastGraphCompute/` | Copy of the library, including kernels and tests |

## Credits

The library is [FastGraphCompute](https://github.com/jkiesele/FastGraphCompute), created by Jan Kieseler, Ayman Ratey, Shah Rukh Qasim and collaborators, including the original kernels. Aarush Agarwal and I (Raymond He) worked together on the C++ autograd integration, the 64-bit and safety changes to the kernels, tests and benchmarks.
