# Project Report

## Warp Cooperative Implementation of Dynamic Triangle Counting

CS5658 GPU Programming, Group 5

| Roll Number | Name |
|---|---|
| 112301026 | R. Kushal Vardhan Reddy |
| 112301022 | M. Sai Akash |
| 112301004 | B. Rajesh |
| 142301025 | M. Thanish Kumar Raju |

Build and run steps are given in the README (section 9).

## 1. Introduction

In this project we count the number of triangles in an undirected graph and keep that count correct while edges are added and removed. A triangle is three vertices that are all connected to each other.

If the graph changes often, counting all triangles again after every change takes too much time. So we only look at the triangles that are affected by the changed edges and update the old count. We did this first on the CPU and then on the GPU using CUDA, where a full warp of 32 threads works together on one edge.

## 2. Implementation

### 2.1 Graph storage

On the CPU side we store the graph as sorted adjacency lists. This makes adding and removing edges easy. Before counting, we convert the graph to CSR format (row_ptr and col_idx arrays) because it is compact and can be copied to the GPU directly.

All common code is in csr.hpp. This includes reading input, building CSR, the CPU counting functions and the CUDA helper functions. The CUDA part of the file is inside `#ifdef __CUDACC__`, so the same header works with both g++ and nvcc.

### 2.2 Static triangle counting

For each edge (u, v) with u < v, we find the common neighbours of u and v. Every common neighbour w with w > v gives one triangle. Because of the order u < v < w, each triangle is counted only one time.

We wrote three versions:

- cpu_static: intersects the two sorted lists by merging. We use this as the reference answer.
- gpu_naive: one thread handles one edge. The thread goes through the smaller list and uses binary search on the bigger list.
- gpu_warp: one warp handles one edge. The 32 threads split the smaller list between them (stride of 32). Each thread keeps its own count, then we add the counts using `__shfl_down_sync` and lane 0 does a single `atomicAdd`.

In both GPU versions we take the vertex with smaller degree for the loop, and the block size is 256 threads (8 warps).

### 2.3 Dynamic triangle counting

For every batch of updates the new count is:

    T_new = T_old - T_destroyed + T_created

The steps for one batch are:

1. Normalize the batch. If the same edge comes many times we only keep its final state. Inserting an edge that already exists or deleting one that is not present is ignored.
2. Count destroyed triangles using the graph before deleting anything.
3. Delete the edges, then insert the new edges.
4. Count created triangles using the graph after inserting.

One problem is that when two or three edges of the same triangle are in the same batch, that triangle gets found more than once. To fix this, for every triangle we find we check how many of its edges are in the batch (1, 2 or 3). We call these counts C1, C2 and C3. A triangle with two batch edges is found two times and one with three batch edges is found three times, so

    T_affected = C1 + C2/2 + C3/3

This gives the same result as inclusion-exclusion.

We wrote three versions here too:

- cpu_dynamic: processes updates one by one. For each edge it adds or subtracts the number of common neighbours.
- cpu_batch: the batch method above, on the CPU.
- gpu_dynamic: the batch method on the GPU. One warp is given to each updated edge and C1, C2, C3 are added up with warp reductions.

### 2.4 Checking correctness

After every run (and after every batch for the dynamic programs) we count all triangles again on the CPU and compare. The program prints verified=YES if both match and stops with an error otherwise. This check is not included in the timings. For all datasets we tested, the CPU and GPU counts were the same. For sample_input.txt the count goes 2, 4, 1, 4, 2 after the initial graph and the four batches, which we also checked by hand.

## 3. Experimental Setup

- GPU: NVIDIA Tesla T4 on Google Colab
- Compilers: g++ and nvcc with -O2
- Datasets: random undirected graphs made in Python with seed 42
  - Small: 1,000 vertices, 10,000 edges
  - Medium: 10,000 vertices, 100,000 edges
  - Large: 100,000 vertices, 1,000,000 edges
  - each has 5 batches of 1,000 updates
- Extra tests with batch sizes from 100 to 50,000 and average degree from 20 to 256
- Each test was run 5 times and we report the median

Kernel time means only the time of the kernel, measured using CUDA events. End-to-end time also includes building the CSR, copying data to the GPU and copying the result back.

## 4. Results

### 4.1 Static counting (time in ms)

| Algorithm | Small | Medium | Large |
|---|---:|---:|---:|
| CPU adjacency | 1.122 | 12.609 | 156.415 |
| GPU naive kernel | 0.141 | 0.211 | 2.561 |
| GPU warp kernel | 0.086 | 0.207 | 3.054 |
| GPU naive end-to-end | 0.929 | 3.239 | 38.811 |
| GPU warp end-to-end | 0.739 | 3.239 | 44.377 |

On the large graph the GPU kernel is about 61 times faster than the CPU. But if we include CSR building and memory copy, the speedup comes down to about 4 times. So most of the GPU time is spent on data transfer and not on the actual counting.

![Static comparison](GPU_Project_Final/results/static_comparison.png)

### 4.2 Effect of average degree (kernel time in ms)

| Avg. degree | Naive | Warp | Warp speedup |
|---:|---:|---:|---:|
| 20 | 0.323 | 0.282 | 1.14x |
| 32 | 0.448 | 0.462 | 0.97x |
| 64 | 1.655 | 1.251 | 1.32x |
| 128 | 6.142 | 3.590 | 1.71x |
| 256 | 40.179 | 12.351 | 3.25x |

The warp version helps more when the degree is high. With long adjacency lists, 32 threads share the work of one edge and the memory reads are coalesced. In the naive version one thread has to do the whole loop alone. When the degree is small, many threads in the warp have nothing to do, so the warp version is not better there (at degree 32 it is even slightly slower).

![Warp speedup](GPU_Project_Final/results/warp_speedup.png)

### 4.3 Dynamic counting (time in ms for one batch of 1,000 updates)

| Algorithm | Small | Medium | Large |
|---|---:|---:|---:|
| CPU dynamic | 0.434 | 0.418 | 0.526 |
| CPU batch | 0.781 | 0.635 | 0.792 |
| GPU kernel | 0.051 | 0.045 | 0.071 |
| GPU end-to-end | 1.293 | 2.071 | 33.167 |

Updating the count is much cheaper than counting again. On the large graph one batch takes about 0.5 ms on the CPU, while a full recount takes about 156 ms. The GPU kernel is around 7 to 9 times faster than the CPU update, but for the large graph the kernel is only about 0.2% of the end-to-end time. The rest is spent rebuilding the CSR and copying the whole graph to the GPU for every batch.

### 4.4 Effect of batch size (time in ms)

| Batch size | CPU dynamic | CPU batch | GPU kernel | GPU end-to-end | GPU updates/sec |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.050 | 0.076 | 0.035 | 1.808 | 55K |
| 1,000 | 0.416 | 0.624 | 0.043 | 1.940 | 515K |
| 5,000 | 2.251 | 3.916 | 0.077 | 3.749 | 1.33M |
| 10,000 | 3.505 | 6.416 | 0.099 | 5.876 | 1.70M |
| 50,000 | 16.398 | 35.928 | 0.318 | 28.297 | 1.77M |

As the batch gets bigger, the GPU throughput goes up from 55K to 1.77M updates per second, because the fixed copy cost is shared by more updates. From batch size 5,000 onwards the GPU is faster than the CPU batch version. The simple sequential CPU version was still the fastest in this range.

![Throughput](GPU_Project_Final/results/throughput.png)

## 5. Conclusion

- The dynamic method gives the correct count (checked against a full recount every time) and is much faster than counting from scratch.
- Using a whole warp per edge works well for graphs with high degree, giving up to 3.25x over one thread per edge.
- The GPU kernels themselves are very fast. The main slowdown in our design is building the CSR on the CPU and copying it to the GPU for every batch.

## 6. Limitations and Future Work

- Keep the graph on the GPU and update it there, so we don't have to rebuild and copy the CSR every batch.
- Choose thread, warp or block per edge based on the degree of the edge.
- Test on real graphs (for example from SNAP) and not only random graphs.

All raw timings, summary CSV files and plots are in GPU_Project_Final/results/.
