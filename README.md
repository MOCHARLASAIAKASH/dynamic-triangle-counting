
# Warp Cooperative Implementation of Dynamic Triangle Counting

## GPU Programming Project – Group 5

### Team Members

| Roll Number | Name |
|---|---|
| 112301026 | R. Kushal Vardhan Reddy |
| 112301022 | M. Sai Akash |
| 112301004 | B. Rajesh |
| 142301025 | M. Thanish Kumar Raju |

## 1. Project Overview

This project implements static and dynamic triangle counting using C++ and CUDA with a warp-cooperative approach.

A triangle consists of three mutually connected vertices in a graph. In dynamic graphs, edges are inserted or deleted over time. Instead of recomputing the entire triangle count after every update, the algorithm identifies affected triangles and updates the existing count.

The graph is represented using Compressed Sparse Row (CSR) format. Multiple threads within a GPU warp cooperate to perform adjacency-list intersections. An inclusion-exclusion-based approach avoids duplicate counting during batch edge updates.

## 2. Objectives

- Implement static triangle counting using C++.
- Represent graphs using CSR format.
- Support dynamic edge insertions and deletions.
- Handle batch updates using inclusion-exclusion.
- Implement naive and warp-cooperative CUDA algorithms.
- Verify GPU results against CPU reference implementations.
- Compare CPU, GPU kernel and GPU end-to-end execution times.
- Evaluate performance across graph sizes, batch sizes and vertex degrees.
- Calculate speedup and throughput.

## 3. Technologies Used

- C++ – CPU implementation
- CUDA C++ – GPU implementation
- CSR – Graph representation
- NVIDIA Tesla T4 – GPU hardware
- Google Colab – Execution environment
- Python – Dataset generation and benchmarking
- Pandas and Matplotlib – Performance analysis and visualization

## 4. Project Structure

```text
GPU_Project_Final/
├── cpu_static.cpp
├── cpu_dynamic.cpp
├── cpu_batch.cpp
├── csr.hpp
├── gpu_naive.cu
├── gpu_warp.cu
├── gpu_dynamic.cu
├── sample_input.txt
├── datasets/
├── results/
├── GPU_Project.ipynb
└── README.md
```

## 5. Source File Description

| File | Description |
|---|---|
| cpu_static.cpp | CPU static triangle counting |
| csr.hpp | Shared CSR, CPU and CUDA helper functions |
| cpu_dynamic.cpp | Sequential edge insertion and deletion |
| cpu_batch.cpp | Batch updates using inclusion-exclusion |
| gpu_naive.cu | One CUDA thread per edge |
| gpu_warp.cu | One CUDA warp per edge |
| gpu_dynamic.cu | Warp-cooperative dynamic triangle counting |
| sample_input.txt | Sample graph and edge updates |
| GPU_Project.ipynb | Dataset generation, experiments and plots |

## 6. Work Distribution

| Part | Responsibility | Files |
|---|---|---|
| 1 | CPU static counting, CSR and dataset generation | cpu_static.cpp, csr.hpp |
| 2 | CPU dynamic counting and inclusion-exclusion | cpu_dynamic.cpp, cpu_batch.cpp |
| 3 | GPU naive and warp-cooperative static counting | gpu_naive.cu, gpu_warp.cu |
| 4 | GPU dynamic counting and performance analysis | gpu_dynamic.cu |

The csr.hpp header contains shared functions used across all implementations.

## 7. Methodology

### Static Triangle Counting

For every connected pair of vertices (u, v), their sorted adjacency lists are intersected to identify common neighbours.

Every common neighbour w forms a triangle. The ordering condition u < v < w ensures that each triangle is counted exactly once.

### CSR Representation

CSR represents a graph using two arrays:

- row_ptr: Starting offset of each vertex's adjacency list.
- col_idx: Neighbouring vertices stored consecutively.

CSR provides compact graph storage and simplifies CPU-to-GPU memory transfers.

### Dynamic Triangle Counting

During edge insertion, newly formed triangles are added to the existing count. During deletion, destroyed triangles are subtracted.

    T_new = T_old + T_created - T_destroyed

Only triangles affected by the updated edges are counted.

### Batch Updates and Inclusion-Exclusion

Multiple updated edges may belong to the same triangle, resulting in duplicate counting.

Let C1, C2 and C3 represent triangle detections involving one, two and three updated edges respectively.

    T_affected = C1 + C2/2 + C3/3

This multiplicity correction is equivalent to inclusion-exclusion. Batch normalization removes redundant edge updates.

### Naive GPU Implementation

Each CUDA thread processes one undirected edge and finds common neighbours using binary search on sorted adjacency lists.

### Warp-Cooperative Implementation

Each warp of 32 threads processes one edge. Threads examine different neighbours using a stride of 32.

Partial triangle counts are combined using __shfl_down_sync(). Lane 0 updates the global count using atomicAdd().

Each CUDA block contains 256 threads, corresponding to eight warps.

### Dynamic GPU Implementation

The dynamic GPU algorithm follows these steps:

1. Calculate the initial triangle count.
2. Receive and normalize batch edge updates.
3. Count destroyed triangles using GPU warps.
4. Apply edge deletions and insertions.
5. Count newly created triangles using GPU warps.
6. Update the total triangle count.
7. Verify the result against the CPU reference.

The mutable graph is maintained on the CPU, and CSR snapshots are transferred to the GPU during update processing.

## 8. Datasets

Synthetic undirected graphs are generated using Python with random seed 42.

| Dataset | Vertices | Edges |
|---|---:|---:|
| Small | 1,000 | 10,000 |
| Medium | 10,000 | 100,000 |
| Large | 100,000 | 1,000,000 |

Each dataset contains five batches with 1,000 update requests per batch.

Additional experiments evaluate:

- Batch sizes: 100, 500, 1000, 5000, 10000 and 50000.
- Average vertex degrees: 20, 32, 64, 128 and 256.

The largest high-degree graph contains 1,280,000 edges.

## 9. Compilation and Execution

Enable the T4 GPU in Google Colab and upload the project files.

### Compile CPU Programs

```bash
g++ -std=c++11 -O2 cpu_static.cpp -o cpu_static
g++ -std=c++11 -O2 cpu_dynamic.cpp -o cpu_dynamic
g++ -std=c++11 -O2 cpu_batch.cpp -o cpu_batch
```

### Compile CUDA Programs

```bash
nvcc -std=c++17 -O2 -arch=sm_75 gpu_naive.cu -o gpu_naive
nvcc -std=c++17 -O2 -arch=sm_75 gpu_warp.cu -o gpu_warp
nvcc -std=c++17 -O2 -arch=sm_75 gpu_dynamic.cu -o gpu_dynamic
```

### Execute Programs

```bash
./cpu_static < sample_input.txt
./cpu_dynamic < sample_input.txt
./cpu_batch < sample_input.txt
./gpu_naive < sample_input.txt
./gpu_warp < sample_input.txt
./gpu_dynamic < sample_input.txt
```

Prefix these commands with `!` when executing them in Google Colab code cells. Replace sample_input.txt with datasets/large.txt or any other dataset for larger experiments.

## 10. Performance Results

Each configuration is benchmarked five times, and median execution times are reported.

### Static Triangle Counting (ms)

| Algorithm | Small | Medium | Large |
|---|---:|---:|---:|
| CPU Adjacency | 1.122 | 12.609 | 156.415 |
| CPU CSR (Build + Count) | 2.359 | 23.166 | 259.885 |
| GPU Naive Kernel | 0.141 | 0.211 | 2.561 |
| GPU Warp Kernel | 0.086 | 0.207 | 3.054 |
| GPU Naive End-to-End | 0.929 | 3.239 | 38.811 |
| GPU Warp End-to-End | 0.739 | 3.239 | 44.377 |

### Dynamic Triangle Counting (ms)

| Algorithm | Small | Medium | Large |
|---|---:|---:|---:|
| CPU Dynamic | 0.434 | 0.418 | 0.526 |
| CPU Batch | 0.781 | 0.635 | 0.792 |
| GPU Kernel | 0.051 | 0.045 | 0.071 |
| GPU End-to-End | 1.293 | 2.071 | 33.167 |

Speedup is calculated as CPU execution time divided by GPU execution time. Throughput is calculated as update requests processed per second.

## 11. Key Observations

- CPU and GPU triangle counts matched across the tested datasets.
- Naive GPU static counting achieved approximately 4.03x end-to-end speedup on the large dataset.
- Warp cooperation achieved approximately 3.25x kernel speedup over naive GPU counting at an average degree of 256.
- GPU dynamic kernel execution is fast, but CSR reconstruction and memory transfers increase end-to-end execution time.
- GPU dynamic counting outperformed CPU batch counting at the tested batch sizes of 5000, 10000 and 50000.
- Sequential CPU dynamic counting remained faster than GPU end-to-end dynamic counting in the tested batch-size experiments.

## 12. Results and Visualization

The results folder contains raw benchmark CSV files, summarized results and performance graphs covering:

- CPU vs GPU execution time
- Naive vs warp-cooperative execution time
- GPU speedup and memory-transfer overhead
- Dynamic triangle counting performance
- Batch size and throughput analysis
- Impact of average vertex degree

## 13. Limitations and Future Scope

The current implementation rebuilds CSR snapshots on the CPU and transfers them to the GPU during dynamic updates. This introduces additional overhead.

Low-degree graphs may also result in underutilization of warp threads.

Future improvements include persistent GPU graph storage, incremental GPU-side updates, adaptive warp allocation and testing on real-world graphs.

## 14. Conclusion

The project successfully implements static and dynamic triangle counting using C++ and CUDA. Warp-level cooperation and inclusion-exclusion enable parallel processing of affected triangles while avoiding duplicate counting.

The experimental results demonstrate the benefits of GPU acceleration for static triangle counting and highlight the influence of graph degree, batch size and memory-transfer overhead on dynamic GPU performance.
