#ifndef CSR_HPP
#define CSR_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Edge = std::pair<int, int>;
using Count = unsigned long long;
using Clock = std::chrono::steady_clock;
using Graph = std::vector<std::vector<int>>;

struct CSR {
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
};
struct Update { char op; int u, v; };
struct Changes { std::vector<Edge> insertions, deletions; };

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline Edge canonical(int u, int v) { return {std::min(u,v), std::max(u,v)}; }
inline void checkVertex(const Graph& g, int u, int v) {
    if (u < 0 || v < 0 || u >= (int)g.size() || v >= (int)g.size() || u == v)
        throw std::runtime_error("Invalid edge (vertex out of range or self-loop)");
}
inline bool hasEdge(const Graph& g, int u, int v) {
    return std::binary_search(g[u].begin(), g[u].end(), v);
}
inline void addEdge(Graph& g, int u, int v) {
    if (hasEdge(g,u,v)) return;
    g[u].insert(std::lower_bound(g[u].begin(),g[u].end(),v),v);
    g[v].insert(std::lower_bound(g[v].begin(),g[v].end(),u),u);
}
inline void removeEdge(Graph& g, int u, int v) {
    if (!hasEdge(g,u,v)) return;
    g[u].erase(std::lower_bound(g[u].begin(),g[u].end(),v));
    g[v].erase(std::lower_bound(g[v].begin(),g[v].end(),u));
}
inline Graph readGraph(std::istream& in = std::cin) {
    int n, m;
    if (!(in >> n >> m) || n < 0 || m < 0) throw std::runtime_error("Expected n m");
    Graph g(n);
    for (int i=0; i<m; ++i) {
        int u,v;
        if (!(in >> u >> v)) throw std::runtime_error("Missing graph edge");
        checkVertex(g,u,v);
        g[u].push_back(v); g[v].push_back(u);
    }
    for (auto& a:g) {
        std::sort(a.begin(),a.end());
        a.erase(std::unique(a.begin(),a.end()),a.end());
    }
    return g;
}
inline std::vector<Edge> edgesOf(const Graph& g) {
    std::vector<Edge> edges;
    for (int u=0; u<(int)g.size(); ++u)
        for (int v:g[u]) if (u<v) edges.emplace_back(u,v);
    return edges;
}
inline CSR buildCSR(const Graph& g) {
    CSR csr;
    csr.row_ptr.reserve(g.size()+1);
    csr.row_ptr.push_back(0);
    for (const auto& a:g) {
        if (a.size() > (size_t)std::numeric_limits<int>::max() - csr.col_idx.size())
            throw std::runtime_error("Graph exceeds 32-bit CSR offset capacity");
        csr.col_idx.insert(csr.col_idx.end(),a.begin(),a.end());
        csr.row_ptr.push_back((int)csr.col_idx.size());
    }
    return csr;
}
inline Count countStaticAdj(const Graph& g) {
    Count count=0;
    for (int u=0; u<(int)g.size(); ++u) {
        for (int v:g[u]) {
            if (u>=v) continue;
            auto a=std::upper_bound(g[u].begin(),g[u].end(),v);
            auto b=std::upper_bound(g[v].begin(),g[v].end(),v);
            while (a!=g[u].end() && b!=g[v].end()) {
                if (*a==*b) { ++count; ++a; ++b; }
                else if (*a<*b) ++a;
                else ++b;
            }
        }
    }
    return count;
}
inline Count countStaticCSR(const CSR& c) {
    Count count=0;
    for (int u=0; u+1<(int)c.row_ptr.size(); ++u) {
        for (int p=c.row_ptr[u]; p<c.row_ptr[u+1]; ++p) {
            int v=c.col_idx[p];
            if (u>=v) continue;
            int i=c.row_ptr[u], j=c.row_ptr[v];
            while (i<c.row_ptr[u+1] && j<c.row_ptr[v+1]) {
                int a=c.col_idx[i], b=c.col_idx[j];
                if (a==b) { if (a>v) ++count; ++i; ++j; }
                else if (a<b) ++i;
                else ++j;
            }
        }
    }
    return count;
}
inline Count commonNeighbours(const Graph& g, int u, int v) {
    auto a=g[u].begin(), b=g[v].begin();
    Count count=0;
    while (a!=g[u].end() && b!=g[v].end()) {
        if (*a==*b) { ++count; ++a; ++b; }
        else if (*a<*b) ++a;
        else ++b;
    }
    return count;
}
inline int readBatchCount(std::istream& in = std::cin) {
    int b;
    if (!(in >> b) || b<0) throw std::runtime_error("Expected number of batches");
    return b;
}
inline std::vector<Update> readBatch(const Graph& g, std::istream& in = std::cin) {
    int k;
    if (!(in >> k) || k<0) throw std::runtime_error("Expected batch size");
    std::vector<Update> batch;
    batch.reserve(k);
    for (int i=0;i<k;++i) {
        Update x;
        if (!(in >> x.op >> x.u >> x.v) || (x.op!='+' && x.op!='-'))
            throw std::runtime_error("Expected update: + u v or - u v");
        checkVertex(g,x.u,x.v);
        batch.push_back(x);
    }
    return batch;
}
// Preserve the final effect of ordered requests, including repeated/no-op updates.
inline Changes normalizeBatch(const Graph& g, const std::vector<Update>& batch) {
    std::map<Edge,bool> final_state;
    for (const auto& x:batch) final_state[canonical(x.u,x.v)]=(x.op=='+');
    Changes result;
    for (const auto& item:final_state) {
        int u=item.first.first;
        int v=item.first.second;
        bool before=hasEdge(g,u,v), after=item.second;
        if (!before && after) result.insertions.push_back(item.first);
        if (before && !after) result.deletions.push_back(item.first);
    }
    return result;
}
inline bool inBatch(const std::vector<Edge>& batch,int u,int v) {
    return std::binary_search(batch.begin(),batch.end(),canonical(u,v));
}
// c[0], c[1], c[2] count detections with 1, 2, 3 affected edges.
inline Count inclusionExclusion(const std::array<Count,3>& c) {
    if (c[1]%2 || c[2]%3) throw std::runtime_error("Inconsistent batch counts");
    // Equivalent to S1 - S2 + S3; simplified to avoid extra overflow.
    return c[0] + c[1]/2 + c[2]/3;
}
inline Count affectedCPU(const Graph& g,const std::vector<Edge>& batch) {
    std::array<Count,3> c{};
    for (const auto& edge:batch) {
        int u=edge.first;
        int v=edge.second;
        auto a=g[u].begin(), b=g[v].begin();
        while (a!=g[u].end() && b!=g[v].end()) {
            if (*a==*b) {
                int w=*a;
                int k=1+inBatch(batch,u,w)+inBatch(batch,v,w);
                ++c[k-1]; ++a; ++b;
            } else if (*a<*b) ++a;
            else ++b;
        }
    }
    return inclusionExclusion(c);
}
inline void printCheck(Count actual,Count reference) {
    std::cout << "count=" << actual << " reference=" << reference
              << " verified=" << (actual==reference ? "YES" : "NO") << '\n';
    if (actual!=reference) throw std::runtime_error("Triangle count mismatch");
}

#ifdef __CUDACC__
#include <cuda_runtime.h>
inline void cudaCheck(cudaError_t error) {
    if (error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// RAII wrappers prevent GPU memory/event leaks, even on CUDA errors.
template<class T> struct DeviceBuffer {
    T* ptr=nullptr;
    explicit DeviceBuffer(size_t n) {
        if(n) cudaCheck(cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(T)));
    }
    ~DeviceBuffer(){ if(ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    void upload(const std::vector<T>& v) {
        if(!v.empty()) cudaCheck(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};
struct Event {
    cudaEvent_t handle;
    Event(){ cudaCheck(cudaEventCreate(&handle)); }
    ~Event(){ cudaEventDestroy(handle); }
    Event(const Event&)=delete;
    Event& operator=(const Event&)=delete;
};
inline double finishTiming(Event& start,Event& stop) {
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaEventRecord(stop.handle));
    cudaCheck(cudaEventSynchronize(stop.handle));
    float ms=0;
    cudaCheck(cudaEventElapsedTime(&ms,start.handle,stop.handle));
    return ms;
}
struct DeviceGraph {
    DeviceBuffer<int> rows, cols;
    explicit DeviceGraph(const CSR& c):rows(c.row_ptr.size()),cols(c.col_idx.size()) {
        rows.upload(c.row_ptr); cols.upload(c.col_idx);
    }
};
struct DeviceEdges {
    DeviceBuffer<int> u,v;
    int size;
    explicit DeviceEdges(const std::vector<Edge>& edges):u(edges.size()),v(edges.size()),size((int)edges.size()) {
        std::vector<int> a,b;
        a.reserve(edges.size()); b.reserve(edges.size());
        for(auto e:edges){a.push_back(e.first); b.push_back(e.second);}
        u.upload(a); v.upload(b);
    }
};
__device__ inline bool deviceHas(const int* rows,const int* cols,int u,int w) {
    int l=rows[u], r=rows[u+1]-1;
    while(l<=r){
        int mid=l+(r-l)/2;
        if(cols[mid]==w) return true;
        if(cols[mid]<w) l=mid+1; else r=mid-1;
    }
    return false;
}
__device__ inline Count warpSum(Count count) {
    for(int offset=16;offset>0;offset/=2)
        count+=__shfl_down_sync(0xffffffffu,count,offset);
    return count;
}
// One warp per undirected edge (u < v). Count only w > v.
__global__ void staticWarpKernel(const int* rows,const int* cols,
                                 const int* eu,const int* ev,int m,Count* total) {
    size_t tid=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t id=tid/32;
    int lane=threadIdx.x%32;
    if(id>=(size_t)m) return; // whole warp exits together
    int u=eu[id],v=ev[id],a=u,b=v;
    if(rows[a+1]-rows[a]>rows[b+1]-rows[b]){a=v;b=u;}
    Count count=0;
    for(long long i=(long long)rows[a]+lane;i<rows[a+1];i+=32){
        int w=cols[i];
        if(w>v && deviceHas(rows,cols,b,w)) ++count;
    }
    count=warpSum(count);
    if(lane==0) atomicAdd(total,count);
}
struct GPUResult {Count count; double kernel_ms;};
inline GPUResult gpuStaticWarp(const CSR& c,const std::vector<Edge>& edges) {
    if(edges.empty()) return {0,0};
    DeviceGraph g(c); DeviceEdges e(edges); DeviceBuffer<Count> total(1);
    cudaCheck(cudaMemset(total.ptr,0,sizeof(Count)));
    Event start,stop;
    constexpr int threads=256, warps=threads/32;
    int blocks=(e.size-1)/warps+1;
    cudaCheck(cudaEventRecord(start.handle));
    staticWarpKernel<<<blocks,threads>>>(g.rows.ptr,g.cols.ptr,e.u.ptr,e.v.ptr,e.size,total.ptr);
    double ms=finishTiming(start,stop);
    Count count=0;
    cudaCheck(cudaMemcpy(&count,total.ptr,sizeof(count),cudaMemcpyDeviceToHost));
    return {count,ms};
}
#endif
#endif
