#include <cuda_runtime.h>
#include "csr.hpp"

// The batch edge list is sorted lexicographically, with u < v.
__device__ bool batchHas(const int* eu,const int* ev,int m,int u,int v){
    if(u>v){int tmp=u;u=v;v=tmp;}
    int l=0,r=m-1;
    while(l<=r){
        int mid=l+(r-l)/2;
        int a=eu[mid],b=ev[mid];
        if(a==u && b==v) return true;
        if(a<u || (a==u && b<v)) l=mid+1;
        else r=mid-1;
    }
    return false;
}

// One warp per updated edge; classify each detected triangle by how
// many of its three edges belong to the same update batch.
__global__ void dynamicWarpKernel(const int* rows,const int* cols,
                                   const int* eu,const int* ev,int m,Count* totals){
    size_t tid=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t id=tid/32;
    int lane=threadIdx.x%32;
    if(id>=(size_t)m) return;
    int u=eu[id],v=ev[id],a=u,b=v;
    if(rows[a+1]-rows[a]>rows[b+1]-rows[b]){a=v;b=u;}
    Count c[3]={0,0,0};
    for(long long i=(long long)rows[a]+lane;i<rows[a+1];i+=32){
        int w=cols[i];
        // No w > v filter: every triangle touching this updated edge matters.
        if(deviceHas(rows,cols,b,w)){
            int k=1+batchHas(eu,ev,m,u,w)+batchHas(eu,ev,m,v,w);
            ++c[k-1];
        }
    }
    for(int i=0;i<3;++i){
        Count sum=warpSum(c[i]);
        if(lane==0) atomicAdd(totals+i,sum);
    }
}

GPUResult affectedGPU(const Graph& graph,const std::vector<Edge>& batch){
    if(batch.empty()) return {0,0};
    CSR csr=buildCSR(graph);
    DeviceGraph g(csr); DeviceEdges e(batch); DeviceBuffer<Count> totals(3);
    cudaCheck(cudaMemset(totals.ptr,0,3*sizeof(Count)));
    Event start,stop;
    constexpr int threads=256, warps=threads/32;
    int blocks=(e.size-1)/warps+1;
    cudaCheck(cudaEventRecord(start.handle));
    dynamicWarpKernel<<<blocks,threads>>>(g.rows.ptr,g.cols.ptr,e.u.ptr,e.v.ptr,e.size,totals.ptr);
    double ms=finishTiming(start,stop);
    std::array<Count,3> c{};
    cudaCheck(cudaMemcpy(c.data(),totals.ptr,3*sizeof(Count),cudaMemcpyDeviceToHost));
    return {inclusionExclusion(c),ms};
}

int main(){
    try {
        Graph g=readGraph();
        cudaCheck(cudaFree(0));
        auto start=Clock::now();
        auto initial=gpuStaticWarp(buildCSR(g),edgesOf(g));
        double init_ms=elapsed(start);
        Count total=initial.count;
        std::cout<<"Initial GPU kernel_ms="<<initial.kernel_ms<<" end_to_end_ms="<<init_ms<<'\n';
        printCheck(total,countStaticAdj(g));
        int batches=readBatchCount();
        for(int b=1;b<=batches;++b){
            auto batch=readBatch(g);
            start=Clock::now();
            Changes changes=normalizeBatch(g,batch);
            // Deletion kernel uses the old graph snapshot.
            auto destroyed=affectedGPU(g,changes.deletions);
            for(const auto& edge:changes.deletions) removeEdge(g,edge.first,edge.second);
            // Insertion kernel uses the graph after all new edges are inserted.
            for(const auto& edge:changes.insertions) addEdge(g,edge.first,edge.second);
            auto created=affectedGPU(g,changes.insertions);
            if (destroyed.count > total)
                throw std::runtime_error("Invalid destroyed triangle count");
            total=total-destroyed.count+created.count;
            double ms=elapsed(start);
            double rate=ms>0 ? 1000.0*batch.size()/ms : 0;
            std::cout<<"Batch "<<b<<" requests="<<batch.size()<<" inserted="<<changes.insertions.size()
                     <<" deleted="<<changes.deletions.size()<<" created="<<created.count
                     <<" destroyed="<<destroyed.count<<" GPU_kernel_ms="<<destroyed.kernel_ms+created.kernel_ms
                     <<" GPU_end_to_end_ms="<<ms<<" requests_per_second="<<rate<<'\n';
            // Verification is outside the timed region.
            printCheck(total,countStaticAdj(g));
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
