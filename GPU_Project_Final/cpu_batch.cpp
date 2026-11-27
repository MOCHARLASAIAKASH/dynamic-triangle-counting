#include "csr.hpp"

int main(){
    try {
        Graph g=readGraph();
        Count total=countStaticAdj(g);
        std::cout<<"Initial triangles="<<total<<'\n';
        int batches=readBatchCount();
        for(int b=1;b<=batches;++b){
            auto batch=readBatch(g);
            auto start=Clock::now();
            Changes changes=normalizeBatch(g,batch);
            // Count destroyed triangles BEFORE deleting any affected edge.
            Count destroyed=affectedCPU(g,changes.deletions);
            for(const auto& edge:changes.deletions) removeEdge(g,edge.first,edge.second);
            // Count created triangles AFTER inserting all affected edges.
            for(const auto& edge:changes.insertions) addEdge(g,edge.first,edge.second);
            Count created=affectedCPU(g,changes.insertions);
            total=total-destroyed+created;
            double ms=elapsed(start);
            std::cout<<"Batch "<<b<<" requests="<<batch.size()<<" inserted="<<changes.insertions.size()
                     <<" deleted="<<changes.deletions.size()<<" created="<<created
                     <<" destroyed="<<destroyed<<" CPU_update_ms="<<ms<<'\n';
            printCheck(total,countStaticAdj(g));
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
