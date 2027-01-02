#include "bench.h"
namespace qs {
constexpr int kMaxCommitLayers=16,kDim=128,kPool=4;
struct RowsView {
    const std::int32_t* positions;
    const std::int32_t* rope;
    const std::int32_t* valid; // null: every row live
    const std::int32_t* table_rows;
    int width;
    int batch;
    int axes;
    int group = 0; // rows a group of the union-sparse attention (0: min(width, 16))
    int first_group = 0; // the group a launch starts at (its grid counts from there)
};

__device__ __forceinline__ int rope_position(const RowsView& rows, int i, int b, int axis) {
    return rows.rope[(axis * rows.batch + b) * rows.width + i];
}
struct CommitLayers {
    const __nv_bfloat16* index_k[kMaxCommitLayers];
    __nv_bfloat16* tail_keys[kMaxCommitLayers];
    std::int32_t* tail_positions[kMaxCommitLayers];
};

// Grid (layers, B), 128 threads.
template <int Anchor>
__global__ void __launch_bounds__(128)
    qsa_commit_kernel(CommitLayers layers, RowsView rows, const std::int32_t* committed) {
    const int layer = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int width = rows.width, first = rows.positions[b * width];
    const int next      = first + committed[b] + Anchor;
    const int head      = max(next - 1, 0) / kPool * kPool; // first member of the last pool begun
    const int table_row = rows.table_rows[b];
    for (int rank = max(first, head); rank < next; ++rank) {
        layers
            .tail_keys[layer]
                      [(static_cast<std::int64_t>(table_row) * kPool + rank % kPool) * kDim + tid] =
            layers
                .index_k[layer][(static_cast<std::int64_t>(b) * width + rank - first) * kDim + tid];
    }
    if (head >= first && head < next && tid < rows.axes)
        layers.tail_positions[layer][table_row * rows.axes + tid] =
            rope_position(rows, head - first, b, tid);
}

// Grid (layers, B), 128 threads.
template <int Anchor>
__global__ void __launch_bounds__(128)
    qsa_commit_warps_kernel(CommitLayers layers, RowsView rows, const std::int32_t* committed) {
    const int layer = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int width = rows.width, first = rows.positions[b * width];
    const int next      = first + committed[b] + Anchor;
    const int head      = (next - 1) & ~(kPool - 1); // first member of the last pool begun
    const int table_row = rows.table_rows[b];
    static_assert(kPool == 4 && kDim == 128);
    // One warp per rank. Only warp zero owns the pool position.
    const int part = tid >> 5, lane = tid & 31;
    const int rank = head + part;
    if (rank < first || rank >= next) return;
    {
        const auto* in =
            layers.index_k[layer] + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        auto* out =
            layers.tail_keys[layer] + (static_cast<std::int64_t>(table_row) * kPool + part) * kDim;
        reinterpret_cast<uint2*>(out)[lane] = reinterpret_cast<const uint2*>(in)[lane];
    }
    if (tid < rows.axes)
        layers.tail_positions[layer][table_row * rows.axes + tid] =
            rope_position(rows, head - first, b, tid);
}

// The aux row of a slot (bytes from its start): the token history (2 I32), then from byte 256 the
// tails' keys (layer l: 128 x 4 BF16 at 256 + 1024 l), then their positions (layer l: 3 I32 at
// 256 + 1024 L + 12 l), L the bound QSA layers.
constexpr std::size_t kAuxKeys  = 256;
constexpr std::size_t kTailKeyB = 128 * 4 * 2;

struct SyncArgs {
    float* plane;
    std::int64_t slot_stride; // floats
    std::int64_t aux_offset;  // floats
    const std::int32_t* slots;
    const std::int32_t* token_slots; // of the working token history
    const std::int32_t* rows;
    std::int32_t* tokens;
    std::byte* tails;
    std::size_t layer_bytes;
    std::size_t key_bytes; // a layer's keys block (aligned), then its [3, rows], then its [1, rows]
    std::size_t pos_bytes;
    int layer_begin; // synced layers [layer_begin, layer_end)
    int layer_end;
    int bound_layers;
    int axes;
    bool tokens_too;
};

template <bool Store, bool Split>
__device__ __forceinline__ void sync_layer(SyncArgs a, int b, int part, int step,
                                           float* saved = nullptr) {
    const int slot = a.slots[b];
    const int row  = a.rows[b];
    if (slot < 0 || row < 0) { return; }
    auto* aux = reinterpret_cast<std::byte*>(
        (saved ? saved : a.plane + std::int64_t(slot) * a.slot_stride) + a.aux_offset);
    auto* aux_tokens = reinterpret_cast<std::int32_t*>(aux);
    if (a.tokens_too && (!Split || part == 0) && threadIdx.x < 2) {
        if constexpr (Store) {
            aux_tokens[threadIdx.x] = a.tokens[2 * a.token_slots[b] + threadIdx.x];
        } else {
            a.tokens[2 * a.token_slots[b] + threadIdx.x] = aux_tokens[threadIdx.x];
        }
    }
    auto* aux_pos = reinterpret_cast<std::int32_t*>(aux + kAuxKeys + kTailKeyB * a.bound_layers);
    for (int l = a.layer_begin + (Split ? part : 0); l < a.layer_end; l += Split ? step : 1) {
        std::byte* layer = a.tails + std::size_t(l) * a.layer_bytes;
        auto* keys       = reinterpret_cast<std::uint32_t*>(layer + std::size_t(row) * kTailKeyB);
        auto* aux_keys   = reinterpret_cast<std::uint32_t*>(aux + kAuxKeys + kTailKeyB * l);
        for (int i = threadIdx.x; i < int(kTailKeyB / 4); i += blockDim.x) {
            if constexpr (Store) {
                aux_keys[i] = keys[i];
            } else {
                keys[i] = aux_keys[i];
            }
        }
        auto* pos3 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes) + 3 * row;
        auto* pos1 = reinterpret_cast<std::int32_t*>(layer + a.key_bytes + a.pos_bytes) + row;
        if (threadIdx.x < 3) {
            std::int32_t* p = aux_pos + 3 * l + threadIdx.x;
            if constexpr (Store) {
                *p = a.axes == 3 ? pos3[threadIdx.x] : pos1[0];
            } else {
                pos3[threadIdx.x] = *p;
                if (threadIdx.x == 0) { pos1[0] = *p; }
            }
        }
    }
}

template <bool Store, bool Split>
__global__ void state_sync_kernel(SyncArgs a) {
    sync_layer<Store, Split>(a, blockIdx.x, blockIdx.y, gridDim.y);
}

struct Qwen4TailCut {
    float* aux;
    int end;
    int tokens[2];
};
struct Qwen4TailPrompt {
    const std::int32_t* row;
    int home;
    int begin;
    Qwen4TailCut cuts[3];
};
struct Qwen4TailGrid {
    Qwen4TailPrompt prompts[8];
    const std::int32_t* ranks;
    const std::int32_t* positions;
    const __nv_bfloat16* keys;
    int columns;
    int bound_layers;
    std::int32_t* tokens;
    std::byte* tails;
    std::size_t layer_bytes;
    std::size_t pos_offset;
};

// A block owns one layer of a single prompt. Each lane keeps its
// fraction of a working pool member across the capture boundaries.
template<class Word>
__global__ void publish_tail_kernel(const __grid_constant__ Qwen4TailGrid a){
    const auto& prompt=a.prompts[blockIdx.y];
    const int tid=threadIdx.x,layer=blockIdx.x,row=*prompt.row;
    constexpr int width=128*2/sizeof(Word);
    const int rank=tid/width,lane=tid%width;
    auto* store=a.tails+std::size_t(layer)*a.layer_bytes;
    auto* dest=reinterpret_cast<Word*>(store)+std::size_t(row)*4*width;
    auto* stored_position=reinterpret_cast<std::int32_t*>(store+a.pos_offset)+row;
    const auto* keys=reinterpret_cast<const Word*>(a.keys)+std::size_t(layer)*a.columns*width;
    Word key=dest[tid];
    int position=tid==0?*stored_position:0;
    int begin=prompt.begin;
    for(int i=0;i<3;i++){
        const auto& cut=prompt.cuts[i];
        if(!cut.aux)break;
        const int first=a.ranks[begin];
        const int next=first+(cut.end-begin);
        const int head=(next-1)&~3;
        const int member=head+rank;
        if(member>=first&&member<next)key=keys[std::size_t(begin+(member-first))*width+lane];
        if(tid==0&&head>=first)position=a.positions[begin+(head-first)];
        auto* image=reinterpret_cast<std::byte*>(cut.aux);
        auto* out=reinterpret_cast<Word*>(image+kAuxKeys+kTailKeyB*layer);
        out[tid]=key;
        if(!tid){
            auto* positions=reinterpret_cast<int*>(image+kAuxKeys+kTailKeyB*a.bound_layers)+3*layer;
            positions[0]=positions[1]=positions[2]=position;
        }
        if(!layer&&tid<2){
            reinterpret_cast<int*>(image)[tid]=cut.tokens[tid];
            if(i==2||!prompt.cuts[i+1].aux)a.tokens[2*prompt.home+tid]=cut.tokens[tid];
        }
        begin=cut.end;
    }
    dest[tid]=key;
    if(!tid)*stored_position=position;
}
void trial(int W,int Bn,int L,int mode,int shift,bool mtp){
 const int rows=Bn+3,slots=Bn*3+1;
 const int C=8192, S=3*C;
 const int keys=rows*256,pos3=((rows*3+63)/64)*64,pos1=((rows+63)/64)*64,step=keys+pos3+pos1;
 const int bound=L+int(mtp);
 Buf<int> state(step*bound),image(S*slots),tokens(2*Bn),table(Bn),dst(3*Bn),home(Bn),widths(Bn*3);
 std::vector<int> ii(Bn),dd(Bn*3),hh(Bn),len(Bn*3),pp,rr;
 Qwen4TailGrid plan{};
 int pieces=0;
 for(int b=0;b<Bn;b++){
    ii[b]=Bn+1-b;
    hh[b]=Bn-1-b;
    auto& p=plan.prompts[b];
    p.row=table.p+b;p.begin=int(pp.size());p.home=hh[b];
    int cuts=mode==0?1:mode==1?2:mode==2?3:b<2?2:1;
    int base=4*17*b+shift;
    for(int j=0;j<cuts;j++){
       int id=3*b+j;
       dd[id]=slots-1-id;
       len[id]=j==0?std::max(1,W-b*2):j==1?1:2;
       for(int t=0;t<len[id];t++){pp.push_back(base);rr.push_back(300+3*base);base++;}
       p.cuts[j]={reinterpret_cast<float*>(image.p+S*dd[id]+2*C),int(pp.size()),{int(rng()),int(rng())}};
       pieces++;
    }
 }
 int T=int(pp.size());
 Buf<int> resident(6*Bn);
 std::vector<int> known(resident.n);
 for(int b=0;b<Bn;b++)for(int j=0;j<3;j++)for(int i=0;i<2;i++)
    known[2*(Bn*j+hh[b])+i]=plan.prompts[b].cuts[j].tokens[i];
 resident.up(known);
 Buf<int> pos(T),rope(T),raw(T*L*64);
 auto values=[](size_t n){std::vector<int> data(n);for(int& x:data)x=int(rng());return data;};
 auto x=values(raw.n),tails=values(state.n),out=values(image.n),history=values(tokens.n);
 pos.up(pp);rope.up(rr);table.up(ii);dst.up(dd);home.up(hh);widths.up(len);raw.up(x);
 auto restore=[&](){state.up(tails);image.up(out);tokens.up(history);};
 auto expect=tails,saved=out,words=history;
 std::vector<CommitLayers> layers(pieces);
 std::vector<SyncArgs> sync(pieces);
 std::vector<RowsView> views(pieces);
 std::vector<int> index;
 int m=0;
 for(int b=0;b<Bn;b++){
   auto& pr=plan.prompts[b];int begin=pr.begin,row=ii[b];
   for(int j=0;j<3;j++){
      int id=3*b+j;
      auto& cut=pr.cuts[j];if(!cut.aux)break;
      int base=dd[id]*S+2*C;
      for(int l=0;l<L;l++){
         int next=pp[cut.end-1]+1,head=(next-1)/4*4;
         int key=l*step+row*256,p1=l*step+keys+pos3+row;
         for(int t=begin;t<cut.end;t++)if(pp[t]>=head){
           std::copy_n(x.begin()+64*(l*T+t),64,expect.begin()+key+64*(pp[t]%4));
           if(pp[t]==head)expect[p1]=rr[t];
         }
         std::copy_n(expect.begin()+key,256,saved.begin()+base+64+l*256);
         std::fill_n(saved.begin()+base+64+bound*256+l*3,3,expect[p1]);
         layers[m].index_k[l]=reinterpret_cast<B*>(raw.p+64*(l*T+begin));
         layers[m].tail_keys[l]=reinterpret_cast<B*>(state.p+step*l);
         layers[m].tail_positions[l]=state.p+step*l+keys+pos3;
      }
      for(int i=0;i<2;++i)words[hh[b]*2+i]=saved[base+i]=cut.tokens[i];
      views[m]={pos.p+begin,rope.p+begin,nullptr,table.p+b,len[id],1,1};
      sync[m]={reinterpret_cast<float*>(image.p),S,2*C,dst.p+id,home.p+b,table.p+b,tokens.p,
               reinterpret_cast<std::byte*>(state.p),size_t(step)*4,size_t(keys)*4,size_t(pos3)*4,0,L,bound,1,true};
      index.push_back(id);m++;begin=cut.end;
   }
 }
 plan.ranks=pos.p;plan.positions=rope.p;plan.keys=reinterpret_cast<B*>(raw.p);plan.columns=T;plan.bound_layers=bound;
 plan.tokens=tokens.p;plan.tails=reinterpret_cast<std::byte*>(state.p);plan.layer_bytes=step*4;plan.pos_offset=(keys+pos3)*4;
 for(int op:{38}){
  auto issued=sync;
  for(int i=0;i<pieces;++i)issued[i].tokens=resident.p+(index[i]%3)*2*Bn;
  auto launch=[&](bool cand){
    if(cand) {
       if(op==37)publish_tail_kernel<unsigned><<<dim3(L,Bn),256,0,s>>>(plan);
       else publish_tail_kernel<uint2><<<dim3(L,Bn),128,0,s>>>(plan);
       return;
    }
    for(int i=0;i<pieces;++i){
       int id=index[i];
       qsa_commit_warps_kernel<0><<<L,128,0,s>>>(layers[i],views[i],widths.p+id);
       if(L>1)state_sync_kernel<true,true><<<dim3(1,L),256,0,s>>>(issued[i]);
       else state_sync_kernel<true,false><<<1,256,0,s>>>(issued[i]);
    }
  };
  auto verify=[&](bool cand){
    restore();
    if(cand){launch(true);return;}
    for(int i=0;i<pieces;++i){
       int id=index[i];
       qsa_commit_warps_kernel<0><<<L,128,0,s>>>(layers[i],views[i],widths.p+id);
       CK(cudaMemcpyAsync(tokens.p+hh[id/3]*2,plan.prompts[id/3].cuts[id%3].tokens,8,cudaMemcpyHostToDevice,s));
       if(L>1)state_sync_kernel<true,true><<<dim3(1,L),256,0,s>>>(sync[i]);
       else state_sync_kernel<true,false><<<1,256,0,s>>>(sync[i]);
    }
  };
  check(verify,[&](bool){compare(expect,state.get());compare(saved,image.get());compare(words,tokens.get());compare(x,raw.get());});
  auto name="w"+std::to_string(op)+"f";
  bench(name.c_str(),W,Bn,L,pieces,shift+4*int(mtp)+8*mode,9,launch);
 }
}
void run(){
 for(int b:{1,2,3,5,7,8})for(int l:{1,8,12,16})for(int w:{2,17,85})for(int mode:{0,1,2,3}){
    if((mode==2&&b>1)||(mode==3&&b<4)||(mode==0&&b==1))continue;
    trial(w,b,l,mode,(w+l+b)%4,b%2);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");qs::run();CK(cudaStreamDestroy(s));return 0;}
