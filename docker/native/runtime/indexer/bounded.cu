// SPDX-License-Identifier: BSD-3-Clause
// FP32 contiguous mbtopk adaptation of PyTorch 08187d9e0. See NOTICE.md.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/cub.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

static_assert(CUB_VERSION == 300001, "This packet requires image CCCL 3.0.1");
namespace cb = at_cuda_detail::cub;
constexpr int K = 512;
constexpr int WIDTH = 262144;
constexpr int THREADS = 256;
constexpr uint32_t NINF = 0xff800000u;
constexpr uint32_t NINF_KEY = 0x007fffffu;

__device__ __forceinline__ uint32_t selection_key(uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ uint32_t prefix_bits(const float* row, int col, int length) {
  if (col >= length) return NINF;
  const volatile float* source = row+col;
  return __float_as_uint(*source);
}

__global__ void initialize(uint32_t* state, uint32_t* within, int rows, int bps) {
  int idx = blockIdx.x*THREADS+threadIdx.x;
  if (idx < rows*bps) within[idx] = 0;
  if (idx < rows) { state[2*idx]=0; state[2*idx+1]=K; }
}

// Same tiles as the full-width incumbent. The complete logical suffix is
// represented in counts, even though gather can stop at max(K,L).
__global__ __launch_bounds__(THREADS) void computeBlockDigitCounts(
    const float* x, const int32_t* lens, const uint32_t* state, short* counts,
    int bps, int ipt, int shift, uint32_t mask) {
  int block=blockIdx.x, row=block/bps, local=block%bps, tid=threadIdx.x;
  int tile=ipt*THREADS, start=local*tile, end=min(WIDTH, start+tile);
  int length=max(0, min(WIDTH, lens[row]));
  uint32_t desired=state[2*row];
  // Whole suffix tile: zero loads/atomics/shared synchronization.
  if (start >= length) {
    counts[block*256+tid] = ((NINF_KEY & mask)==desired &&
        tid==int((NINF_KEY>>shift)&255u)) ? end-start : 0;
    return;
  }
  __shared__ uint32_t hist[256];
  hist[tid]=0;
  __syncthreads();
  int live_end=min(end,length);
  for (int col=start+tid; col<live_end; col+=THREADS) {
    uint32_t key=selection_key(prefix_bits(x+row*WIDTH,col,length));
    if ((key&mask)==desired) atomicAdd(hist+((key>>shift)&255u),1u);
  }
  __syncthreads();
  uint32_t count=hist[tid];
  if ((NINF_KEY&mask)==desired && tid==int((NINF_KEY>>shift)&255u))
    count+=end-live_end;
  counts[block*256+tid]=count;
}

// Same global integer digit totals; select kth largest directly rather than
// the equivalent (WIDTH-K+1)th ascending rank. One block owns each row's state.
__global__ void computeDigitCumsum(const short* counts, uint32_t* state,
                                 int bps, int shift) {
  int row=blockIdx.x, tid=threadIdx.x;
  uint32_t total=0;
  for (int block=0; block<bps; ++block)
    total+=uint32_t(counts[(row*bps+block)*256+tid]);
  using Scan=cb::BlockScan<uint32_t,256>;
  __shared__ typename Scan::TempStorage tmp;
  // Reverse lanes make an ordinary inclusive scan a descending digit cumsum.
  __shared__ uint32_t histogram[256];
  histogram[tid]=total;
  __syncthreads();
  uint32_t cumulative;
  total=histogram[255-tid];
  Scan(tmp).InclusiveSum(total,cumulative);
  uint32_t rank=state[2*row+1];
  uint32_t before=cumulative-total;
  // All threads must snapshot old state before the owning thread updates it.
  __syncthreads();
  if (before<rank && rank<=cumulative) {
    state[2*row] |= uint32_t(255-tid)<<shift;
    state[2*row+1]=rank-before;
  }
}

__global__ __launch_bounds__(THREADS) void computeBlockWithinKCounts(
    const short* hist, const uint32_t* state, uint32_t* within,
    uint32_t* equals, int bps, int shift) {
  int block=blockIdx.x, row=block/bps, tid=threadIdx.x;
  int digit=(state[2*row]>>shift)&255u;
  using Reduce=cb::BlockReduce<uint32_t,256>;
  __shared__ typename Reduce::TempStorage tmp;
  uint32_t n=tid>digit ? uint32_t(hist[block*256+tid]) : 0;
  uint32_t total=Reduce(tmp).Sum(n);
  if (tid==0) {
    within[block]+=total;
    if (shift==0) equals[block]=uint32_t(hist[block*256+digit]);
  }
}

// bps<=256. Same inclusive per-row integer offsets as the incumbent CUB
// inclusive_sum_by_key, using one fixed block per row and two BlockScans.
__global__ void scanBlockCounts(uint32_t* within, uint32_t* equals, int bps) {
  int tid=threadIdx.x, offset=blockIdx.x*bps;
  using Scan=cb::BlockScan<uint32_t,256>;
  __shared__ typename Scan::TempStorage tmp;
  uint32_t a=tid<bps ? within[offset+tid] : 0, sum;
  Scan(tmp).InclusiveSum(a,sum);
  if (tid<bps) within[offset+tid]=sum;
  __syncthreads();
  a=tid<bps ? equals[offset+tid] : 0;
  Scan(tmp).InclusiveSum(a,sum);
  if (tid<bps) equals[offset+tid]=sum;
}

__global__ __launch_bounds__(THREADS) void gatherTopK(
    const float* x, const int32_t* lens, const uint32_t* state,
    const uint32_t* within, const uint32_t* equals, float* values,
    int64_t* ids, int bps, int ipt) {
  int block=blockIdx.x, row=block/bps, local=block%bps, tid=threadIdx.x;
  int length=max(0,min(WIDTH,lens[row])), bound=max(K,length);
  int start=local*ipt*THREADS, end=min(bound,start+ipt*THREADS);
  if (start>=bound) return;
  uint32_t desired=state[2*row];
  uint32_t strict=local ? within[block-1] : 0;
  uint32_t equal=within[row*bps+bps-1]+(local ? equals[block-1] : 0);
  using Scan=cb::BlockScan<uint32_t,256>;
  __shared__ typename Scan::TempStorage tmp;
  for (int tile=start; tile<end; tile+=THREADS) {
    int col=tile+tid;
    uint32_t bits=col<end ? prefix_bits(x+row*WIDTH,col,length) : NINF;
    uint32_t key=selection_key(bits);
    uint32_t yes=col<end && key>desired, index, total;
    Scan(tmp).ExclusiveSum(yes,index,total);
    __syncthreads();
    if (yes) { values[row*K+strict+index]=__uint_as_float(bits); ids[row*K+strict+index]=col; }
    strict+=total;
    if (equal<K) {
      yes=col<end && key==desired;
      Scan(tmp).ExclusiveSum(yes,index,total);
      __syncthreads();
      if (yes && equal+index<K) {
        values[row*K+equal+index]=__uint_as_float(bits); ids[row*K+equal+index]=col;
      }
      equal+=total;
    }
  }
}

#include "sort.inc"

void bounded_cuda(const at::Tensor& x, const at::Tensor& lens, const at::Tensor& values,
                  const at::Tensor& ids, const at::Tensor& out, const at::Tensor& hist,
                  const at::Tensor& state, const at::Tensor& counts) {
  c10::cuda::CUDAGuard guard(x.device());
  const auto stream=at::cuda::getCurrentCUDAStream();
  const int rows=x.size(0);
  // Exact get_items_per_thread CUDA formula from the pinned incumbent. Only
  // static ABI/device properties are read on host, never lens or row maxima.
  const cudaDeviceProp* prop=at::cuda::getCurrentDeviceProperties();
  int occupancy=std::min(prop->regsPerMultiprocessor/(40*256), prop->maxBlocksPerMultiProcessor);
  int denominator=prop->multiProcessorCount*occupancy*256;
  int ipt=std::max(4,std::min(64,(WIDTH*rows+denominator-1)/denominator));
  int bps=(WIDTH+ipt*256-1)/(ipt*256), blocks=rows*bps;
  auto h=hist.data_ptr<int16_t>();
  auto s=reinterpret_cast<uint32_t*>(state.data_ptr<int32_t>());
  auto w=reinterpret_cast<uint32_t*>(counts.data_ptr<int32_t>());
  auto e=w+rows*256;
  initialize<<<(blocks+255)/256,256,0,stream>>>(s,w,rows,bps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  uint32_t mask=0;
  for (int shift=24; shift>=0; shift-=8) {
    computeBlockDigitCounts<<<blocks,256,0,stream>>>(x.data_ptr<float>(),lens.data_ptr<int32_t>(),s,h,bps,ipt,shift,mask);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    computeDigitCumsum<<<rows,256,0,stream>>>(h,s,bps,shift);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    computeBlockWithinKCounts<<<blocks,256,0,stream>>>(h,s,w,e,bps,shift);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mask|=255u<<shift;
  }
  scanBlockCounts<<<rows,256,0,stream>>>(w,e,bps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gatherTopK<<<blocks,256,0,stream>>>(x.data_ptr<float>(),lens.data_ptr<int32_t>(),s,w,e,
      values.data_ptr<float>(),ids.data_ptr<int64_t>(),bps,ipt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  final_sort<<<rows,32,0,stream>>>(values.data_ptr<float>(),ids.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  store<<<rows,256,0,stream>>>(ids.data_ptr<int64_t>(),lens.data_ptr<int32_t>(),out.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
