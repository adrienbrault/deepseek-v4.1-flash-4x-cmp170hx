// Same tile, default policies, invalid key/value, transpose loads/stores and
// int64 paired values as radixSortKVInPlace<float,int64,uint32,32,32>.
// No alternate NaN/zero comparator or ID tiebreaker is introduced.
__global__ void final_sort(float* values, int64_t* ids) {
  using LoadKeys = cb::BlockLoad<float, 32, 32, cb::BLOCK_LOAD_TRANSPOSE>;
  using LoadValues = cb::BlockLoad<int64_t, 32, 32, cb::BLOCK_LOAD_TRANSPOSE>;
  using Sort = cb::BlockRadixSort<float, 32, 32, int64_t>;
  using StoreKeys = cb::BlockStore<float, 32, 32, cb::BLOCK_STORE_TRANSPOSE>;
  using StoreValues = cb::BlockStore<int64_t, 32, 32, cb::BLOCK_STORE_TRANSPOSE>;
  __shared__ union {
    typename LoadKeys::TempStorage load_keys;
    typename LoadValues::TempStorage load_values;
    typename Sort::TempStorage sort;
    typename StoreKeys::TempStorage store_keys;
    typename StoreValues::TempStorage store_values;
  } tmp;
  float keys[32]; int64_t vals[32];
  union { float key; uint32_t radix; } invalid;
  invalid.radix=cb::Traits<float>::LOWEST_KEY;
  auto kp=values+blockIdx.x*K;
  auto vp=ids+blockIdx.x*K;
  LoadKeys(tmp.load_keys).Load(kp, keys, K, invalid.key);
  __syncthreads();
  LoadValues(tmp.load_values).Load(vp, vals, K, int64_t(0));
  __syncthreads();
  Sort(tmp.sort).SortDescending(keys, vals);
  __syncthreads();
  StoreKeys(tmp.store_keys).Store(kp, keys, K);
  __syncthreads();
  StoreValues(tmp.store_values).Store(vp, vals, K);
}

__global__ void store(const int64_t* ids, const int32_t* lens, int32_t* out) {
  for (int i=threadIdx.x; i<K; i+=blockDim.x)
    out[blockIdx.x*K+i] = i<lens[blockIdx.x] ? int32_t(ids[blockIdx.x*K+i]) : -1;
}
