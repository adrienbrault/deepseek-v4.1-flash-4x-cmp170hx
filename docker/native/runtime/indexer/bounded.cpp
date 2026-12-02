// SPDX-License-Identifier: MIT
#include <torch/extension.h>

void bounded_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                  const at::Tensor&, const at::Tensor&, const at::Tensor&,
                  const at::Tensor&, const at::Tensor&);

void run(const at::Tensor& x, const at::Tensor& lens, const at::Tensor& values,
         const at::Tensor& ids, const at::Tensor& out,
         const at::Tensor& hist, const at::Tensor& state, const at::Tensor& counts) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 2,
              "expected CUDA FP32 rows x width");
  const auto rows = x.size(0);
  TORCH_CHECK(rows >= 3 && rows <= 24 && x.size(1) == 262144 &&
              x.is_contiguous() && x.storage_offset() == 0, "unsupported input ABI");
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, int64_t size) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                t.is_contiguous() && t.storage_offset() == 0 && t.numel() == size,
                "unsupported workspace/output ABI");
  };
  check(lens, at::kInt, rows);
  TORCH_CHECK((lens.dim() == 2 && lens.size(0) == rows && lens.size(1) == 1),
              "lens must be [rows,1]");
  check(values, at::kFloat, rows*512);
  check(ids, at::kLong, rows*512);
  check(out, at::kInt, rows*512);
  check(hist, at::kShort, rows*256*256);
  check(state, at::kInt, rows*2);
  check(counts, at::kInt, rows*256*2);
  for (const auto& t : {values, ids, out}) {
    TORCH_CHECK(t.dim() == 2 && t.size(0) == rows && t.size(1) == 512,
                "workspace/output must be [rows,512]");
  }
  // Every tensor must own disjoint storage. Reject views/aliases before launch.
  const at::Tensor ts[] = {x, lens, values, ids, out, hist, state, counts};
  for (int a=0; a<8; ++a)
    for (int b=a+1; b<8; ++b)
      TORCH_CHECK(!ts[a].is_alias_of(ts[b]), "aliased arguments");
  bounded_cuda(x, lens, values, ids, out, hist, state, counts);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Standalone bounded indexer (out, fixed workspaces)");
}
