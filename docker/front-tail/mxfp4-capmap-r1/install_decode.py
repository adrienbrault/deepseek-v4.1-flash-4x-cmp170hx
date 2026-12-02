"""Install decode at Marlin post-load on the pinned A4NX parent (no stack plugin)."""
from importlib.util import find_spec
from pathlib import Path
import shutil

site = Path(find_spec("vllm").origin).resolve().parents[1]
src = Path(__file__).parent
for source, target in (
    ("mxfp4_v2_runtime.py", "dsv41_mxfp4_v2_runtime.py"),
    ("native_contract.py", "dsv41_mxfp4_contract.py"),
    ("LICENSE", "dsv41_mxfp4_v2.LICENSE"),
    ("NOTICE", "dsv41_mxfp4_v2.NOTICE"),
):
    shutil.copyfile(src / source, site / target)

path = site / "vllm_exl3/deepseek_v41.py"
anchor = "                    _method.apply = _partial(_native_depth_apply, _method.apply)"
s = path.read_text()
assert s.count(anchor) == 1
s = s.replace(anchor, '''                    if os.environ.get("VLLM_DSV41_MXFP4_V2") == "1":
                        from dsv41_mxfp4_v2_runtime import finish_capmapped_load
                        _method.process_weights_after_loading = _partial(
                            finish_capmapped_load, _method.process_weights_after_loading)
''' + anchor)
compile(s, str(path), "exec")
path.write_text(s)
