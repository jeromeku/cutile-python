# VectorAddition Compilation Trace

## Quick Reference
- [VectorAddition kernels](../samples/VectorAddition.py#L14)
- [Kernel decorator -> TileDispatcher](../src/cuda/tile/_execution.py#L54)
- [Launch entry (_cext.launch)](../cext/tile_kernel.cpp#L1404)
- [IR construction & passes](../src/cuda/tile/_compile.py#L74)
- [Bytecode emission](../src/cuda/tile/_ir2bytecode.py#L813)
- [tileiras invocation](../src/cuda/tile/_compile.py#L332)
- [CUDA driver bindings](../cext/cuda_loader.h#L14)
- [Bytecode->MLIR logging](../src/cuda/tile/_compile.py#L97)

## Key Functions Index
| Function | File | Purpose |
|----------|------|---------|
| `vec_add` | `../samples/VectorAddition.py#L170` | Chooses tile sizes, grid, and dispatches ct.launch for 1D/2D adds. |
| `kernel.__init__` | `../src/cuda/tile/_execution.py#L93` | Wraps a Python function into a `TileDispatcher` with constant-arg flags and compile callback. |
| `cuda_tile_launch` | `../cext/tile_kernel.cpp#L1404` | C++ entry that validates stream/grid then forwards to `launch`. |
| `launch` | `../cext/tile_kernel.cpp#L1159` | Caches kernels by argument signature/constant values, compiles on miss, then calls `cuLaunchKernel`. |
| `_get_final_ir` | `../src/cuda/tile/_compile.py#L74` | Builds CuTile IR from Python AST and runs the optimization/type passes. |
| `generate_bytecode_for_kernel` | `../src/cuda/tile/_ir2bytecode.py#L813` | Lowers CuTile IR into TileIR bytecode for tileiras. |
| `_log_mlir` | `../src/cuda/tile/_compile.py#L97` | Converts bytecode to MLIR text when requested. |
| `compile_cubin` | `../src/cuda/tile/_compile.py#L332` | Invokes external `tileiras` compiler to produce a cubin. |
| `load_cuda_kernel` | `../cext/tile_kernel.cpp#L140` | Loads cubin via CUDA driver and resolves the kernel symbol. |

## Architecture Big Picture
- VectorAddition defines four `@ct.kernel` entry points and a Python wrapper (`vec_add`) that picks tile sizes, grid dimensions, and chooses a direct vs gather/scatter variant.
- Each decorated kernel becomes a C++ `TileDispatcher` holding constant-argument flags (so `TILE` specializations become unique kernels) and a Python compile callback.
- `ct.launch` enters the `_cext.launch` C++ shim, which validates stream/grid, converts Python tensors/lists to driver arguments, caches compiled kernels per (arg types, constants) and calls into Python to compile on cache miss.
- Compilation steps: Python AST → CuTile IR (with type inference/alias/token-order/loop passes) → TileIR bytecode → optional MLIR text → `tileiras` subprocess (MLIR pass manager + codegen) → cubin file.
- The cubin is loaded with CUDA driver APIs (`cuLibraryLoadFromFile`/`cuLibraryGetKernel`), then launched with `cuLaunchKernel`; subsequent launches reuse the cached kernel.

```mermaid
sequenceDiagram
    participant Py as Python VectorAddition.py
    participant Kernel as ct.kernel/TileDispatcher
    participant Launch as _cext.launch (C++)
    participant Compile as CompileCallback/_compile
    participant Bytecode as Bytecode+MLIR logging
    participant Tileiras as tileiras (external)
    participant Driver as CUDA Driver
    participant GPU as Kernel execution

    Py->>Kernel: define @ct.kernel functions
    Py->>Launch: ct.launch(stream, grid, kernel, args)
    Launch->>Compile: cache miss -> compile(args, tile_context)
    Compile->>Bytecode: _get_final_ir -> passes -> bytecode
    Bytecode-->>Compile: optional MLIR text dump
    Compile->>Tileiras: tileiras <bytecode> --gpu-name sm_XX
    Tileiras-->>Compile: cubin path + symbol
    Compile-->>Launch: return (cubin filename, func name)
    Launch->>Driver: cuLibraryLoadFromFile + cuLibraryGetKernel
    Launch->>Driver: cuLaunchKernel with packed args
    Driver-->>GPU: execute tile kernel
```

```mermaid
flowchart TD
    A[Python AST
VectorAddition.py] --> B[CuTile IR
_get_final_ir]
    B --> C[IR passes
 typeinfer/alias/token order
 rewrite/LICM/loop split/DCE]
    C --> D[TileIR bytecode
 bc.write_bytecode]
    D --> E[MLIR module
 bytecode_to_mlir_text]
    E --> F[cubin
 tileiras --gpu-name]
    F --> G[Driver load
 cuLibraryLoadFromFile]
    G --> H[cuLaunchKernel
 on stream]
```

```mermaid
classDiagram
    class kernel {
        +inherits TileDispatcher
        +_pyfunc
        +CompileCallback compile
    }
    class TileDispatcher {
        +constant_arg_flags
        +compile_func(pyargs, ctx)
    }
    class CompileCallback {
        +pyfunc
        +compiler_options
        +__call__(pyargs, ctx)
    }
    class TileLibrary {
        +func_name
        +fname_cubin
        +bytecode
        +final_ir
    }
    class TileContext {
        +config: TileContextConfig
    }
    class KernelFamily {
        +kernels_by_constants
    }
    class TileKernel {
        +CUkernel kernel
    }
    kernel --> TileDispatcher
    kernel --> CompileCallback
    CompileCallback --> TileLibrary
    TileDispatcher --> TileContext
    TileDispatcher --> KernelFamily
    KernelFamily --> TileKernel
```

## Execution Trace (frame-by-frame)

### 1) Python wrapper selects grid and enqueues launch
```python
# Source: ../samples/VectorAddition.py#L221
grid = (math.ceil(N / TILE), 1, 1)  # cover the 1D vector in TILE-sized blocks
kernel = vec_add_kernel_1d_gather if use_gather else vec_add_kernel_1d  # choose variant
ct.launch(torch.cuda.current_stream(), grid, kernel, (a, b, c, TILE))  # triggers compile+launch
```
State: `a`, `b`, `c` are CUDA tensors, `TILE` is annotated as `ConstInt` so treated as compile-time constant, and `grid` is a 3-tuple as expected by `_cext.launch`.

### 2) Kernel decoration installs the compile callback
```python
# Source: ../src/cuda/tile/_execution.py#L85
constant_flags = get_constant_arg_flags(function)          # mark ConstInt args (e.g., TILE)
compiler_options = CompilerOptions(num_ctas=num_ctas, occupancy=occupancy, opt_level=opt_level)
compile = _compile.CompileCallback(function, compiler_options)
super().__init__(constant_flags, compile)                  # C++ TileDispatcher stores callback
```
Each Python kernel becomes a `TileDispatcher` that knows which arguments specialize the kernel and how to invoke Python compilation later; direct calls are blocked (`__call__` raises) to force `ct.launch`.

### 3) C++ launch shim prepares arguments and caches kernels
```cpp
// Source: ../cext/tile_kernel.cpp#L1404
Result<CUstream> stream_res = parse_stream(stream_pyobj);          // handles torch/cupy/numba streams
Result<Grid> grid_res = parse_grid(grid_pyobj);                    // clamps dims <= 2^24
if (!launch(dispatcher_pyobj, *grid_res, *stream_res, kernel_args, num_kernel_args)) return nullptr;
```
`launch()` ([cext/tile_kernel.cpp#L1159](../cext/tile_kernel.cpp#L1159)) profiles argument Python types, maps them to parameter kinds, and groups them into a `KernelFamily`. If a specialization for the current constant values is missing, it calls `compile()`.

### 4) C++→Python compile bridge on cache miss
```cpp
// Source: ../cext/tile_kernel.cpp#L945
PyPtr compile_result = PyObject_CallFunctionObjArgs(dispatcher.compile_func.get(), pyargs_tuple.get(), py_tile_context, nullptr);
const char* cubin_filename = PyUnicode_AsUTF8(PyTuple_GET_ITEM(compile_result.get(), 0));
const char* cufunc_name    = PyUnicode_AsUTF8(PyTuple_GET_ITEM(compile_result.get(), 1));
Result<CudaKernel> cukernel = load_cuda_kernel(cubin_filename, cufunc_name);
```
`compile_func` is the Python `CompileCallback`, so the C++ layer simply forwards `pyargs` and a `TileContext` (default built from env in `init_default_tile_context`). The returned cubin is immediately loaded via the CUDA driver.

```python
# Source: ../src/cuda/tile/_compile.py#L222
def __call__(self, pyfunc_args, tile_context):
    lib = compile_tile(self.pyfunc, pyfunc_args, self.compiler_options, tile_context)
    return str(lib.fname_cubin), lib.func_name
```
The `CompileCallback` adapter ensures the C++ side receives file paths/symbol names instead of Python objects.

### 5) Python AST → CuTile IR → passes
```python
# Source: ../src/cuda/tile/_compile.py#L74
func_ir: ir.Function = get_function_ir(pyfunc, ir_ctx, call_site=None)    # ast.parse + _ast2ir
ir_args = func_ir.bind_arguments(args, get_constant_annotations(pyfunc))  # bind ConstInt/Tensor args
func_ir = infer_types_pass(func_ir, ir_args, pyfunc, tile_context)        # type + shape inference
eliminate_assign_ops(func_ir); dead_code_elimination_pass(func_ir)        # cleanups
alias_result = alias_analysis_pass(func_ir); token_order_pass(func_ir, alias_result)
rewrite_patterns(func_ir); hoist_loop_invariants(func_ir); split_loops(func_ir.root_block)
dead_code_elimination_pass(func_ir)
```
`get_function_ir` ([src/cuda/tile/_ast2ir.py#L11](../src/cuda/tile/_ast2ir.py#L11)) parses the Python source into an AST, wraps it in a dummy `if True:` to normalize indentation, and lowers it into CuTile IR (SSA vars, blocks, typed operations). The subsequent passes ensure well-typed IR, deterministic token ordering for memory ops, loop-invariant code motion, loop splitting, and DCE, producing the final CuTile IR for this specialization.

### 6) CuTile IR → TileIR bytecode (and optional MLIR text)
```python
# Source: ../src/cuda/tile/_compile.py#L160
with bc.write_bytecode(num_functions=1, buf=bytecode_buf) as writer:
    generate_bytecode_for_kernel(func_ir, compiler_options, sm_arch, writer, anonymize_debug_attr=False)
```
```python
# Source: ../src/cuda/tile/_ir2bytecode.py#L813
with writer.function(name=func_ir.qualname, parameter_types=param_type_ids, entry_point=True, hints={sm_arch: entry_hints}, debug_attr=func_debug_attr) as (builder, param_values):
    ctx = BytecodeContext(builder=builder, type_table=writer.type_table, debug_attr_map=debug_attr_map, global_section=writer.global_section, ir_ctx=func_ir.root_block.ctx, sm_arch=sm_arch)
    for var, start, end in zip(func_ir.parameters, param_offsets[:-1], param_offsets[1:]):
        ctx.set_values(var, list(param_values[start:end]))              # seed SSA args
    generate_bytecode_for_block(ctx, func_ir.root_block)               # emit bc.encode_* ops
```
Bytecode is a compact TileIR encoding (types via `TypeTable`, ops via `bc.encode_*`). When `CUDA_TILE_LOGS` contains `TILEIR`, `_log_mlir` ([src/cuda/tile/_compile.py#L97](../src/cuda/tile/_compile.py#L97)) calls `cuda.tile_internal._internal_cext.bytecode_to_mlir_text(bytecode_buf)` to dump an MLIR module prior to invoking the external compiler. `CUDA_TILE_DUMP_BYTECODE`/`CUDA_TILE_DUMP_TILEIR` can also persist the bytecode/MLIR files.

### 7) tileiras compile and MLIR pass manager
```python
# Source: ../src/cuda/tile/_compile.py#L332
command = [str(compiler_bin), str(fname_bytecode), "-o", str(fname_cubin)]
flags = ["--gpu-name", sm_arch, f"-O{compiler_hints.opt_level}", "--lineinfo"]
subprocess.run(command + flags, env=env, check=True, capture_output=True, timeout=timeout_sec)
```
`tileiras` (found in `_deps/bin`, `$PATH`, or `$CUDA_HOME/bin`) reconstructs MLIR from the bytecode, runs its internal MLIR pass manager, and emits a cubin. The Python side does not own the MLIR pass pipeline; it only prepares bytecode/MLIR text and shells out to the compiler.

### 8) CUDA driver load and kernel launch
```cpp
// Source: ../cext/tile_kernel.cpp#L124
CUresult res = g_cuLibraryLoadFromFile(&lib, filename, nullptr, nullptr, 0, nullptr, nullptr, 0);
res = g_cuLibraryGetKernel(&kernel, lib->get(), func_name);
// Source: ../cext/tile_kernel.cpp#L1273
res = g_cuLaunchKernel(reinterpret_cast<CUfunction>(kernel->cukernel.kernel),
                      grid.dims[0], grid.dims[1], grid.dims[2],
                      1, 1, 1, 0, launch_stream, helper->cuarg_pointers.data(), nullptr);
```
Argument packing (including list flattening and optional host-to-device copies for lists) happens earlier in `extract_cuda_args` and `stream_buffer_pool` helpers. All driver entry points are loaded via `cuGetProcAddress_v2` from `libcuda` (see ../cext/cuda_loader.h#L14), including context/stream helpers, `cuMemcpyHtoDAsync` for list payloads, and version checks (`cuDriverGetVersion` in `_cext.launch`).

## Where IR is emitted & how to view it
- CuTile IR text: set `CUDA_TILE_LOGS=CUTILEIR` (or include `CUTILEIR` in the comma-separated list). `_get_final_ir` prints `func_ir.to_string()` to stderr ([src/cuda/tile/_compile.py#L153](../src/cuda/tile/_compile.py#L153)).
- TileIR bytecode: set `CUDA_TILE_DUMP_BYTECODE=/tmp/dir` to write `.cutile` files ([src/cuda/tile/_compile.py#L170](../src/cuda/tile/_compile.py#L170)).
- TileIR MLIR: set `CUDA_TILE_LOGS=TILEIR` for stderr logging (requires `cuda.tile_internal`); or `CUDA_TILE_DUMP_TILEIR=/tmp/dir` to write `.cuda_tile.mlir` files ([src/cuda/tile/_compile.py#L181](../src/cuda/tile/_compile.py#L181)). `_log_mlir` is the only Python-side MLIR emission; the main MLIR pass manager lives inside `tileiras`.
- Crash artifacts: `CUDA_TILE_ENABLE_CRASH_DUMP=1` zips bytecode + CuTile IR on compiler errors ([src/cuda/tile/_compile.py#L114](../src/cuda/tile/_compile.py#L114)).

## External dependencies needed to compile/launch
- `tileiras` CLI (TileIR compiler) discovered via `_find_compiler_bin()` ([src/cuda/tile/_compile.py#L244](../src/cuda/tile/_compile.py#L244)), searched in the package `_deps`, `$PATH`, `$CUDA_HOME/bin`, or default toolkit paths.
- CUDA driver (`libcuda` / `nvcuda.dll`): loaded through `ctypes` ([src/cuda/tile/_load_libcuda.py#L1](../src/cuda/tile/_load_libcuda.py#L1)) and `cuGetProcAddress_v2`; functions include `cuLibraryLoadFromFile`, `cuLibraryGetKernel`, `cuLaunchKernel`, context/stream APIs, memory alloc/copy, and event helpers ([cext/cuda_loader.h#L14](../cext/cuda_loader.h#L14)).
- Optional `cuda.tile_internal._internal_cext` to turn bytecode into MLIR text for logging/dumping.
- Runtime tensor providers: torch/CuPy/Numba streams are supported for argument extraction (`parse_stream`, `extract_cuda_args` paths in ../cext/tile_kernel.cpp).

## How to inspect IR at each level
1. **CuTile IR**: `CUDA_TILE_LOGS=CUTILEIR` when running VectorAddition; stderr prints the typed IR after all Python-side passes.
2. **TileIR bytecode**: set `CUDA_TILE_DUMP_BYTECODE=/tmp/bytecode` and inspect the `.cutile` file emitted next to the source filename/line.
3. **TileIR MLIR**: `CUDA_TILE_LOGS=TILEIR` or `CUDA_TILE_DUMP_TILEIR=/tmp/mlir` (requires `cuda.tile_internal`).
4. **Post-MLIR lowering**: run `tileiras <bytecode> --gpu-name sm_XY -o out.cubin --emit-llvm` (if supported by your tileiras build) or inspect the cubin with `nvdisasm` after the compile step invoked in `compile_cubin`.

## CUDA Toolkit APIs used
- Driver symbols loaded at startup include `cuLibraryLoadFromFile`, `cuLibraryGetKernel`, `cuLaunchKernel`, `cuCtx*` helpers, `cuStream*` helpers, `cuMemcpyHtoDAsync`, `cuMemAlloc/Free`, and `cuDriverGetVersion` ([cext/cuda_loader.h#L14](../cext/cuda_loader.h#L14)). Calls occur in `tile_kernel.cpp` during stream/context resolution, list argument marshaling, cubin loading, and kernel launch.
- `_load_libcuda.py` selects `libcuda.so.1`/`nvcuda.dll` and passes `cuGetProcAddress_v2` into the C++ loader ([src/cuda/tile/_load_libcuda.py#L1](../src/cuda/tile/_load_libcuda.py#L1)), so no static linking against the toolkit is required at import time.
