# VectorAddition.py End-to-End Compilation & Launch Trace

This document traces a single call to `vec_add` in
[`../samples/VectorAddition.py`](../samples/VectorAddition.py#L170)
all the way down to a CUDA kernel launch, with an emphasis on:

- How the Python kernel source is parsed and lowered through IR levels.
- Where CuTile IR, TileIR bytecode, and MLIR are emitted.
- Where the MLIR pass manager actually runs.
- What external tools and CUDA APIs are involved.
- How the compiled kernel is cached and launched.

The focus is on the 1D path, but the 2D/gather variants follow exactly
the same compilation pipeline.

---

## Quick Reference (Clickable Source Links)

- VectorAddition sample:
  - Wrapper and test harness:
    - [`vec_add`](../samples/VectorAddition.py#L170)
    - `__main__` test cases: [`../samples/VectorAddition.py#L255`](../samples/VectorAddition.py#L255)
  - Kernels:
    - [`vec_add_kernel_1d`](../samples/VectorAddition.py#L14)
    - [`vec_add_kernel_2d`](../samples/VectorAddition.py#L52)
    - [`vec_add_kernel_1d_gather`](../samples/VectorAddition.py#L86)
    - [`vec_add_kernel_2d_gather`](../samples/VectorAddition.py#L125)

- Python cuTile front-end:
  - Public API exports (`launch`, `kernel`): [`../src/cuda/tile/__init__.py#L13`](../src/cuda/tile/__init__.py#L13)
  - Kernel decorator → `TileDispatcher`: [`kernel` class](../src/cuda/tile/_execution.py#L54)

- Python compilation pipeline:
  - AST → CuTile IR: [`get_function_ir`](../src/cuda/tile/_ast2ir.py#L18)
  - IR optimization passes & final IR:
    - `_get_final_ir`: [`../src/cuda/tile/_compile.py#L74`](../src/cuda/tile/_compile.py#L74)
    - `compile_tile`: [`../src/cuda/tile/_compile.py#L132`](../src/cuda/tile/_compile.py#L132)
  - CuTile IR → TileIR bytecode:
    - `generate_bytecode_for_kernel`: [`../src/cuda/tile/_ir2bytecode.py#L813`](../src/cuda/tile/_ir2bytecode.py#L813)
  - Bytecode → cubin (external compiler):
    - `compile_cubin` → `tileiras`: [`../src/cuda/tile/_compile.py#L164`](../src/cuda/tile/_compile.py#L164)

- C++ cuTile runtime & CUDA driver:
  - C++ `TileDispatcher` and compile callback:
    - Struct and init: [`../cext/tile_kernel.cpp#L931`](../cext/tile_kernel.cpp#L931)
  - `ct.launch` entry point:
    - Python binding → C: [`launch` export](../src/cuda/tile/__init__.py#L13)
    - `_cext.launch` implementation:
      [`cuda_tile_launch`](../cext/tile_kernel.cpp#L1404)
  - Compile-on-demand and kernel cache:
    - `compile(TileDispatcher& ...)`: [`../cext/tile_kernel.cpp#L945`](../cext/tile_kernel.cpp#L945)
    - `KernelFamily::kernels_by_constants`: [`../cext/tile_kernel.cpp#L931`](../cext/tile_kernel.cpp#L931)
  - CUDA driver loading & launch:
    - `load_cuda_kernel` (cubin → `CUkernel`): [`../cext/tile_kernel.cpp#L104`](../cext/tile_kernel.cpp#L104)
    - `g_cuLibraryLoadFromFile` / `g_cuLibraryGetKernel`: [`../cext/tile_kernel.cpp#L70`](../cext/tile_kernel.cpp#L70)
    - Launch via `cuLaunchKernel`: [`../cext/tile_kernel.cpp#L1273`](../cext/tile_kernel.cpp#L1273)
  - Driver symbol loading (`cuGetProcAddress_v2`):
    - `cuGetProcAddress_v2` pointer: [`../src/cuda/tile/_load_libcuda.py#L10`](../src/cuda/tile/_load_libcuda.py#L10)
    - CUDA driver function list: [`../cext/cuda_loader.h#L14`](../cext/cuda_loader.h#L14)

---

## Key Functions Index

| Function / Symbol | File | Purpose |
|-------------------|------|---------|
| `vec_add_kernel_1d` | `../samples/VectorAddition.py#L14` | 1D direct tiled vector add kernel. |
| `vec_add_kernel_2d` | `../samples/VectorAddition.py#L52` | 2D direct tiled matrix add kernel. |
| `vec_add_kernel_1d_gather` | `../samples/VectorAddition.py#L86` | 1D gather/scatter variant with boundary-safe indexing. |
| `vec_add_kernel_2d_gather` | `../samples/VectorAddition.py#L125` | 2D gather/scatter variant with masked edges. |
| `vec_add` | `../samples/VectorAddition.py#L170` | High-level wrapper that picks tiles, grid, and kernel, then calls `ct.launch`. |
| `kernel.__init__` | `../src/cuda/tile/_execution.py#L93` | Wraps a Python function into a `_cext.TileDispatcher` with constant-arg flags and compile callback. |
| `CompileCallback.__call__` | `../src/cuda/tile/_compile.py#L222` | Python-side entry for compilation, returns `(cubin_filename, func_name)`. |
| `_get_final_ir` | `../src/cuda/tile/_compile.py#L74` | Builds CuTile IR from Python AST and runs all Python-side passes. |
| `generate_bytecode_for_kernel` | `../src/cuda/tile/_ir2bytecode.py#L813` | Lowers CuTile IR into TileIR bytecode. |
| `_log_mlir` | `../src/cuda/tile/_compile.py#L97` | Converts TileIR bytecode to MLIR text for logging/dumping. |
| `compile_cubin` | `../src/cuda/tile/_compile.py#L164` | Invokes external `tileiras` compiler to emit a cubin from bytecode. |
| `TileDispatcher` (C++) | `../cext/tile_kernel.cpp#L931` | Holds constant-arg flags and Python `compile_func` callback. Base for Python `ct.kernel` objects. |
| `compile` (C++) | `../cext/tile_kernel.cpp#L945` | Calls Python `compile_func`, then loads the resulting cubin via CUDA driver. |
| `cuda_tile_launch` | `../cext/tile_kernel.cpp#L1404` | Implements `_cext.launch`: validates arguments, resolves stream/grid, packs kernel args, and launches kernels. |
| `load_cuda_kernel` | `../cext/tile_kernel.cpp#L104` | Wraps `cuLibraryLoadFromFile`/`cuLibraryGetKernel` to load kernels from cubins. |
| `FOREACH_CUDA_FUNCTION_TO_LOAD` | `../cext/cuda_loader.h#L14` | Enumerates all CUDA driver APIs dynamically loaded via `cuGetProcAddress_v2`. |

---

## Big Picture: From `vec_add` Call to CUDA Kernel

At a high level, a call to:

```python
ct.launch(torch.cuda.current_stream(), grid, vec_add_kernel_1d, (a, b, c, TILE))
```

in [`vec_add`](../samples/VectorAddition.py#L170) causes the following sequence:

1. **Python wrapper & decorator**  
   - `@ct.kernel` wraps `vec_add_kernel_1d` in a Python `kernel` object which *inherits* from
     the C++ `TileDispatcher` type and stores:
     - A bitmask telling which arguments are compile-time constants (e.g. `TILE`).
     - A Python `CompileCallback` used on first launch to compile this kernel for a given
       argument signature and constant values.

2. **Launch into C++ extension**  
   - `ct.launch` is a direct import of `_cext.launch`
     ([`__init__.py`](../src/cuda/tile/__init__.py#L13)).  
   - The C function `cuda_tile_launch`
     ([`tile_kernel.cpp#L1404`](../cext/tile_kernel.cpp#L1404)):
     - Validates the driver version (via `cuDriverGetVersion`).
     - Converts the `torch.cuda.Stream` into a `CUstream` (`parse_stream`).
     - Parses `grid` into a `Grid` struct (`parse_grid`).
     - Ensures the third arg is a `TileDispatcher` instance (your kernel).

3. **Argument classification & caching**  
   - The C++ runtime analyzes Python argument types (`classify_arg`) to decide how to
     marshal them (tensor vs scalar vs list), and computes a **kernel family + constants key**:
     - Family: parameter kinds (`Array`, `Integer`, `List`, …) → `KernelFamily`.
     - Key: the tuple of constant argument values (e.g. `TILE=256`).
   - If this `(family, constants)` pair has no compiled kernel yet, C++ calls back into Python
     via `dispatcher.compile_func` (`CompileCallback.__call__`) to compile a new cubin.

4. **Python compilation**  
   - `CompileCallback.__call__` invokes `compile_tile`:
     - Python function → AST → CuTile IR (SSA) → type/alias/order/loop passes →
       final CuTile IR.
     - CuTile IR → TileIR bytecode.
     - (Optional) Bytecode → MLIR text for logging.
     - Bytecode file → `tileiras` external compiler → cubin.
   - Returns `(cubin_filename, func_name)` to C++.

5. **CUDA driver loading & launch**  
   - C++ loads the cubin with CUDA driver APIs:
     - `cuLibraryLoadFromFile` → `CUlibrary`.
     - `cuLibraryGetKernel` → `CUkernel` handle.
   - Arguments are packed into a contiguous `cuargs` array; list arguments may allocate a
     small device buffer via `cuMemAlloc` plus `cuMemcpyHtoDAsync`.
   - The kernel is launched via `cuLaunchKernel` on the specified stream and grid.

6. **Subsequent launches**  
   - The `(family, constants)` → `TileKernel` entry is cached, so future `ct.launch`
     calls for the same signature skip the entire Python compilation pipeline and go
     directly to `cuLaunchKernel`.

The rest of this document walks through each stage in detail, frame-by-frame.

---

## Call Chain Overview (Mermaid Sequence Diagram)

```mermaid
sequenceDiagram
    participant User as Python User Code
    participant VecAdd as vec_add wrapper
    participant KernelObj as ct.kernel object<br/>(TileDispatcher)
    participant LaunchPy as ct.launch (Python)
    participant LaunchC as cuda_tile_launch (C++)
    participant CompileC as compile (C++ dispatcher)
    participant CompilePy as CompileCallback / compile_tile
    participant TileIR as Bytecode & MLIR logging
    participant Tileiras as tileiras compiler
    participant Driver as CUDA Driver API
    participant GPU as GPU Kernel

    User->>VecAdd: vec_add(a, b, use_gather)
    VecAdd->>KernelObj: select kernel + TILE, grid
    VecAdd->>LaunchPy: ct.launch(stream, grid, kernel, args)
    LaunchPy->>LaunchC: _cext.launch(...)
    LaunchC->>CompileC: cache miss → compile(dispatcher, pyargs,...)
    CompileC->>CompilePy: dispatcher.compile_func(pyargs_tuple, TileContext)
    CompilePy->>CompilePy: _get_final_ir(pyfunc, args, ctx)
    CompilePy->>TileIR: generate_bytecode_for_kernel(...)
    TileIR-->>CompilePy: bytecode_buf (+ optional MLIR text)
    CompilePy->>Tileiras: tileiras bytecode --gpu-name sm_XX
    Tileiras-->>CompilePy: cubin file path
    CompilePy-->>CompileC: (cubin_filename, func_name)
    CompileC->>Driver: cuLibraryLoadFromFile + cuLibraryGetKernel
    CompileC-->>LaunchC: TileKernel{CUkernel}
    LaunchC->>Driver: cuLaunchKernel(grid, stream, args...)
    Driver-->>GPU: execute kernel
    GPU-->>User: results visible in tensors
```

---

## Dataflow Overview (Mermaid Flowchart)

```mermaid
flowchart TD
    A[Python source<br/>VectorAddition.py<br/>@ct.kernel functions] --> B[Python AST<br/>get_function_ir]
    B --> C[CuTile IR (Function)<br/>_get_final_ir]
    C --> C2[IR Passes:<br/>typeinfer, alias, token order,<br/>rewrite_patterns, LICM, loop_split, DCE]
    C2 --> D[TileIR Bytecode<br/>generate_bytecode_for_kernel<br/>bc.write_bytecode]
    D --> E[MLIR module (TILEIR dialect)<br/>_log_mlir / bytecode_to_mlir_text]
    D --> F[Bytecode file (.bytecode)]
    F --> G[tileiras CLI<br/>MLIR pass manager + codegen]
    G --> H[cubin file (.cubin)]
    H --> I[CUDA driver load<br/>cuLibraryLoadFromFile / cuLibraryGetKernel]
    I --> J[Kernel launch<br/>cuLaunchKernel on CUstream]
    J --> K[Results in GPU tensors<br/>(torch / CuPy / DLPack)]
```

---

## Components & Relationships (Mermaid Class Diagram)

```mermaid
classDiagram
    class kernel {
        +inherits TileDispatcher (C++)
        +_pyfunc : Python function
        +__init__(function, num_ctas, occupancy, opt_level)
    }

    class TileDispatcher {
        +constant_arg_flags : Vec[bool]
        +compile_func : PyObject*
        +default_context_dispatcher : TileContextDispatcher
    }

    class CompileCallback {
        +pyfunc : Callable
        +compiler_options : CompilerOptions
        +__call__(pyfunc_args, tile_context) -> (str, str)
    }

    class TileLibrary {
        +func_name : str
        +fname_cubin : Path
        +bytecode : bytes
        +final_ir : ir.Function
    }

    class KernelFamily {
        +kernels_by_constants : HashMap<Vec<int64_t>, TileKernel>
    }

    class TileKernel {
        +cukernel : CudaKernel
    }

    class CudaKernel {
        +lib : CudaLibrary
        +kernel : CUkernel
    }

    class TileContext {
        +config : ContextConfig (Python object)
    }

    kernel --> TileDispatcher
    kernel --> CompileCallback
    CompileCallback --> TileLibrary
    TileDispatcher --> TileContextDispatcher
    TileContextDispatcher --> KernelFamily
    KernelFamily --> TileKernel
    TileKernel --> CudaKernel
    TileLibrary --> TileContext
    TileDispatcher --> TileContext
```

---

## Stage 1: Python Entry – `vec_add` and `@ct.kernel`

### 1.1 Kernel definitions in `VectorAddition.py`

The user-visible kernels are declared as:

```python
@ct.kernel
def vec_add_kernel_1d(a, b, c, TILE: ConstInt):  # L14
    bid = ct.bid(0)                               # L33
    a_tile = ct.load(a, index=(bid,), shape=(TILE,))  # L39
    b_tile = ct.load(b, index=(bid,), shape=(TILE,))  # L40
    sum_tile = a_tile + b_tile                    # L44
    ct.store(c, index=(bid,), tile=sum_tile)      # L49
```

([`../samples/VectorAddition.py#L14`](../samples/VectorAddition.py#L14))

Key points:

- The `@ct.kernel` decorator transforms the plain Python function into a **kernel object**
  that cannot be called directly. It instead becomes a descriptor with embedded
  compiler configuration.
- The parameter `TILE: ConstInt` uses `ct.Constant[int]`
  ([`../samples/VectorAddition.py#L11`](../samples/VectorAddition.py#L11)) so `TILE` is treated
  as a **compile-time constant**, giving separate specialized kernels for each tile size.

The `vec_add` wrapper selects the kernel and grid:

```python
def vec_add(a: torch.Tensor, b: torch.Tensor, use_gather: bool = False) -> torch.Tensor:  # L171
    ...
    if a.dim() == 1:
        N = a.shape[0]                                      # L213
        TILE = min(1024, 2 ** math.ceil(math.log2(N))) if N > 0 else 1  # L219
        grid = (math.ceil(N / TILE), 1, 1)                  # L224
        kernel = vec_add_kernel_1d_gather if use_gather else vec_add_kernel_1d  # L226
        ct.launch(torch.cuda.current_stream(), grid, kernel, (a, b, c, TILE))   # L227
```

([`../samples/VectorAddition.py#L171`](../samples/VectorAddition.py#L171))

Here `ct.launch` dispatches to the C++ extension and `kernel` is an instance of
`cuda.tile._execution.kernel` described next.

### 1.2 `ct.kernel` → Python `kernel` class → C++ `TileDispatcher`

The Python decorator is defined in
[`../src/cuda/tile/_execution.py#L54`](../src/cuda/tile/_execution.py#L54):

```python
class kernel(TileDispatcher):                                  # L54
    ...
    def __new__(cls, function=None, /, **kwargs):              # L85
        if function is None:                                   # L86
            def decorate(func):                                # L87
                return kernel(func, **kwargs)                  # L88
            return decorate                                   # L89
        return super().__new__(cls, function, **kwargs)        # L91

    def __init__(self,
                 function=None,
                 /, *,
                 num_ctas=None,
                 occupancy=None,
                 opt_level=3):                                 # L93-L98
        if not isinstance(function, FunctionType):             # L99
            raise TypeError("`kernel` decorator must be ...")

        from cuda.tile._compiler_options import CompilerOptions
        from cuda.tile._const_utils import get_constant_arg_flags
        from cuda.tile import _compile

        constant_flags = get_constant_arg_flags(function)      # L106
        compiler_options = CompilerOptions(
            num_ctas=num_ctas,
            occupancy=occupancy,
            opt_level=opt_level
        )                                                      # L107-L111
        compile = _compile.CompileCallback(function, compiler_options)  # L112
        super().__init__(constant_flags, compile)              # L113
        self._pyfunc = function                                # L114

    def __call__(self, *args, **kwargs):                       # L116
        raise TypeError("Tile kernels cannot be called directly...")
```

State and invariants:

- **On decorator application**:
  - `constant_flags` is a `tuple[bool]` indicating which Python arguments should be treated
    as constants (e.g. `TILE` in `vec_add_kernel_1d`).
  - `compiler_options` encodes optimization level and occupancy hints.
  - `compile` is a `CompileCallback` object that knows how to build a cubin for this Python
    function when requested by C++.
- The `super().__init__` call invokes the C++ `TileDispatcher_init` constructor
  ([`../cext/tile_kernel.cpp#L1346`](../cext/tile_kernel.cpp#L1346)), which:
  - Copies `constant_flags` into the C++ `TileDispatcher.constant_arg_flags`.
  - Stores `compile_func = newref(compile)` in C++ so it can be called later.
- After construction, the Python kernel instance contains both:
  - **Python metadata** (`_pyfunc`, `compiler_options`).
  - A C++ **dispatcher object** with a pointer back to the Python `compile` callback.

---

## Stage 2: `ct.launch` into C++ and Kernel Caching

### 2.1 Python `ct.launch` → C function `cuda_tile_launch`

The public `ct.launch` symbol is simply re-exported from the extension:

```python
from cuda.tile._cext import launch   # ../src/cuda/tile/__init__.py#L13
```

The implementation lives in C++ as `cuda_tile_launch` in
[`../cext/tile_kernel.cpp#L1404`](../cext/tile_kernel.cpp#L1404):

```cpp
static PyObject* cuda_tile_launch(PyObject* mod, PyObject* const* args, Py_ssize_t nargs) {
    if (g_driver_version == 0) {                              // L1405
        CUresult res = g_cuDriverGetVersion(&g_driver_version);
        ...
    }
    if (g_driver_version < MIN_DRIVER_VERSION) { ... }        // L1411-L1417

    if (nargs != 4)
        return PyErr_Format(PyExc_TypeError, "Wrong number of arguments ...");  // L1420-L1421

    PyObject* stream_pyobj = args[0];
    Result<CUstream> stream_res = parse_stream(stream_pyobj); // L1423-L1425

    PyObject* grid_pyobj = args[1];
    Result<Grid> grid_res = parse_grid(grid_pyobj);           // L1427-L1429

    PyObject* dispatcher_pyobj = args[2];
    if (!PyObject_TypeCheck(dispatcher_pyobj, &TileDispatcher_type)) { ... }    // L1431-L1433

    PyObject* kernel_args = args[3];
    ...
    // later: calls launch(dispatcher_pyobj, *grid_res, *stream_res, kernel_args, num_kernel_args)
}
```

Inputs and outputs:

- **Inputs**: `(stream, grid, kernel, kernel_args)` from Python.
- **Preconditions**:
  - CUDA driver version ≥ `MIN_DRIVER_VERSION` (13000) checked via `cuDriverGetVersion`.
  - `kernel` must be an instance of `TileDispatcher_type`, which is the C++ base class
    backing Python `ct.kernel`.
- **Output**: on success, returns `None` to Python after enqueuing the kernel on `stream`.

### 2.2 Kernel family, argument profiles, and compile-on-demand

The C++ `TileDispatcher` and `KernelFamily` types are defined at
[`../cext/tile_kernel.cpp#L931`](../cext/tile_kernel.cpp#L931):

```cpp
struct TileDispatcher {
    Vec<bool> constant_arg_flags;                // L931-L933
    PyPtr compile_func;
    TileContextDispatcher default_context_dispatcher;
};

struct KernelFamily : SimpleRefcount<KernelFamily> {
    using KernelMap = HashMap<Vec<int64_t>, TileKernel>;
    KernelMap kernels_by_constants;              // L931, L924-L928
};
```

Down in `launch` (C++ function that actually does the work) we see:

```cpp
KernelFamily::KernelMap& kernel_map = profile->family->kernels_by_constants;   // L1220
TileKernel* kernel = kernel_map.find(helper->constants);                       // L1221
if (!kernel) {
    // Slowest path: need to compile a new kernel
    Result<TileKernel> res = compile(dispatcher, pyargs, num_pyargs, g_default_tile_context); // L1224
    ...
    kernel = kernel_map.insert(std::move(helper->constants), std::move(*res)); // L1227
}
...
CUresult res = g_cuLaunchKernel(
    reinterpret_cast<CUfunction>(kernel->cukernel.kernel),
    grid.dims[0], grid.dims[1], grid.dims[2],
    1, 1, 1, 0, launch_stream, helper->cuarg_pointers.data(), nullptr);        // L1273-L1279
```

Key points:

- **Argument classification**:
  - Earlier in `launch`, arguments are classified into `PythonArgKind` / `ParameterKind`
    (`TorchTensorDlpack`, `Integer`, `List`, etc.), and a per-`TileDispatcher` **profile**
    is created.
  - `constant_arg_flags` from Python are used while collecting `helper->constants` – a
    `Vec<int64_t>` representing the compile-time constants (e.g., `TILE_X`, `TILE_Y`).
- **Kernel cache**:
  - For a given `KernelFamily` and specific constant values, `kernel_map` caches the
    resulting `TileKernel`, which holds a `CudaKernel{CUlibrary, CUkernel}`.
  - On cache **miss**, the `compile` function is invoked to compile a new kernel.

---

## Stage 3: C++ → Python Compile Callback

The C++ `compile` function is at
[`../cext/tile_kernel.cpp#L945`](../cext/tile_kernel.cpp#L945):

```cpp
static Result<TileKernel> compile(TileDispatcher& dispatcher,
                                  PyObject* const* pyargs,
                                  Py_ssize_t num_pyargs,
                                  PyObject* py_tile_context) {
    PyPtr pyargs_tuple = steal(PyTuple_New(num_pyargs));              // L949
    ...
    for (Py_ssize_t i = 0; i < num_pyargs; ++i)
        PyTuple_SET_ITEM(pyargs_tuple.get(), i, Py_NewRef(pyargs[i])); // L952-L953

    PyPtr compile_result = steal(PyObject_CallFunctionObjArgs(
            dispatcher.compile_func.get(), pyargs_tuple.get(), py_tile_context, nullptr)); // L955-L956
    ...
    PyObject* py_cubin_filename = PyTuple_GET_ITEM(compile_result.get(), 0);   // L967
    PyObject* py_cufunc_name = PyTuple_GET_ITEM(compile_result.get(), 1);      // L968
    ...
    Result<CudaKernel> cukernel = load_cuda_kernel(cubin_filename, cufunc_name); // L983
    ...
    return TileKernel{std::move(*cukernel)};                                   // L986
}
```

Frame summary:

- **Inputs**:
  - `dispatcher`: C++ `TileDispatcher` with `compile_func` pointing to the Python
    `CompileCallback` created earlier.
  - `pyargs`: Python kernel arguments `(a, b, c, TILE, ...)`.
  - `py_tile_context`: Python `TileContext` object, holding compiler configuration (log keys,
    timeout, temp dir, crash-dump enable, etc.).
- **Operation**:
  - Builds a Python `tuple` of arguments and calls `dispatcher.compile_func(pyargs_tuple, py_tile_context)`.
  - Expects a 2-tuple `(cubin_filename: str, func_name: str)`.
  - Immediately calls `load_cuda_kernel(cubin_filename, func_name)`, which uses the CUDA
    driver to load a `CUkernel`.
- **Output**:
  - Returns a `TileKernel` struct with a ready-to-launch `CUkernel`. This is then cached in
    `KernelFamily::kernels_by_constants`.

On the Python side, `dispatcher.compile_func` is the `CompileCallback` defined at
[`../src/cuda/tile/_compile.py#L216`](../src/cuda/tile/_compile.py#L216):

```python
@dataclass
class CompileCallback:
    pyfunc: Callable                               # L219
    compiler_options: CompilerOptions

    def __call__(self, pyfunc_args, tile_context): # L222
        lib = compile_tile(self.pyfunc, pyfunc_args,
                           self.compiler_options, tile_context)
        return str(lib.fname_cubin), lib.func_name # L223-L224
```

So the **core compilation pipeline** is encapsulated in `compile_tile`.

---

## Stage 4: Python AST → CuTile IR (`_get_final_ir`)

### 4.1 `compile_tile` high level

`compile_tile` is defined in
[`../src/cuda/tile/_compile.py#L132`](../src/cuda/tile/_compile.py#L132):

```python
@global_compiler_lock
def compile_tile(pyfunc, args, compiler_options: CompilerOptions,
                 context: TileContext = default_tile_context) -> TileLibrary:  # L132-L135
    func_ir = _get_final_ir(pyfunc, args, context)               # L136

    if 'CUTILEIR' in context.config.log_keys:                    # L153
        code = (f"==== CuTile IR for {func_ir.qualname}==== \n\n"
                f"{func_ir.to_string(include_loc=False)}\n\n")
        print(f'\n{code}', file=sys.stderr)

    sm_arch = get_sm_arch()                                      # L158

    bytecode_generator = functools.partial(
        generate_bytecode_for_kernel, func_ir, compiler_options, sm_arch)  # L160-L161

    bytecode_buf = bytearray()
    with bc.write_bytecode(num_functions=1, buf=bytecode_buf) as writer:    # L163-L165
        bytecode_generator(writer, anonymize_debug_attr=False)

    if 'TILEIR' in context.config.log_keys:                      # L167
        _log_mlir(bytecode_buf)
    ...
    # Debug dumping of bytecode and MLIR omitted here; see below.
    ...
    with tempfile.NamedTemporaryFile(suffix='.bytecode', prefix=func_ir.qualname,
                                     dir=context.config.temp_dir, delete=False) as f:  # L198-L201
        f.write(bytecode_buf)
        f.flush()
        cubin_file = compile_cubin(f.name, compiler_options, sm_arch,
                                   timeout_sec=context.config.compiler_timeout_sec)    # L203-L205

    return TileLibrary(func_ir.qualname, cubin_file, bytecode_buf, func_ir)           # L213
```

Frame summary:

- **Inputs**:
  - `pyfunc`: the Python kernel function (e.g. `vec_add_kernel_1d`).
  - `args`: actual Python kernel arguments, so constants and tensor shapes are available.
  - `context.config`: logging, temp dir, and timeout settings (derived from env).
- **Outputs**:
  - `TileLibrary` containing:
    - `final_ir`: the optimized CuTile IR (`ir.Function`).
    - `bytecode`: TileIR bytecode buffer.
    - `fname_cubin`: `Path` to the generated `.cubin`.

### 4.2 `_get_final_ir`: AST → untyped IR → fully-typed CuTile IR

`_get_final_ir` in
[`../src/cuda/tile/_compile.py#L74`](../src/cuda/tile/_compile.py#L74) performs the
Python-side lowering:

```python
def _get_final_ir(pyfunc, args, tile_context) -> ir.Function:
    ir_ctx = ir.IRContext()                                      # L75
    func_ir: ir.Function = get_function_ir(pyfunc, ir_ctx, call_site=None)  # L76
    ir_args = func_ir.bind_arguments(args, get_constant_annotations(pyfunc)) # L77
    func_ir = infer_types_pass(func_ir, ir_args, pyfunc, tile_context)       # L78
    eliminate_assign_ops(func_ir)                               # L79
    dead_code_elimination_pass(func_ir)                         # L80

    if not CUDA_TILE_TESTING_DISABLE_TOKEN_ORDER:               # L82
        alias_result = alias_analysis_pass(func_ir)             # L83
        token_order_pass(func_ir, alias_result)                 # L84

    rewrite_patterns(func_ir)                                   # L86

    hoist_loop_invariants(func_ir)                              # L88-L90

    split_loops(func_ir.root_block)                             # L92
    dead_code_elimination_pass(func_ir)                         # L93
    return func_ir                                              # L94
```

Breaking down:

1. **Python source → initial IR** (`get_function_ir`)  
   - `get_function_ir` uses Python’s `inspect` and `ast` modules to parse the function
     source into an abstract syntax tree (AST) and then builds an IR function:

   ```python
   def get_function_ir(pyfunc: Callable, ir_ctx: ir.IRContext,
                       call_site: Optional[ir.Loc]) -> ir.Function:  # L18
       pyfunc = getattr(pyfunc, "__wrapped__", pyfunc)               # L21
       source_lines, first_line = inspect.getsourcelines(pyfunc)    # L24
       header_line = "if True:\n "                                  # L43
       indented_source = header_line + " ".join(source_lines)       # L44
       mod = ast.parse(indented_source)                             # L45
       ...
       ctx = _Context(inspect.getfile(pyfunc), first_line, func_globals,
                      call_site, pyfunc, ir_ctx)                    # L58
       func = _ast2ir(func_def, ctx)                                # L60
       return func
   ```

   ([`../src/cuda/tile/_ast2ir.py#L18`](../src/cuda/tile/_ast2ir.py#L18))

   - The dummy `if True:` block is used to normalize indentation; `_Context.get_loc` keeps
     track of the original source file and line ranges so IR locations point back to
     `VectorAddition.py`.

2. **IR argument binding**  
   - `func_ir.bind_arguments(args, get_constant_annotations(pyfunc))` associates the
     runtime arguments (tensors, constants) with IR parameters and constant annotations.
   - This is where the actual **constant values** (e.g. `TILE=256`) become available to
     the passes and later specializations.

3. **Type inference & simplification passes**  
   - `infer_types_pass` computes static types for all values based on the function body,
     argument types (tensor shapes, dtypes), and tiling constructs.
   - `eliminate_assign_ops` and initial `dead_code_elimination_pass` clean up trivial
     assignments and unreachable code.

4. **Alias and token-order analysis**  
   - `alias_analysis_pass` and `token_order_pass` ensure memory-effectful operations
     (loads, stores, atomics) are correctly ordered and can be reasoned about for
     reordering/hoisting.

5. **Pattern rewriting & loop optimization**  
   - `rewrite_patterns` performs IR-level pattern rewrites (e.g., recognizing tiled
     access patterns, simplifying sequences of operations).
   - `hoist_loop_invariants` moves invariant computations out of loops.
   - `split_loops` breaks loops into canonical forms for codegen and further optimizations.
   - A final `dead_code_elimination_pass` removes IR that became unused after splitting.

At the end, `func_ir` is a fully-typed, optimized CuTile IR representation of
`vec_add_kernel_*`, with precise source locations back to `VectorAddition.py`.

---

## Stage 5: CuTile IR → TileIR Bytecode → MLIR

### 5.1 Bytecode generation (`generate_bytecode_for_kernel`)

In `compile_tile`, after `_get_final_ir`, the IR is converted to TileIR bytecode via
`generate_bytecode_for_kernel`:

```python
bytecode_generator = functools.partial(generate_bytecode_for_kernel,
                                       func_ir, compiler_options, sm_arch)     # L160-L161

bytecode_buf = bytearray()
with bc.write_bytecode(num_functions=1, buf=bytecode_buf) as writer:           # L163
    bytecode_generator(writer, anonymize_debug_attr=False)                     # L165
```

`generate_bytecode_for_kernel` is implemented in
[`../src/cuda/tile/_ir2bytecode.py#L813`](../src/cuda/tile/_ir2bytecode.py#L813):

```python
def generate_bytecode_for_kernel(func_ir: Function,
                                 compiler_options: CompilerOptions,
                                 sm_arch: str,
                                 writer: bc.BytecodeWriter,
                                 anonymize_debug_attr: bool):                    # L813-L817
    target_options = compiler_options.specialize_for_target(sm_arch)             # L818
    entry_hints = bc.EntryHints(num_cta_in_cga=target_options.num_ctas,
                                occupancy=target_options.occupancy)             # L819-820

    param_type_ids = []
    param_offsets = []
    for param in func_ir.parameters:                                            # L824
        param_offsets.append(len(param_type_ids))
        ty = param.get_type()
        param_type_ids.extend(typeid_tuple(writer.type_table, ty))              # L827
    ...
    with writer.function(name=func_ir.qualname,
                         parameter_types=param_type_ids,
                         result_types=(),
                         entry_point=True,
                         hints={sm_arch: entry_hints},
                         debug_attr=func_debug_attr) as (builder, param_values): # L833-L838
        ctx = BytecodeContext(builder=builder,
                              type_table=writer.type_table,
                              debug_attr_map=debug_attr_map,
                              global_section=writer.global_section,
                              ir_ctx=func_ir.root_block.ctx,
                              sm_arch=sm_arch)                                   # L839-L844

        for var, start, end in zip(func_ir.parameters, param_offsets[:-1],
                                   param_offsets[1:], strict=True):             # L846-L848
            values = list(param_values[start:end])
            ctx.set_values(var, values)                                         # L849

        generate_bytecode_for_block(ctx, func_ir.root_block)                    # L851
```

And `generate_bytecode_for_block` iterates over each IR operation:

```python
def generate_bytecode_for_block(ctx: BytecodeContext, block: Block):            # L796
    for op in block.operations:
        with ctx.loc(op.loc):
            result_values = op.generate_bytecode(ctx)                           # L800
            ...
            for result_var, val_tuple in zip(op.result_vars, result_values, strict=True):
                ctx.set_values(result_var, val_tuple)                           # L804-L806
```

Key points:

- CuTile IR ops implement `generate_bytecode`, so this pass is a **structured IR→bytecode
  lowering**.
- `BytecodeWriter` encodes:
  - Type table entries (including tensor shapes, strides, tiles).
  - Function entry with `EntryHints` (occupancy, CTA count).
  - Operation sequences in a compact encoded form.
- The resulting `bytecode_buf` is a serialized TileIR program; it is:
  - Kept in-memory for logging.
  - Written to a temporary `.bytecode` file for the external compiler (`tileiras`).

### 5.2 MLIR emission and where the pass manager runs

Python has two ways to turn bytecode into MLIR text. The in-memory logging path is `_log_mlir`:

```python
def _log_mlir(bytecode_buf):
    try:
        from cuda.tile_internal import _internal_cext           # L98
    except ImportError:
        print("Can't print MLIR ...", file=sys.stderr)          # L101
        return

    try:
        text = _internal_cext.bytecode_to_mlir_text(bytecode_buf)  # L105
    except Exception:
        ...
        return

    print(f"Lowering\n==== TILEIR MLIR module ====\n\n{text}", file=sys.stderr)   # L111
```

([`../src/cuda/tile/_compile.py#L97`](../src/cuda/tile/_compile.py#L97))

The MLIR logging/dumping hooks in `compile_tile`:

- **Logging to stderr** when `TILEIR` is in `context.config.log_keys`:

```python
if 'TILEIR' in context.config.log_keys:
    _log_mlir(bytecode_buf)                                     # L167-L168
```

- **Writing MLIR to files** when `CUDA_TILE_DUMP_TILEIR` is set:

```python
if CUDA_TILE_DUMP_TILEIR is not None:                          # L181
    from cuda.tile_internal._internal_cext import bytecode_to_mlir_text
    mlir_text = bytecode_to_mlir_text(bytecode_buf)            # L183-L184
    ...
    path = os.path.join(
        CUDA_TILE_DUMP_TILEIR,
        f"{base_filename}.ln{func_ir.loc.line}.cuda_tile.mlir")# L188-L190
    ...
    print(mlir_text, file=f)                                   # L192
```

**Where is the MLIR pass manager run?**

- The Python side **only reconstructs MLIR text from TileIR bytecode** for logging
  and debugging.
- The **real MLIR pass pipeline** – including lowering to LLVM or SASS – lives inside the
  external `tileiras` compiler, which is invoked from `compile_cubin` (next section).
  Python does not manage that pass pipeline; it just launches the compiler with the
  bytecode file.

---

## Stage 6: External Compiler – `tileiras` and `compile_cubin`

`compile_cubin` in
[`../src/cuda/tile/_compile.py#L164`](../src/cuda/tile/_compile.py#L164) wraps the call
to the external TileIR compiler `tileiras`:

```python
def compile_cubin(
        fname_bytecode: str,
        compiler_options: CompilerOptions,
        sm_arch: str,
        timeout_sec: Optional[int]) -> Path:                      # L164-L168
    compiler_bin, bin_path, ld_path = _find_compiler_bin()       # L169
    fname_cubin = Path(fname_bytecode).with_suffix(".cubin")     # L170
    compiler_hints = compiler_options.specialize_for_target(sm_arch)

    command = [
        str(compiler_bin),
        str(fname_bytecode),
        "-o",
        str(fname_cubin),
    ]                                                             # L176-L180

    flags = [
        "--gpu-name",
        sm_arch,
        f"-O{compiler_hints.opt_level}",
        "--lineinfo"
    ]                                                             # L182-L187

    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ld_path
    env['PATH'] = bin_path
    subprocess.run(command + flags, env=env, check=True,
                   capture_output=True, timeout=timeout_sec)      # L193-L196

    return fname_cubin                                            # L205
```

External dependencies:

- **Executable**: `tileiras`
  - Located via `_find_compiler_bin`, which searches:
    - The package’s `_deps/bin` directory.
    - System `PATH`.
    - `$CUDA_HOME/bin` or a default CUDA Toolkit installation directory.
- **Input**: TileIR bytecode file `fname_bytecode`.
- **Output**: NVIDIA cubin file (`fname_cubin`).
- **Flags**:
  - `--gpu-name sm_XY`: selects the target compute capability. `sm_arch` is computed by
    `get_sm_arch` using `get_compute_capability` from the C++ extension
    ([`../src/cuda/tile/_compile.py#L145`](../src/cuda/tile/_compile.py#L145)).
  - `-O<level>`: optimization level.
  - `--lineinfo`: embeds line info for debugging/profiling.

Within `tileiras`:

- The bytecode is reinterpreted as MLIR (TILEIR dialect).
- `tileiras` owns the **MLIR pass manager** and likely runs:
  - Tiling, vectorization, memory coalescing, and scheduling passes.
  - Lowering to LLVM IR / NVVM / PTX.
  - Invocation of `ptxas` or equivalent to generate the final cubin.

This is outside Python’s control; Python only observes success/failure and returns the
cubin path.

---

## Stage 7: CUDA Driver APIs – Loading and Launching the Kernel

### 7.1 Driver symbol loading and dependencies

The C++ code does not link directly against CUDA driver symbols; instead, it uses
`cuGetProcAddress_v2` from `libcuda` / `nvcuda.dll`, loaded via Python:

```python
if os.name == 'nt':
    _dll = CDLL("nvcuda.dll")                 # L10-L11
else:
    _dll = CDLL("libcuda.so.1")               # L12-L13
_cuGetProcAddress_v2 = _dll["cuGetProcAddress_v2"]  # L14
cuGetProcAddress_v2_ptrptr = ctypes.addressof(_cuGetProcAddress_v2)  # L16
```

([`../src/cuda/tile/_load_libcuda.py#L10`](../src/cuda/tile/_load_libcuda.py#L10))

The C++ helper header lists all driver functions to be loaded:

```cpp
#define FOREACH_CUDA_FUNCTION_TO_LOAD(X) \
    X(cuInit, 2000) \
    X(cuLibraryLoadFromFile, 12000) \
    X(cuLibraryUnload, 12000) \
    X(cuLibraryGetKernel, 12000) \
    X(cuGetErrorString, 6000) \
    X(cuLaunchKernel, 7000) \
    X(cuPointerGetAttribute, 4000) \
    X(cuCtxPushCurrent, 4000) \
    X(cuCtxPopCurrent, 4000) \
    X(cuCtxGetCurrent, 4000) \
    X(cuCtxSetCurrent, 4000) \
    X(cuCtxGetDevice, 2000) \
    X(cuCtxGetId, 12000) \
    X(cuDeviceGet, 2000) \
    X(cuDeviceGetAttribute, 2000) \
    X(cuDevicePrimaryCtxRetain, 7000) \
    X(cuDriverGetVersion, 2020) \
    X(cuEventCreate, 2000) \
    X(cuEventDestroy, 2000) \
    X(cuEventQuery, 2000) \
    X(cuEventRecord, 2000) \
    X(cuMemAlloc, 3020) \
    X(cuMemAllocHost, 3020) \
    X(cuMemFree, 3020) \
    X(cuMemFreeHost, 2000) \
    X(cuMemcpyHtoDAsync, 3020) \
    X(cuStreamCreate, 2000) \
    X(cuStreamGetCtx, 9020) \
    X(cuStreamGetId, 12000) \
    X(cuStreamIsCapturing, 10000) \
    X(cuStreamSynchronize, 7000) \
    X(cuStreamWaitEvent, 7000)
```

([`../cext/cuda_loader.h#L14`](../cext/cuda_loader.h#L14))

So the **CUDA Toolkit APIs used** include:

- Context and device management: `cuInit`, `cuCtx*`, `cuDevice*`.
- Kernel module & library loading: `cuLibraryLoadFromFile`, `cuLibraryGetKernel`, `cuLibraryUnload`.
- Kernel launch: `cuLaunchKernel`.
- Memory management: `cuMemAlloc`, `cuMemFree`, `cuMemAllocHost`, `cuMemFreeHost`.
- Async copies for list arguments and internal buffers: `cuMemcpyHtoDAsync`.
- Streams and events: `cuStreamCreate`, `cuStreamGetCtx`, `cuStreamIsCapturing`,
  `cuStreamSynchronize`, `cuStreamWaitEvent`, `cuEvent*`.
- Driver version query: `cuDriverGetVersion`.

### 7.2 Cubin load and kernel handle acquisition

`load_cuda_kernel` in
[`../cext/tile_kernel.cpp#L104`](../cext/tile_kernel.cpp#L104) wraps library loading:

```cpp
static Result<CudaKernel> load_cuda_kernel(const char* filename, const char* func_name) {
    Result<CudaLibrary> lib = load_cuda_library(filename);                    // L104
    if (!lib.is_ok()) return ErrorRaised;

    CUkernel kernel;
    CUresult res = g_cuLibraryGetKernel(&kernel, lib->get(), func_name);      // L110
    if (res == CUDA_SUCCESS)
        return CudaKernel{std::move(*lib), kernel};                           // L111

    return raise(PyExc_RuntimeError,
                 "Failed to get kernel %s from library %s: %s",
                 func_name, filename, get_cuda_error(res));                   // L114
}
```

The underlying `load_cuda_library` uses `g_cuLibraryLoadFromFile`:

```cpp
static Result<CudaLibrary> load_cuda_library(const char* filename) {
    CUlibrary lib;
    CUresult res = g_cuLibraryLoadFromFile(&lib, filename,
                                           nullptr, nullptr, 0, nullptr, nullptr, 0); // L60-L67
    ...
    return CudaLibrary(lib);
}
```

So the cubin produced by `tileiras` is treated as a **CUDA library** from which individual
kernels (symbol names returned by `CompileCallback`) are extracted.

### 7.3 Kernel launch

Once the `TileKernel` is available in the cache, the launch path ends with:

```cpp
helper->cuarg_pointers.clear();
for (Word& arg : helper->cuargs)
    helper->cuarg_pointers.push_back(&arg);                        // L1269-L1271

CUresult res = g_cuLaunchKernel(
        reinterpret_cast<CUfunction>(kernel->cukernel.kernel),
        grid.dims[0], grid.dims[1], grid.dims[2],
        1, 1, 1, // block size set by driver
        0,       // shared memory size set by driver
        launch_stream,
        helper->cuarg_pointers.data(),
        nullptr);                                                   // L1273-L1279
```

([`../cext/tile_kernel.cpp#L1273`](../cext/tile_kernel.cpp#L1273))

Argument marshalling:

- Tensor arguments (e.g., `a`, `b`, `c`) are converted to device pointers via DLPack or
  `__cuda_array_interface__`.
- Integer constants (e.g., `TILE`) are stored in the `Word` union as `i32`/`i64`.
- List arguments, when present, are flattened into a small host buffer, copied to device
  via `cuMemcpyHtoDAsync`, and then the device pointer is substituted into the argument
  list.

The block dimensions are **not set explicitly** in this code; the driver decides them
based on metadata embedded in the cubin (produced by `tileiras`).

---

## Stage 8: Where IR is Emitted and How to View It

You can inspect the various IR levels for `VectorAddition.py` as follows:

1. **CuTile IR (high-level IR)**  
   - Controlled via the logging key `CUTILEIR` in `TileContext.config.log_keys`.  
   - When enabled (for example by setting `CUDA_TILE_LOGS=CUTILEIR` in your environment),
     `compile_tile` prints the typed CuTile IR to stderr:

   ```python
   if 'CUTILEIR' in context.config.log_keys:
       code = (f"==== CuTile IR for {func_ir.qualname}==== \n\n"
               f"{func_ir.to_string(include_loc=False)}\n\n")   # L153-L155
       print(f'\n{code}', file=sys.stderr)                      # L156
   ```

2. **TileIR bytecode**  
   - If `CUDA_TILE_DUMP_BYTECODE` is set to a directory path, `compile_tile` writes
     the bytecode buffer to a `.cutile` file:

   ```python
   if CUDA_TILE_DUMP_BYTECODE is not None:                       # L170
       ...
       path = os.path.join(CUDA_TILE_DUMP_BYTECODE,
                           f"{base_filename}.ln{func_ir.loc.line}.cutile")  # L174-L175
       with open(path, "wb") as f:
           f.write(bytecode_buf)                                # L177-L178
   ```

   The file name encodes the source filename and the line where the kernel is defined, so
   you can correlate it with `VectorAddition.py`.

3. **TileIR MLIR module**  
   - **Logging to stderr** when `TILEIR` is in `log_keys`:

     ```bash
     CUDA_TILE_LOGS=TILEIR python samples/VectorAddition.py
     ```

     This calls `_log_mlir(bytecode_buf)` and prints the reconstructed MLIR module.

   - **Writing MLIR to disk** when `CUDA_TILE_DUMP_TILEIR` is set:

     ```python
     path = os.path.join(
         CUDA_TILE_DUMP_TILEIR,
         f"{base_filename}.ln{func_ir.loc.line}.cuda_tile.mlir")  # L188-L190
     print(f"Dumping TILEIR MLIR module to file:{path}", file=sys.stderr)
     ```

     You can then open the `.cuda_tile.mlir` file in an editor to inspect the full MLIR.

4. **Post-MLIR lowering**  
   - The `tileiras` tool may support further debug flags like `--emit-llvm`. If enabled,
     you can capture intermediate representations:
     - E.g., run `tileiras` manually on the dumped `.bytecode` file, passing additional
       flags, and inspect the generated LLVM IR or PTX.
   - Once the cubin is produced, you can use `nvdisasm` on the `.cubin` returned by
     `compile_cubin` to see SASS.

5. **Crash dumps (bytecode + IR bundle)**  
   - If `TileContext.config.enable_crash_dump` is true (e.g., via
     `CUDA_TILE_ENABLE_CRASH_DUMP=1`), then on compiler errors `compile_tile` will
     create a zip archive containing:
     - The bytecode.
     - CuTile IR (`.cutileir`).
     - A `debug_info.txt` file with compiler flags, version, and cuTile version.

---

## Stage 9: External Libraries Needed to Compile and Run

Summarizing external dependencies involved when compiling `VectorAddition.py`:

- **TileIR compiler: `tileiras`**  
  - Located by `_find_compiler_bin` (`../src/cuda/tile/_compile.py#L244`).
  - Must be available in:
    - Package `_deps/bin`, or
    - `PATH`, or
    - `$CUDA_HOME/bin`, or
    - Standard CUDA Toolkit installation paths (`/usr/local/cuda*` on Linux).
  - Owns the MLIR pass manager and backend code generation.

- **CUDA driver (`libcuda.so.1` / `nvcuda.dll`)**  
  - Loaded dynamically via `ctypes` in `_load_libcuda.py`.
  - All driver functions enumerated in `FOREACH_CUDA_FUNCTION_TO_LOAD` are resolved with
    `cuGetProcAddress_v2`.
  - No static linkage to CUDA Toolkit libraries is required – only the driver.

- **Optional internal extension: `cuda.tile_internal._internal_cext`**  
  - Used only for converting bytecode into MLIR text for debugging.
  - Compilation and execution still work if this is not available; only MLIR logging is
    disabled.

- **Runtime tensor libraries**  
  - The C++ runtime can consume:
    - PyTorch tensors (`torch.Tensor`).
    - CuPy arrays (`cupy.ndarray`).
    - Numba CUDA arrays/streams.
  - DLPack and `__cuda_array_interface__` are used to extract device pointers.

---

## Stage 10: How the Kernel is Parsed and Ultimately Compiled

Putting it all together, for one call to `vec_add(a, b)`:

1. **Python source parsing**  
   - `inspect.getsourcelines` retrieves the function’s source.
   - The `ast` module parses it into an AST.
   - `_ast2ir` walks the AST and builds a high-level IR (`ir.Function`) capturing:
     - Control flow (`If`, loops).
     - Calls to cuTile primitives (`ct.load`, `ct.store`, `ct.gather`, `ct.scatter`, etc.).
     - Arithmetic and logical operators.

2. **Type & shape inference**  
   - Using actual argument shapes/dtypes and constant annotations, the IR is annotated
     with precise tensor/tile types and shapes.

3. **High-level IR optimization**  
   - Redundant assignments, dead branches, and unused temporaries are removed.
   - Alias analysis ensures memory operations are safe to reorder.
   - Token ordering imposes a consistent sequence on side-effecting operations.
   - Loop patterns are normalized and invariants hoisted.

4. **Lowering to TileIR bytecode**  
   - CuTile IR operations call their `generate_bytecode` implementations, emitting
     opaque TileIR opcodes with:
     - Encoded shapes/strides.
     - Data types.
     - Entry hints (num CTAs, occupancy).

5. **Reconstruction into MLIR (optional)**  
   - Bytecode can be turned into MLIR text via `bytecode_to_mlir_text`, primarily
     for debugging and visualization. This is *not* where optimization occurs.

6. **Compilation to cubin**  
   - `tileiras` takes the bytecode file and:
     - Reconstructs an MLIR module.
     - Runs the MLIR pass pipeline (tiling, vectorization, lowering).
     - Produces a CUDA cubin for the specified `sm_arch`.

7. **Driver-level linking and execution**  
   - The cubin is loaded as a CUDA library; the kernel symbol is resolved to a `CUkernel`.
   - Launch parameters (grid, stream) and marshalled arguments are passed to
     `cuLaunchKernel`.
   - Execution happens entirely inside the CUDA driver and GPU; the cuTile runtime only
     waits for completion as dictated by the user’s stream synchronization.

---

## TL;DR – Answers to the Original Questions

- **How is the source parsed and lowered?**  
  - Python kernel function → AST (`ast.parse`) → CuTile IR (`get_function_ir`) →
    CuTile IR passes (`_get_final_ir`) → TileIR bytecode (`generate_bytecode_for_kernel`) →
    MLIR (inside `tileiras`) → cubin.

- **Where is MLIR emitted? Where is the MLIR pass manager run?**  
  - MLIR text is reconstructed from bytecode in Python via
    `_internal_cext.bytecode_to_mlir_text` and printed/dumped by `_log_mlir` and
    the `CUDA_TILE_DUMP_TILEIR` logic.  
  - The **pass manager** itself runs inside the external `tileiras` compiler; Python
    does not own the MLIR pass pipeline.

- **What external libraries are needed to compile?**  
  - `tileiras` executable for TileIR→cubin compilation.
  - CUDA driver (`libcuda` / `nvcuda.dll`) for `cuLibraryLoadFromFile`,
    `cuLibraryGetKernel`, `cuLaunchKernel`, and related APIs.
  - Optional `cuda.tile_internal._internal_cext` for MLIR text logging.

- **Where is CuTile IR emitted? How can I view the IR at each level?**  
  - CuTile IR: enable `CUTILEIR` logging via `CUDA_TILE_LOGS=CUTILEIR`.  
  - TileIR bytecode: set `CUDA_TILE_DUMP_BYTECODE=/tmp/dir`.  
  - TileIR MLIR: `CUDA_TILE_LOGS=TILEIR` or `CUDA_TILE_DUMP_TILEIR=/tmp/dir`.  
  - Post-MLIR/LLVM/PTX: run `tileiras` manually with extra flags or inspect cubins with
    `nvdisasm`.

- **What CUDA Toolkit APIs does it use, and how are they called?**  
  - All key driver functions are loaded dynamically via `cuGetProcAddress_v2`:
    `cuLibraryLoadFromFile`, `cuLibraryGetKernel`, `cuLaunchKernel`, memory and stream
    APIs, etc. Calls occur primarily in `tile_kernel.cpp` during context/stream setup,
    list argument marshaling, library loading, and kernel launch.

- **How is the kernel parsed into a form that is ultimately compiled? What compiler is used?**  
  - Parsed by Python’s `ast` module and lowered into CuTile IR by `_ast2ir`.  
  - Optimized and canonicalized by `_get_final_ir`.  
  - Encoded as TileIR bytecode by `_ir2bytecode`.  
  - Compiled by the external `tileiras` compiler into a cubin, which is then loaded
    and launched by the CUDA driver.

---

## Debugger’s Checklist (Practical Steps)

Use this when you’re debugging `VectorAddition.py` end-to-end.

### A. Environment & one-liner commands

- Basic correctness run:
  - `CUDA_TILE_LOGS=` (empty)  
  - Command:
    ```bash
    python samples/VectorAddition.py --correctness-check
    ```

- Inspect CuTile IR (Python IR after all passes):
  - `export CUDA_TILE_LOGS=CUTILEIR`
  - Run:
    ```bash
    CUDA_TILE_LOGS=CUTILEIR python samples/VectorAddition.py --correctness-check
    ```
  - Watch stderr for `==== CuTile IR for vec_add_kernel_* ====`.

- Inspect TileIR MLIR:
  - Logging only:
    ```bash
    CUDA_TILE_LOGS=TILEIR python samples/VectorAddition.py --correctness-check
    ```
  - Dump MLIR files:
    ```bash
    export CUDA_TILE_DUMP_TILEIR=/tmp/cutile-mlir
    CUDA_TILE_LOGS=TILEIR python samples/VectorAddition.py --correctness-check
    ls /tmp/cutile-mlir
    # Expect something like: VectorAddition.ln14.cuda_tile.mlir
    ```

- Dump TileIR bytecode:
  - ```bash
    export CUDA_TILE_DUMP_BYTECODE=/tmp/cutile-bc
    python samples/VectorAddition.py --correctness-check
    ls /tmp/cutile-bc
    # Expect: VectorAddition.ln14.cutile etc.
    ```

### B. Suggested Python breakpoints

If you’re using `pdb` or a VSCode breakpoint, these are the most useful frames:

- `samples/VectorAddition.py`
  - `vec_add`: [`../samples/VectorAddition.py#L171`](../samples/VectorAddition.py#L171)  
    - Break before `ct.launch(...)` (L227 / L250) to inspect:
      - `kernel` object (`vec_add_kernel_1d` vs `*_gather`).
      - `grid` and `TILE` / `(TILE_X, TILE_Y)` heuristics.

- `cuda.tile._execution`
  - `kernel.__init__`: [`../src/cuda/tile/_execution.py#L93`](../src/cuda/tile/_execution.py#L93)  
    - Hit once at import time if you want to inspect:
      - `constant_flags` for each kernel.
      - `compile` (`CompileCallback`) object and its `compiler_options`.

- `cuda.tile._compile`
  - `_get_final_ir`: [`../src/cuda/tile/_compile.py#L74`](../src/cuda/tile/_compile.py#L74)  
    - First frame where the Python AST has been turned into CuTile IR.
    - Inspect `func_ir.to_string()` and `ir_args`.
  - `compile_tile`: [`../src/cuda/tile/_compile.py#L132`](../src/cuda/tile/_compile.py#L132)  
    - Good place to:
      - Confirm `context.config` (log keys, temp dir, timeout).
      - Inspect `func_ir` before/after passes, `bytecode_buf` size.
  - `compile_cubin`: [`../src/cuda/tile/_compile.py#L164`](../src/cuda/tile/_compile.py#L164)  
    - Inspect the `command + flags` used to invoke `tileiras`.
    - Useful if compilation fails or times out.

- `cuda.tile._ir2bytecode`
  - `generate_bytecode_for_kernel`: [`../src/cuda/tile/_ir2bytecode.py#L813`](../src/cuda/tile/_ir2bytecode.py#L813)  
    - Single-stepping here shows how each IR op is converted into TileIR bytecode.
    - Inspect `func_ir.parameters`, `param_type_ids`, and `entry_hints`.

### C. Suggested C/C++ breakpoints

If you are debugging the extension with `gdb`/`lldb`:

- Entry to launch:
  - `cuda_tile_launch`: [`../cext/tile_kernel.cpp#L1404`](../cext/tile_kernel.cpp#L1404)  
    - Inspect `stream_pyobj`, `grid_pyobj`, and `dispatcher_pyobj`.
    - Verify driver version via `g_driver_version`.

- Compile-on-demand path:
  - `compile(TileDispatcher& dispatcher, ...)`: [`../cext/tile_kernel.cpp#L945`](../cext/tile_kernel.cpp#L945)  
    - Confirm:
      - `dispatcher.constant_arg_flags` contents.
      - `pyargs_tuple` matches the Python call.
      - Return values from `dispatcher.compile_func` (cubin filename & function name).

- Kernel cache and launch:
  - `launch(...)` (the internal function that calls `compile` and `cuLaunchKernel`):  
    - Region around the cache lookup and kernel launch:
      - `KernelFamily::KernelMap& kernel_map = profile->family->kernels_by_constants;`  
        [`../cext/tile_kernel.cpp#L1220`](../cext/tile_kernel.cpp#L1220)  
      - The `g_cuLaunchKernel` call:  
        [`../cext/tile_kernel.cpp#L1273`](../cext/tile_kernel.cpp#L1273)
    - Check:
      - Cache hits vs misses (does `kernel_map.find` return null?).
      - Contents of `helper->constants` and `helper->cuargs`.

- CUDA library load:
  - `load_cuda_kernel`: [`../cext/tile_kernel.cpp#L104`](../cext/tile_kernel.cpp#L104)  
    - Inspect `filename` and `func_name`.
    - Confirm `g_cuLibraryLoadFromFile` / `g_cuLibraryGetKernel` succeed.

### D. Verifying each compilation stage

Use this checklist if something looks wrong:

1. **Is `vec_add` computing the right grid and tile sizes?**  
   - Inspect `TILE`, `TILE_X`, `TILE_Y`, `grid` at  
     [`../samples/VectorAddition.py#L213`](../samples/VectorAddition.py#L213) and  
     [`../samples/VectorAddition.py#L231`](../samples/VectorAddition.py#L231).

2. **Is the kernel decorator configured correctly?**  
   - Break in `kernel.__init__` and inspect:
     - `constant_flags` (should mark `TILE` / `TILE_X` / `TILE_Y` as constant).
     - `compiler_options.opt_level`, `num_ctas`, `occupancy`.

3. **Does CuTile IR look sane?**  
   - Enable `CUDA_TILE_LOGS=CUTILEIR` and:
     - Confirm that the IR for `vec_add_kernel_*` has expected loads/stores and loops.
     - Verify source locations point to the right lines in `VectorAddition.py`.

4. **Is TileIR bytecode being generated?**  
   - Set `CUDA_TILE_DUMP_BYTECODE=/tmp/bc` and:
     - Ensure `.cutile` files appear.
     - Compare file size between different kernels / tile sizes.

5. **Does MLIR reconstruction succeed?**  
   - Set `CUDA_TILE_LOGS=TILEIR`:
     - If you see “Can’t print MLIR because the internal extension is missing”, then
       `cuda.tile_internal._internal_cext` is not installed; this is expected if you
       only have the public package – compilation still works.

6. **Is `tileiras` being found and invoked?**  
   - Put a breakpoint in `compile_cubin`:
     - Confirm `_find_compiler_bin()` returns a real path.
     - Inspect `command` and `flags`.
   - If you get a `TileCompilerExecutionError`:
     - Check `stderr` from `tileiras` in the exception.
     - Optionally rerun `tileiras` manually on the dumped `.bytecode` file.

7. **Are CUDA driver calls succeeding?**  
   - In `load_cuda_kernel`, verify return values of:
     - `g_cuLibraryLoadFromFile`.
     - `g_cuLibraryGetKernel`.
   - In `launch`, check `g_cuLaunchKernel`’s return code:
     - If `CUDA_ERROR_INVALID_VALUE`, the helper attempts to clarify with grid size
       diagnostics.

8. **Is the kernel cache behaving as expected?**  
   - Set a breakpoint in `compile` and run `VectorAddition.py` twice:
     - First run: expect `compile` to be hit for each distinct kernel + constant set.
     - Second run: expect cache hits; `compile` should not be called again for the
       same `TILE` / `TILE_X`, `TILE_Y`.

9. **Are list arguments or exotic tensor types involved?**  
   - For `VectorAddition.py` specifically, kernel args are simple tensors and ints.
     If you adapt it to pass lists:
     - Check the `helper->list_args` path and `g_cuMemcpyHtoDAsync` call, and
       ensure the stream is not in capture mode.

With this checklist, you can stop at any layer—Python wrapper, CuTile IR, TileIR bytecode,
MLIR, external compiler, or CUDA driver—and verify that `VectorAddition.py` is behaving
as intended. 
