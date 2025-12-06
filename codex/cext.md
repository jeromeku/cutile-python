# `_cext` C++ Extension: Source Map and Debug Build Guide

This document explains what the C++ extension (`cuda.tile._cext`) is used for,
maps the `cext/` directory, and shows how to build/install it with full debug
info (e.g. `-O0 -g3` via CMake `Debug` builds).

All links below are relative to this file so they remain clickable in VSCode.

---

## 1. What `cuda.tile._cext` Is For

At a high level, the `_cext` module is the native runtime for cuTile. It:

- Bridges Python and the CUDA driver API:
  - Dynamically loads driver symbols (`cuLibraryLoadFromFile`, `cuLibraryGetKernel`,
    `cuLaunchKernel`, `cuMemcpyHtoDAsync`, etc.) using `cuGetProcAddress_v2`.
  - Wraps driver calls in a Python-friendly error-handling layer.
- Implements the kernel launch runtime:
  - Owns `TileDispatcher` (backing Python’s `@ct.kernel` decorator).
  - Classifies Python arguments (tensors, scalars, lists) and marshals them into
    contiguous CUDA argument buffers.
  - Manages kernel families and caches compiled kernels keyed by argument kinds and
    compile-time constants (e.g. `TILE`, `TILE_X`, `TILE_Y`).
  - Loads cubins produced by the Python compiler (`tileiras` external process) and
    launches kernels on user-provided CUDA streams.
- Exposes a small Python API:
  - `launch(stream, grid, kernel, kernel_args, /)` – what `cuda.tile.launch` re-exports.
  - `TileDispatcher` – the C++ base class for Python kernels; stores constant flags and the
    Python compile callback.
  - `TileContext` and `default_tile_context` – carry compiler configuration from Python.
  - Driver/device helpers: compute capability, driver version, max grid size.

From Python’s point of view, `_cext` is what turns:

```python
ct.launch(stream, grid, my_kernel, (a, b, c, TILE))
```

into: “find or compile a `CUkernel` for this argument signature, then call
`cuLaunchKernel` with the right grid/stream and packed arguments”.

---

## 2. Module Initialization and High-Level Dataflow

### 2.1 Module init: `PyInit__cext`

Entry point: [`../cext/module.cpp#L16`](../cext/module.cpp#L16)

```cpp
static PyModuleDef module_def = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "cuda.tile._cext",
    .m_size = 0,
};

PyMODINIT_FUNC PyInit__cext() {                             // L22
    if (!cuda_loader_init())
        return nullptr;                                     // load CUDA driver symbols

    try_init_cuda();                                        // best-effort cuInit

    PyPtr m = steal(PyModule_Create(&module_def));
    if (!m) return nullptr;

    if (!tile_kernel_init(m.get()))
        return nullptr;                                     // TileDispatcher/TileContext/launch

    if (!cuda_helper_init(m.get()))
        return nullptr;                                     // helper functions

    return m.release();
}
```

Initialization steps:

1. `cuda_loader_init()` (from `../cext/cuda_loader.cpp#L57`) pulls in `cuGetProcAddress_v2`
   from Python’s `cuda.tile._load_libcuda` and resolves all `g_cu*` function pointers.
2. `try_init_cuda()` (from `../cext/cuda_helper.cpp#L15`) calls `cuInit(0)` and logs a warning
   if it fails, but does not abort import.
3. `tile_kernel_init(m)` (from `../cext/tile_kernel.cpp#L1745`) registers:
   - Types: `TileContext`, `TileDispatcher`, `ArraySpecialization`.
   - Function: `launch(...)` → `cuda_tile_launch`.
   - Object: `default_tile_context`.
4. `cuda_helper_init(m)` (from `../cext/cuda_helper.cpp#L87`) adds Python helpers:
   - `get_compute_capability()`
   - `get_driver_version()`
   - `_get_max_grid_size(device_id)`

### 2.2 Python-visible API surface

The Python stub in [`../src/cuda/tile/_cext.pyi#L9`](../src/cuda/tile/_cext.pyi#L9) describes
the exported interface:

```python
def launch(stream, grid, kernel, kernel_args, /): ...

class TileDispatcher:
    def __init__(self, arg_constant_flags: Sequence[bool], compile_func): ...

class TileContext:
    def __init__(self, config: TileContextConfig): ...
    @property
    def config(self) -> TileContextConfig: ...

default_tile_context: TileContext
```

These are implemented in C++ as:

- `cuda_tile_launch` → Python `launch` function  
  [`../cext/tile_kernel.cpp#L1404`](../cext/tile_kernel.cpp#L1404)
- `TileDispatcher_type` → Python `TileDispatcher` class  
  [`../cext/tile_kernel.cpp#L1364`](../cext/tile_kernel.cpp#L1364)
- `TileContext_type` → Python `TileContext` class  
  [`../cext/tile_kernel.cpp#L1335`](../cext/tile_kernel.cpp#L1335)
- `init_default_tile_context` / `g_default_tile_context` → `default_tile_context`  
  [`../cext/tile_kernel.cpp#L1643`](../cext/tile_kernel.cpp#L1643)

---

## 3. Source Map of `cext/` and Key Responsibilities

### 3.1 Top-level files

| File | Purpose |
|------|---------|
| `../cext/module.cpp` | Python module init for `cuda.tile._cext`; wires together loader, runtime, and helpers. |
| `../cext/cuda_loader.h`, `../cext/cuda_loader.cpp` | Dynamically load CUDA driver functions via `cuGetProcAddress_v2` and store them in `g_cu*` globals. |
| `../cext/cuda_helper.h`, `../cext/cuda_helper.cpp` | Helper functions exposed to Python: compute capability, driver version, max grid size; error string helper. |
| `../cext/tile_kernel.h`, `../cext/tile_kernel.cpp` | Core cuTile runtime: `TileDispatcher`, `TileContext`, kernel family caches, argument marshalling, and `launch`. |
| `../cext/stream_buffer.h`, `../cext/stream_buffer.cpp` | Per-stream buffer pools for temporary list-argument storage; manages dual host/device memory and events. |
| `../cext/memory.h`, `../cext/memory.cpp` | Memory helpers (`xcalloc`, `mem_copy`), custom `new/delete` based on Python allocators. |
| `../cext/py.h`, `../cext/py.cpp` | RAII wrappers and utilities around the Python C-API (smart pointers, error handling). |
| `../cext/hash.h`, `../cext/hash_map.h` | Simple hash map abstraction used for caches. |
| `../cext/vec.h` | Lightweight vector (`Vec<T>`) used throughout instead of `std::vector`. |
| `../cext/check.h` | Assertion and error macros, used in all components. |
| `../cext/test/*` | C++ unit tests for the extension internals. |

### 3.2 CUDA driver loader (`cuda_loader.*`)

Header: [`../cext/cuda_loader.h#L14`](../cext/cuda_loader.h#L14) defines all driver APIs to load:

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

Implementation: [`../cext/cuda_loader.cpp#L57`](../cext/cuda_loader.cpp#L57)

```cpp
Status cuda_loader_init() {
    PyPtr load_libcuda_mod = steal(PyImport_ImportModule("cuda.tile._load_libcuda")); // L58
    ...
    PyPtr cuGetProcAddr_pyobj = steal(PyObject_GetAttrString(
            load_libcuda_mod.get(), "cuGetProcAddress_v2_ptrptr"));                  // L61-L62
    ...
    cuGetProcAddress_v2_t* cuGetProcAddr_pp =
        reinterpret_cast<cuGetProcAddress_v2_t*>(PyLong_AsSize_t(cuGetProcAddr_pyobj.get())); // L65-L66

    cuGetProcAddress_v2_t _cuGetProcAddress = *cuGetProcAddr_pp;                     // L69

    FOREACH_CUDA_FUNCTION_TO_LOAD(GET_PROC_ADDRESS)                                  // L71
    return OK;                                                                       // L73
}
```

This is how `_cext` discovers CUDA driver entry points at runtime without linking
against the toolkit libraries directly.

### 3.3 CUDA helper functions (`cuda_helper.*`)

Implementation: [`../cext/cuda_helper.cpp#L9`](../cext/cuda_helper.cpp#L9)

Key functions:

- `get_cuda_error(CUresult res)` – returns a human-readable error string via `g_cuGetErrorString`.
- `try_init_cuda()` – calls `g_cuInit(0)`; if it fails, raises/logs a Python exception but does
  not abort module import.
- `get_compute_capability()` – queries major/minor of device 0 via `g_cuDeviceGetAttribute`.
- `get_driver_version()` – calls `g_cuDriverGetVersion` and converts the integer into `(major, minor)`.
- `_get_max_grid_size(device_id)` – returns `(gx, gy, gz)` per device.

These are registered into the module by `cuda_helper_init` at
[`../cext/cuda_helper.cpp#L87`](../cext/cuda_helper.cpp#L87).

### 3.4 Kernel runtime (`tile_kernel.*`)

`tile_kernel.cpp` is the heart of `_cext`.

#### 3.4.1 Core types

At [`../cext/tile_kernel.cpp#L924`](../cext/tile_kernel.cpp#L924):

```cpp
struct TileContextDispatcher {
    using FamilyMap = HashMap<Vec<ParameterKind>, RefPtr<KernelFamily>>;
    ProfileMap arg_profiles;
    FamilyMap kernel_families;
};

struct TileDispatcher {
    Vec<bool> constant_arg_flags;                  // which args are compile-time constants
    PyPtr compile_func;                            // Python CompileCallback
    TileContextDispatcher default_context_dispatcher;
};
```

- Each Python kernel instance (`@ct.kernel`) is a `TileDispatcher`:
  - `constant_arg_flags`: bitmask for constants like `TILE`, `TILE_X`, `TILE_Y`.
  - `compile_func`: Python callable that runs the CuTile compiler and returns
    `(cubin_filename, func_name)`.
  - `default_context_dispatcher`: owns:
    - `arg_profiles`: mapping from Python argument type tuples to `KernelFamily`.
    - `kernel_families`: mapping from parameter kind signatures to families.

The Python `TileDispatcher.__init__` is bound to `TileDispatcher_init` at
[`../cext/tile_kernel.cpp#L1346`](../cext/tile_kernel.cpp#L1346), which parses the
constant flags tuple and stores the compile callback:

```cpp
static int TileDispatcher_init(PyObject* self, PyObject* args, PyObject* kwargs) {
    ...
    Result<Vec<bool>> constant_arg_flags = parse_constant_arg_flags(py_constant_arg_flags); // L1354
    ...
    TileDispatcher& dispatcher = py_unwrap<TileDispatcher>(self);
    dispatcher.constant_arg_flags = std::move(*constant_arg_flags);                         // L1357
    dispatcher.compile_func = newref(compile_func);                                         // L1359
    return 0;
}
```

`TileContext` is defined and exposed as a Python type used to carry compiler config:

```cpp
struct TileContext { PyPtr config; };                        // see around L920

static int TileContext_init(PyObject* self, PyObject* args, PyObject* kwargs) { // L1313
    ...
    TileContext& context = py_unwrap<TileContext>(self);
    context.config = newref(config);                         // L1319
    return 0;
}
```

#### 3.4.2 Compile callback and kernel cache

The C++ `compile` helper calls back into Python:

```cpp
static Result<TileKernel> compile(TileDispatcher& dispatcher,
                                  PyObject* const* pyargs,
                                  Py_ssize_t num_pyargs,
                                  PyObject* py_tile_context) {                          // L945
    PyPtr pyargs_tuple = steal(PyTuple_New(num_pyargs));                               // L949
    ...
    for (Py_ssize_t i = 0; i < num_pyargs; ++i)
        PyTuple_SET_ITEM(pyargs_tuple.get(), i, Py_NewRef(pyargs[i]));                 // L952-L953

    PyPtr compile_result = steal(PyObject_CallFunctionObjArgs(
            dispatcher.compile_func.get(), pyargs_tuple.get(), py_tile_context, nullptr)); // L955-L956
    ...
    const char* cubin_filename = PyUnicode_AsUTF8(py_cubin_filename);                  // L977
    const char* cufunc_name = PyUnicode_AsUTF8(py_cufunc_name);                        // L980

    Result<CudaKernel> cukernel = load_cuda_kernel(cubin_filename, cufunc_name);       // L983
    ...
    return TileKernel{std::move(*cukernel)};                                           // L986
}
```

`load_cuda_kernel` wraps `cuLibraryLoadFromFile` and `cuLibraryGetKernel`, returning a
`CudaKernel` with a `CUkernel` handle and owning `CUlibrary` lifetime.

In the internal `launch` routine, kernels are cached by constant args:

```cpp
KernelFamily::KernelMap& kernel_map = profile->family->kernels_by_constants;           // L1220
TileKernel* kernel = kernel_map.find(helper->constants);                               // L1221
if (!kernel) {
    // Slowest path: need to compile a new kernel
    Result<TileKernel> res =
        compile(dispatcher, pyargs, num_pyargs, g_default_tile_context);               // L1224
    ...
    kernel = kernel_map.insert(std::move(helper->constants), std::move(*res));        // L1227
}
```

So the **first** launch with a new set of constant values (`TILE`, `TILE_X`, `TILE_Y`) will
compile a kernel; subsequent launches reuse the cached `TileKernel`.

#### 3.4.3 Argument marshalling and kernel launch

After classification and marshalling (tensors, scalars, lists), the runtime eventually calls
into the driver:

```cpp
helper->cuarg_pointers.clear();
for (Word& arg : helper->cuargs)
    helper->cuarg_pointers.push_back(&arg);                                             // L1269-L1271

CUresult res = g_cuLaunchKernel(
        reinterpret_cast<CUfunction>(kernel->cukernel.kernel),
        grid.dims[0], grid.dims[1], grid.dims[2],
        1, 1, 1,  // block size set by driver
        0,        // shared memory size set by driver
        launch_stream,
        helper->cuarg_pointers.data(),
        nullptr);                                                                       // L1273-L1279
```

If `helper->list_args` is non-empty, the data for those lists is first copied to a
temporary GPU buffer managed by `StreamBufferTransaction` and `g_cuMemcpyHtoDAsync`
before substituting the pointer into `helper->cuargs`.

The Python entry point `cuda_tile_launch` validates driver version, parses stream and grid,
and then calls this internal `launch`:

```cpp
static PyObject* cuda_tile_launch(PyObject* mod, PyObject* const* args, Py_ssize_t nargs) {
    ...
    Result<CUstream> stream_res = parse_stream(stream_pyobj);                           // L1423-L1425
    Result<Grid> grid_res = parse_grid(grid_pyobj);                                     // L1427-L1429
    ...
    // Then calls internal launch(dispatcher_pyobj, *grid_res, *stream_res, kernel_args, ...)
}
```

### 3.5 Stream buffer manager (`stream_buffer.*`)

The stream buffer code manages per-stream temporary allocations used when Python passes
list arguments to a kernel.

Key concepts in [`../cext/stream_buffer.h#L11`](../cext/stream_buffer.h#L11):

- `DualPointer { void* host; CUdeviceptr device; }` – paired host/device allocations.
- `StreamBufferPool` – one per CUDA context; maps stream IDs to `StreamBuffer` instances.
- `StreamBufferTransaction` – RAII object that:
  - Reserves some bytes in the stream’s buffer.
  - Uses `g_cuEventRecord` to know when the buffer is safe to reuse.

The implementation in [`../cext/stream_buffer.cpp#L50`](../cext/stream_buffer.cpp#L50) uses:

- `g_cuMemAlloc` / `g_cuMemAllocHost` to allocate new chunks.
- `g_cuEventCreate`, `g_cuEventRecord`, `g_cuEventQuery` to track when chunks can be recycled.
- `g_cuStreamGetId` to key buffers by stream identity.

`TileKernel`’s `launch` uses this to handle list arguments efficiently without
reallocating on every launch.

### 3.6 Memory helpers (`memory.*`)

[`../cext/memory.cpp#L11`](../cext/memory.cpp#L11):

```cpp
void* xcalloc(size_t nmemb, size_t size) {
    void* ret = PyMem_RawCalloc(nmemb, size);
    CHECK(ret);
    return ret;
}

void* operator new (size_t len) {
    void* ret = PyMem_RawMalloc(len);
    CHECK(ret);
    return ret;
}

void operator delete (void* ptr, size_t) {
    PyMem_RawFree(ptr);
}
```

This ensures cuTile’s C++ allocations go through Python’s memory allocator, which plays
better with embedding and debugging.

`mem_copy` is deliberately hand-written and not optimized into `memcpy` to avoid
cross-compiler surprises in debug builds.

---

## 4. Building / Installing With Debug C++ Extensions

The C++ extensions are built via `setup.py` using CMake. The key pieces:

- `pyproject.toml` uses `setuptools.build_meta` as the build backend.
- `setup.py` defines a custom `build_ext` command `BuildExtWithCmake` that:
  - Runs CMake with `-DCMAKE_BUILD_TYPE=<build_type>`.
  - Uses `build_type = "Debug" if self.debug else "Release"`.
  - Builds the `_cext` target with `make` (or `msbuild` on Windows).

Relevant code: [`../setup.py#L36`](../setup.py#L36)

```python
class BuildExtWithCmake(build_ext):
    ...
    def _cmake(self, build_dir: str, build_type: str, dlpack_path: str):
        cmake_cmd = ["cmake", "-B", build_dir, project_root,
                     f"-DDLPACK_PATH={dlpack_path}",
                     f"-DCMAKE_BUILD_TYPE={build_type}",
                     "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]
        ...
        self.spawn(cmake_cmd)

    def run(self):
        ...
        build_type = "Debug" if self.debug else "Release"       # <== controls -O0/-g
        ...
        self._cmake(build_dir, build_type, dlpack_path)
        self._make(build_dir, build_type, parallel)
```

CMake’s `Debug` configuration typically maps to `-O0 -g` (or `-g3` depending on the
toolchain). To get an **editable install with debug symbols**, you want:

- Editable mode (`pip install -e .`) so the built `.so`/`.pyd` is symlinked from `build/`.
- `build_ext.debug = True` so `CMAKE_BUILD_TYPE=Debug`.

### 4.1 Editable install with debug build (Linux/macOS)

From the project root:

```bash
python -m pip install -e . \
  --config-settings=build_ext--debug=true
```

Notes:

- `--config-settings=build_ext--debug=true` tells `setuptools.build_meta` to invoke
  `build_ext` with `debug=True`, which in turn sets `build_type="Debug"` and causes CMake
  to use its debug flags (commonly `-O0 -g3`).
- Because this is an editable install, `BuildExtWithCmake.run` will:
  - Use `build/` under the repo as `build_dir`.
  - Symlink (`link="sym"`) the built extension into your site-packages, so rebuilding
    `_cext` just requires rerunning `python -m pip install -e . ...` (or invoking `build_ext`
    directly) instead of reinstalling the whole package.

If you want a dedicated debug build directory:

```bash
export CUDA_TILE_CEXT_BUILD_DIR=$PWD/build-debug
python -m pip install -e . \
  --config-settings=build_ext--debug=true
```

This keeps your debug build separate from any default `build` directory.

### 4.2 Non-editable debug wheel (optional)

To build a wheel where `_cext` is compiled in debug mode:

```bash
python -m pip install . \
  --config-settings=build_ext--debug=true
```

This is less convenient for iteration than editable installs, but uses the same
`CMAKE_BUILD_TYPE=Debug` mechanism.

### 4.3 Verifying the build type

You can confirm that your `_cext` was built in debug mode by:

1. Inspecting the CMake cache:
   - After a debug build, open `build/CMakeCache.txt` (or your custom `CUDA_TILE_CEXT_BUILD_DIR`)
     and look for:
     ```text
     CMAKE_BUILD_TYPE:STRING=Debug
     ```

2. Running your CUDA debugger / `gdb`:
   - Set a breakpoint in `_cext` functions like:
     - `cuda_tile_launch` (`../cext/tile_kernel.cpp#L1404`)
     - `compile` (`../cext/tile_kernel.cpp#L945`)
   - You should see full symbols and source-level stepping into `tile_kernel.cpp`.

3. Checking with `objdump` or `readelf`:
   - On Linux:
     ```bash
     objdump -g $(python - << 'EOF'
     import cuda.tile._cext, inspect
     print(inspect.getfile(cuda.tile._cext))
     EOF
     )
     ```
   - Debug sections (`.debug_*`) should be present in a debug build.

---

## 5. Practical Tips for Debugging `_cext`

For detailed runtime trace and suggested breakpoints, see:

- cuTile front-end & IR pipeline: [`architecture.md`](architecture.md)
- Vector addition end-to-end trace: [`trace.md`](trace.md)

For native debugging of `_cext` itself:

- Set breakpoints at:
  - `cuda_tile_launch` (`../cext/tile_kernel.cpp#L1404`) — entry from Python.
  - `compile` (`../cext/tile_kernel.cpp#L945`) — C++ → Python compile callback.
  - `load_cuda_kernel` (`../cext/tile_kernel.cpp#L104`) — cubin → `CUkernel`.
  - `g_cuLaunchKernel` call site (`../cext/tile_kernel.cpp#L1273`) — actual driver launch.
- Build `_cext` in debug mode as described above to get full symbols and no inlining.

With this, you have both a conceptual map of the C++ extension and concrete steps to
rebuild it with debug flags for low-level investigation. 

