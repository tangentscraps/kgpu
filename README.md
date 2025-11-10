# K-GPU Array Interpreter

A K-style array language interpreter with **cross-platform GPU acceleration** using PyTorch.

## Running the Interpreter

```bash
mojo kgpu.mojo
```

The interpreter auto-detects your GPU:
- **Apple Silicon**: Uses Metal (MPS) for Apple GPU
- **NVIDIA GPU**: Uses CUDA
- **Fallback**: Uses CPU if no GPU available

The same code runs on all platforms!

## Available Commands

### Assignment Syntax (New!)
- `a: !10` - Create array `a` with values [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- `a: 1.0 2.0 3.0` - Create array `a` with specific values

### Operations
- `add <result> <a> <b>` - Add two arrays element-wise
- `mul <result> <a> <b>` - Multiply two arrays element-wise
- `scale <result> <array> <scalar>` - Multiply array by a scalar value

### Inspection
- `a` - Print value of array `a` (just type the variable name!)
- `#a` - Get length of array `a` (K-style)
- `print <name>` - Print array values (alternative syntax)
- `list` - List all arrays

### Other
- `help` - Show available commands
- `quit` or `exit` - Exit the interpreter

### Legacy Commands (still supported)
- `create <name> <size>` - Create a new array with zeros
- `set <name> <val1> <val2> ...` - Set values in an array

## Example Session

### Using New Assignment Syntax
```
> a: !10
Created array 'a' with range [0..9]

> a
a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

> #a
10

> b: 10.0 20.0 30.0 40.0 50.0
Created array 'b' with 5 values

> b
b = [10.0, 20.0, 30.0, 40.0, 50.0]

> add c a b
Result stored in 'c'

> c
c = [10, 21, 32, 43, 54]

> mul d a b
Result stored in 'd'

> d
d = [0, 20, 60, 120, 200]

> scale e a 2.5
Result stored in 'e'

> e
e = [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5]

> list
Available arrays:
  a (size: 10)
  b (size: 5)
  c (size: 5)
  d (size: 5)
  e (size: 10)

> quit
Goodbye!
```

### Large Arrays
You can create large arrays with the range syntax:
```
> big: !1000000
Created array 'big' with range [0..999999]

> scale doubled big 2.0
Result stored in 'doubled'

> list
Available arrays:
  big (size: 1000000)
  doubled (size: 1000000)
```

## Implementation Notes

### kgpu.mojo (GPU-Accelerated)
- ✅ **True cross-platform GPU support** via PyTorch
- ✅ Arrays stored as PyTorch tensors on GPU memory
- ✅ All operations (add, mul, scale) run on GPU
- ✅ Auto-detects best device: CUDA (NVIDIA), Metal (Apple), or CPU
- ✅ Same code works on Mac, Linux, Windows
- Float32 precision for optimal GPU performance

### simple.mojo (CPU-only)
- Uses Python lists for storage
- No external dependencies (pure Mojo + Python)
- Good for development/testing without GPU

### Device Support Matrix

| Platform | GPU | Device Name |
|----------|-----|-------------|
| Mac (Apple Silicon) | Apple GPU | `mps` (Metal) |
| Linux/Windows | NVIDIA GPU | `cuda` |
| Any | No GPU | `cpu` (fallback) |
