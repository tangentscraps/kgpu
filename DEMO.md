# K-GPU Interpreter Demo

## Quick Start

```bash
mojo kgpu.mojo
```

## Example Session

```
K-GPU Array Interpreter
Device: Metal (Apple GPU)
Type 'help' for commands, 'quit' to exit

> a: !10
✓ a[0..9]

> a
a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

> #a
10

> b: 1.0 2.0 3.0 4.0 5.0
✓ b[5]

> b
b = [1, 2, 3, 4, 5]

> add c a b
✓ c

> c
c = [1, 3, 5, 7, 9]

> mul d a b
✓ d

> d
d = [0, 2, 6, 12, 20]

> scale e a 2.5
✓ e

> e
e = [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5]

> list
Arrays:
  a (size: 10, device: mps:0)
  b (size: 5, device: mps:0)
  c (size: 5, device: mps:0)
  d (size: 5, device: mps:0)
  e (size: 10, device: mps:0)

> quit
Goodbye!
```

## GPU Verification

Notice `device: mps:0` in the list output - this confirms arrays are on the GPU!

On Linux/Windows with NVIDIA, you'd see `device: cuda:0` instead.

## Large Array Test

```
> big: !1000000
✓ big[0..999999]

> scale doubled big 2.0
✓ doubled

> list
Arrays:
  big (size: 1000000, device: mps:0)
  doubled (size: 1000000, device: mps:0)
```

All operations on these million-element arrays run on the GPU!
