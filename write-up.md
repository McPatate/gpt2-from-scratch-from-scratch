# GPT2 from scratch from scratch

Goal is to load GPT2 from scratch in Rust, 0 dependencies.

## `Tensor`

To load a model you need a representation for the n-dimensional arrays composing the model. Simply put, a `Tensor` is a pointer to data that lives on a given device, either in RAM or your GPU's VRAM.

A `Tensor` can contain any type of data (`DType`), so it needs to be generic, or at least support `DType` plurality.

`Tensor`s are generally stored as a continuous block of memory in a 1D array, so basically a `Vec<D: DType>`, where `DType` is a trait. To properly access your underlying storage's array, you need a concept of `Layout`.

## Serialization

We'll be using weights stored in the safetensors file format. First reason being that I wanted to get a better sense of its design, and secondly because pickle bad and I'm tired we're still not past this terribly insecure serialization format.

We are going async here because the goal is to host this model in a webserver, where async is usually the norm.

A typical safetensors file layout looks like this:

```
+-------------------------------------------------------------------------------------------------------------------------+
| 0x00    0x08                                                            0x{HEADER_SIZE}  0xN0       0xN1  0xNN-1   0xNN |
+----------+---------------------------------------------------------------------+----------+----------+-----+------------+
|  Header  |                       JSON Header content                           | Tensor 0 | Tensor 1 | ... |  Tensor N  |
|   size   | `{"name":{"dtype":"I32","shape":[2,3],"data_offsets":[0,N0]}, ...}` |   data   |   data   | ... |    data    |
+----------+---------------------------------------------------------------------+----------+----------+-----+------------+
```

It could also have been called simpletensors, but I guess safetensors is better given pickle is what we're comparing it to :)

TODO: go deeper in explaining mmap choice (add more context, graph?)
To load the safetensors file, we choose to `mmap` it, because if you load your data to GPU, you avoid a memcpy syscall between kernel (page cache) and user space.

We then provide an abstraction on top of the mmaped buffer so you can create your `Tensor`s efficiently.

## Continuous Batching

_Coming soon_
