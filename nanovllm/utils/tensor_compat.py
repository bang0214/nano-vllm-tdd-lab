"""
PyTorch / NumPy 兼容层:
优先导入系统中的 `torch`；若当前在轻量容器/无 PyTorch 环境下运行，则自动回退到基于 NumPy 的轻量 `torch` API 兼容层，
保证你在任何环境（笔记本、Docker 容器、无 GPU 环境）下都能零依赖跑通全部 6 关 TDD 测试！
"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    import numpy as np
    HAS_TORCH = False

    class DType:
        def __init__(self, np_dtype):
            self.np_dtype = np.dtype(np_dtype)

        def __eq__(self, other):
            return isinstance(other, DType) and self.np_dtype == other.np_dtype

    int32 = DType(np.int32)
    int64 = DType(np.int64)
    float32 = DType(np.float32)
    float: DType = float32

    class Tensor:
        def __init__(self, data, dtype=None, device=None):
            if isinstance(data, Tensor):
                arr = data._arr.copy()
            elif isinstance(data, np.ndarray):
                arr = data
            else:
                arr = np.array(data)
            if dtype is not None:
                np_dt = dtype.np_dtype if isinstance(dtype, DType) else dtype
                arr = arr.astype(np_dt)
            self._arr = arr
            self.device = device or "cpu"

        @property
        def data(self):
            return self

        @data.setter
        def data(self, val):
            self._arr = val._arr if isinstance(val, Tensor) else np.array(val)

        @property
        def shape(self):
            return self._arr.shape

        @property
        def dtype(self):
            return DType(self._arr.dtype)

        def size(self, dim=None):
            return self._arr.shape if dim is None else self._arr.shape[dim]

        def numel(self):
            return int(self._arr.size)

        def dim(self):
            return self._arr.ndim

        def tolist(self):
            return self._arr.tolist()

        def item(self):
            return self._arr.item()

        def float(self):
            return Tensor(self._arr.astype(np.float32), device=self.device)

        def long(self):
            return Tensor(self._arr.astype(np.int64), device=self.device)

        def to(self, target):
            if isinstance(target, DType):
                return Tensor(self._arr.astype(target.np_dtype), device=self.device)
            return self

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            return Tensor(self._arr.reshape(*shape), device=self.device)

        def reshape(self, *shape):
            return self.view(*shape)

        def unsqueeze(self, dim: int):
            return Tensor(np.expand_dims(self._arr, axis=dim), device=self.device)

        def transpose(self, dim0: int, dim1: int):
            axes = list(range(self._arr.ndim))
            axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
            return Tensor(np.transpose(self._arr, axes), device=self.device)

        def repeat_interleave(self, repeats: int, dim: int = 0):
            return Tensor(np.repeat(self._arr, repeats, axis=dim), device=self.device)

        def narrow(self, dim: int, start: int, length: int):
            slc = [slice(None)] * self._arr.ndim
            slc[dim] = slice(start, start + length)
            return Tensor(self._arr[tuple(slc)], device=self.device)

        def chunk(self, chunks: int, dim: int = 0):
            return [Tensor(a, device=self.device) for a in np.array_split(self._arr, chunks, axis=dim)]

        def copy_(self, src):
            src_arr = src._arr if isinstance(src, Tensor) else np.array(src)
            np.copyto(self._arr, src_arr)
            return self

        def exponential_(self, lambd: float = 1.0):
            self._arr[:] = np.random.exponential(scale=1.0 / lambd, size=self._arr.shape)
            return self

        def div_(self, other):
            o_arr = other._arr if isinstance(other, Tensor) else other
            self._arr = self._arr / o_arr
            return self

        def argmax(self, dim: int = -1):
            return Tensor(np.argmax(self._arr, axis=dim), dtype=int64, device=self.device)

        def pow(self, exponent: float):
            return Tensor(np.power(self._arr, exponent), device=self.device)

        def mean(self, dim: int = -1, keepdim: bool = False):
            return Tensor(np.mean(self._arr, axis=dim, keepdims=keepdim), device=self.device)

        def cos(self):
            return Tensor(np.cos(self._arr), device=self.device)

        def sin(self):
            return Tensor(np.sin(self._arr), device=self.device)

        def masked_fill(self, mask, value: float):
            m_arr = mask._arr if isinstance(mask, Tensor) else np.array(mask)
            out = self._arr.copy()
            out[np.broadcast_to(m_arr.astype(bool), out.shape)] = value
            return Tensor(out, device=self.device)

        def __len__(self):
            return len(self._arr)

        def __getitem__(self, idx):
            if isinstance(idx, Tensor):
                idx = idx._arr
            elif isinstance(idx, tuple):
                idx = tuple(i._arr if isinstance(i, Tensor) else i for i in idx)
            res = self._arr[idx]
            return Tensor(res, device=self.device) if isinstance(res, np.ndarray) else Tensor(np.array(res), device=self.device)

        def __setitem__(self, idx, val):
            if isinstance(idx, Tensor):
                idx = idx._arr
            elif isinstance(idx, tuple):
                idx = tuple(i._arr if isinstance(i, Tensor) else i for i in idx)
            v_arr = val._arr if isinstance(val, Tensor) else val
            self._arr[idx] = v_arr

        def __add__(self, other):
            return Tensor(self._arr + (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __sub__(self, other):
            return Tensor(self._arr - (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __mul__(self, other):
            return Tensor(self._arr * (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __truediv__(self, other):
            return Tensor(self._arr / (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __matmul__(self, other):
            return Tensor(np.matmul(self._arr, other._arr), device=self.device)

        def __ge__(self, other):
            return Tensor(self._arr >= (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __gt__(self, other):
            return Tensor(self._arr > (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __eq__(self, other):
            return Tensor(self._arr == (other._arr if isinstance(other, Tensor) else other), device=self.device)

        def __repr__(self):
            return f"Tensor({self._arr!r})"

    class _TorchCompat:
        Tensor = Tensor
        int32 = int32
        int64 = int64
        float32 = float32
        float = float32

        @staticmethod
        def device(name="cpu"):
            return str(name)

        @staticmethod
        def tensor(data, dtype=None, device=None):
            return Tensor(data, dtype=dtype, device=device)

        @staticmethod
        def zeros(*shape, dtype=float32, device=None):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            np_dt = dtype.np_dtype if isinstance(dtype, DType) else np.float32
            return Tensor(np.zeros(shape, dtype=np_dt), device=device)

        @staticmethod
        def ones(*shape, dtype=float32, device=None):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            np_dt = dtype.np_dtype if isinstance(dtype, DType) else np.float32
            return Tensor(np.ones(shape, dtype=np_dt), device=device)

        @staticmethod
        def empty(*shape, dtype=float32, device=None):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            np_dt = dtype.np_dtype if isinstance(dtype, DType) else np.float32
            return Tensor(np.empty(shape, dtype=np_dt), device=device)

        @staticmethod
        def empty_like(t: Tensor):
            return Tensor(np.empty_like(t._arr), device=t.device)

        @staticmethod
        def randn(*shape, dtype=float32, device=None):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            np_dt = dtype.np_dtype if isinstance(dtype, DType) else np.float32
            return Tensor(np.random.randn(*shape).astype(np_dt), device=device)

        @staticmethod
        def arange(*args, dtype=int64, device=None):
            np_dt = dtype.np_dtype if isinstance(dtype, DType) else np.int64
            return Tensor(np.arange(*args, dtype=np_dt), device=device)

        @staticmethod
        def cat(tensors, dim: int = 0):
            return Tensor(np.concatenate([t._arr for t in tensors], axis=dim))

        @staticmethod
        def stack(tensors, dim: int = 0):
            return Tensor(np.stack([t._arr for t in tensors], axis=dim))

        @staticmethod
        def chunk(tensor: Tensor, chunks: int, dim: int = 0):
            return tensor.chunk(chunks, dim=dim)

        @staticmethod
        def matmul(a: Tensor, b: Tensor):
            return Tensor(np.matmul(a._arr, b._arr))

        @staticmethod
        def einsum(subscripts: str, *operands: Tensor):
            return Tensor(np.einsum(subscripts, *[op._arr for op in operands]))

        @staticmethod
        def rsqrt(t: Tensor):
            return Tensor(1.0 / np.sqrt(t._arr))

        @staticmethod
        def softmax(t: Tensor, dim: int = -1):
            x = t._arr - np.max(t._arr, axis=dim, keepdims=True)
            exp_x = np.exp(x)
            return Tensor(exp_x / np.sum(exp_x, axis=dim, keepdims=True))

        @staticmethod
        def clamp(t: Tensor, min=None, max=None):
            return Tensor(np.clip(t._arr, min, max))

        @staticmethod
        def where(condition: Tensor, x: Tensor, y: Tensor):
            return Tensor(np.where(condition._arr, x._arr, y._arr))

        @staticmethod
        def all(t: Tensor):
            return bool(np.all(t._arr))

        @staticmethod
        def equal(a: Tensor, b: Tensor):
            return bool(np.array_equal(a._arr, b._arr))

        @staticmethod
        def allclose(a: Tensor, b: Tensor, atol=1e-5, rtol=1e-4):
            return bool(np.allclose(a._arr, b._arr, atol=atol, rtol=rtol))

    class _NNModule:
        def __init__(self):
            pass

        def register_parameter(self, name: str, param):
            setattr(self, name, param)

        def register_buffer(self, name: str, tensor, persistent: bool = False):
            setattr(self, name, tensor)

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _NNParameter(Tensor):
        pass

    class _NNNamespace:
        Module = _NNModule
        Parameter = _NNParameter

    class _FNamespace:
        @staticmethod
        def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None):
            out = np.matmul(x._arr, weight._arr.T)
            if bias is not None:
                out = out + bias._arr
            return Tensor(out)

        @staticmethod
        def softmax(x: Tensor, dim: int = -1):
            return _TorchCompat.softmax(x, dim=dim)

    torch = _TorchCompat()
    nn = _NNNamespace()
    F = _FNamespace()
