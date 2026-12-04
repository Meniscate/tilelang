"""Numerical checks for strided DMA and packed sub-byte storage."""

import pytest
import torch
import tilelang
import tilelang.testing
from tilelang.ascend import language as T
from tilelang.contrib.bisheng import get_npu_arch


@tilelang.testing.requires_ascend
def test_ub_copy_between_dma_transfers():
    @T.prim_func
    def copy(A: T.Tensor((64,), T.float32), C: T.Tensor((64,), T.float32)):
        with T.Kernel(1):
            src = T.alloc_shared((64,), T.float32)
            dst = T.alloc_shared((64,), T.float32)
            T.annotate_buffer_versions({src: 1, dst: 1})
            T.annotate_buffer_addresses({src: 0, dst: 256})
            T.copy(A, src)
            T.copy(src, dst)
            T.copy(dst, C)

    kernel = tilelang.compile(copy, target="ascend")
    if get_npu_arch() == "dav-3510":
        source = kernel.get_kernel_source()
        assert "vlds_norm" in source and "vsts_norm" in source
    values = torch.arange(64, dtype=torch.float32, device="npu")
    out = torch.full_like(values, -1)
    kernel(values, out)
    torch.testing.assert_close(out.cpu(), values.cpu(), rtol=0, atol=0)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("version_mode", ["iteration", "write_counter"])
def test_partial_ub_copy_preserves_neighbors(dtype, version_mode):
    rows, capacity, count = 4, 4224, 4097
    src_start, dst_start = 16, 32

    @T.prim_func
    def relay(A: T.Tensor((rows, capacity), dtype), C: T.Tensor((rows, capacity), dtype)):
        with T.Kernel(1):
            src = T.alloc_shared((capacity,), dtype)
            dst = T.alloc_shared((capacity,), dtype)
            T.annotate_buffer_versions({src: (2, version_mode), dst: (2, version_mode)})
            for row in T.Pipelined(rows, num_stages=2):
                T.copy(A[row, :], src)
                T.copy(C[row, :], dst)
                T.copy(src[src_start : src_start + count], dst[dst_start : dst_start + count])
                T.copy(dst, C[row, :])

    kernel = tilelang.compile(relay, target="ascend")
    if get_npu_arch() == "dav-3510":
        source = kernel.get_kernel_source()
        assert "vlds_norm" in source and "vsts_norm" in source
        for pipe in ("PIPE_V", "PIPE_S"):
            assert f"asc_sync_wait(PIPE_MTE2, {pipe}," in source
            assert f"asc_sync_wait({pipe}, PIPE_MTE3," in source
    # Compare integer encodings, including NaNs and signed zeros.
    bits = torch.int16 if dtype == "float16" else torch.int32
    info = torch.iinfo(bits)
    float_dtype = getattr(torch, dtype)
    rng = torch.Generator().manual_seed(4097)
    for _ in range(4):
        a = torch.randint(info.min, info.max + 1, (rows, capacity), dtype=bits, generator=rng)
        c = torch.randint(info.min, info.max + 1, (rows, capacity), dtype=bits, generator=rng)
        a[0, src_start : src_start + 3] = torch.tensor([0, info.min, 0x7E01 if bits == torch.int16 else 0x7FC00001], dtype=bits)
        a[:, src_start + count - 1] = info.min
        c[:, dst_start + count - 1] = 0
        expected = c.clone()
        expected[:, dst_start : dst_start + count] = a[:, src_start : src_start + count]
        actual = c.view(float_dtype).npu()
        kernel(a.view(float_dtype).npu(), actual)
        torch.testing.assert_close(actual.cpu().view(bits), expected, rtol=0, atol=0)


@pytest.mark.parametrize("src_width,ub_width,cols", [(4, 64, 4), (8, 16, 4), (64, 1, 1)])
def test_strided_dma_roundtrip(src_width, ub_width, cols):
    @T.prim_func
    def copy(src: T.Tensor((4, src_width), "int32"), dst: T.Tensor((4, cols), "int32")):
        with T.Kernel(1):
            ub = T.alloc_shared((4, ub_width), "int32")
            T.copy(src[:, :cols], ub[:, :cols])
            T.copy(ub[:, :cols], dst)

    kernel = tilelang.compile(copy, out_idx=-1, target="ascend")
    src = torch.arange(4 * src_width, dtype=torch.int32, device="npu").reshape(4, src_width)
    torch.testing.assert_close(kernel(src), src[:, :cols])


@pytest.mark.parametrize("rows", [0, 1, 4])
def test_dynamic_rows_with_fixed_middle_axis(rows):
    @T.prim_func
    def copy(src: T.Tensor((4, 2, 32), "float32"), dst: T.Tensor((4, 32), "float32"), n: T.int32):
        with T.Kernel(1):
            ub = T.alloc_shared((4, 32), "float32")
            if n > 0:
                T.copy(src[:n, 0, :], ub[:n, :])
                T.copy(ub[:n, :], dst[:n, :])

    kernel = tilelang.compile(copy, target="ascend")
    src = torch.arange(256, dtype=torch.float32, device="npu").reshape(4, 2, 32)
    dst = torch.full((4, 32), -1.0, device="npu")
    kernel(src, dst, rows)
    expected = torch.full_like(dst, -1.0)
    expected[:rows] = src[:rows, 0, :]
    torch.testing.assert_close(dst, expected)


def l0c_to_strided_gm_copy():
    ldd = T.dynamic("ldd", dtype="int64")
    m, n, k = 16, 16, 64

    @T.prim_func
    def kernel(
        a: T.Tensor((m, k), "bfloat16"),
        b: T.Tensor((n, k), "bfloat16"),
        out: T.StridedTensor((m, n), (ldd, 1), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((m, k), "bfloat16")
            b_l1 = T.alloc_l1((n, k), "bfloat16")
            acc = T.alloc_l0c((m, n), "float32")
            T.copy(a, a_l1)
            T.copy(b, b_l1)
            T.gemm(
                a_l1,
                b_l1,
                acc,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=3,
            )
            T.copy(acc, out[0, 0], unit_flag_ctrl=3)

    return kernel


def test_l0c_to_strided_gm_uses_runtime_row_stride():
    kernel = tilelang.compile(l0c_to_strided_gm_copy(), target="ascend")
    device = torch.device("npu")
    a = torch.randn((16, 64), dtype=torch.bfloat16, device=device)
    b = torch.randn((16, 64), dtype=torch.bfloat16, device=device)
    storage = torch.empty((16, 32), dtype=torch.float32, device=device)
    out = storage[:, :16]
    kernel(a, b, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, a.float() @ b.float().T)


FP4_N = 64


def fp4_copy():
    @T.prim_func
    def kernel(
        src: T.Tensor((FP4_N,), T.float4_e2m1fn),
        dst: T.Tensor((FP4_N,), T.float4_e2m1fn),
    ):
        with T.Kernel(1) as _:
            buf = T.alloc_shared((FP4_N,), T.float4_e2m1fn)
            T.copy(src, buf)
            T.copy(buf, dst)

    return kernel


@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="PyTorch float4_e2m1fn_x2 dtype is unavailable",
)
def test_gm2ub2gm_fp4_copy():
    kernel = tilelang.compile(
        fp4_copy(),
        out_idx=-1,
        target="ascend",
    )

    device = torch.device("npu")
    nbytes = FP4_N // 2
    src_bytes = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cpu").to(device)
    src_fp4 = src_bytes.view(torch.float4_e2m1fn_x2)
    out = kernel(src_fp4)
    torch.npu.synchronize()

    assert out.shape == (nbytes,)
    assert out.dtype == torch.float4_e2m1fn_x2
    out_bytes = out.view(torch.uint8)
    torch.testing.assert_close(out_bytes.cpu(), src_bytes.cpu())


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("reuse_pad_register", [False, True], ids=["pad-value", "data-select"])
def test_gm_to_ub_pad_value(reuse_pad_register):
    @T.prim_func
    def copy(A: T.Tensor((2, 30), "float32"), O: T.Tensor((2, 32), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((2, 32), "float32")
            if reuse_pad_register:
                T.ascend_set_copy_pad_value(-1.0, dtype="float32")
                T.copy(A, ub[:, :30], data_select=True)
            else:
                T.copy(A, ub[:, :30], pad_value=-1.0)
            T.copy(ub, O)

    a = torch.arange(60, dtype=torch.float32).reshape(2, 30)
    result = tilelang.compile(copy, target="ascend", out_idx=-1)(a.npu())
    expected = torch.full((2, 32), -1.0)
    expected[:, :30] = a
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
