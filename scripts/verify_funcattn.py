"""Optional parity test with a local checkout of the authors' FUNCATTN code.

See README for the exact commit. No downloads or code generation are needed.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

from faprop.funcattn import AttentionSize, FunctionalAttention, attention_mesh


def compare(dim, size, upstream):
    candidate = FunctionalAttention(dim, size).double()
    upstream = upstream.double()
    # All parameters, initial temperatures, regularizers and identity buffers.
    candidate.load_state_dict(upstream.state_dict(), strict=True)
    axis = torch.arange(8, dtype=torch.double) * (math.tau / 8)
    coords = torch.stack(torch.meshgrid(*([axis] * dim), indexing="ij"), -1).reshape(
        -1, dim
    )
    mesh = attention_mesh(coords)
    z = torch.randn(2, len(coords), size.width, dtype=torch.double, requires_grad=True)
    actual, C = candidate(z, mesh, return_map=True)
    if dim == 1:
        expected, ref_map = upstream(z, z, z, pos=mesh.position.expand(2, -1, -1))
        torch.testing.assert_close(C, ref_map, rtol=1.0e-10, atol=1.0e-11)
    else:
        expected = upstream(z)
    torch.testing.assert_close(actual, expected, rtol=1.0e-10, atol=1.0e-11)
    probe = torch.randn_like(actual)

    def vjp(layer, out):
        inputs = {"input": z, **dict(layer.named_parameters())}
        grads = torch.autograd.grad(out, tuple(inputs.values()), grad_outputs=probe)
        return dict(zip(inputs, grads, strict=True))

    grad = vjp(candidate, actual)
    ref_grad = vjp(upstream, expected)
    torch.testing.assert_close(grad, ref_grad, rtol=1.0e-9, atol=1.0e-10)
    diff = max((grad[name] - ref_grad[name]).abs().max().item() for name in grad)
    error = (actual - expected).abs().max().item()
    print(
        f"{dim}D {size}   max output delta {error:.3g}   max gradient delta {diff:.3g}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "checkout", type=Path, help="trusted local xjffff/FUNCATTN checkout"
    )
    root = parser.parse_args().checkout.resolve()
    sys.path.insert(0, str(root / "Burgers-Super-Res"))
    sys.path.insert(0, str(root / "PDE-StandardBenchmark" / "model"))
    from Functional_attention import FunctionalMap_Attention_Structured_Mesh_2D as Grid
    from model.simple_transformer import (
        FunctionalMap_Attention_Irregular_Mesh as Points,
    )

    torch.manual_seed(42)
    torch.set_num_threads(1)
    for width, heads, basis in [(22, 1, 64), (92, 1, 64), (24, 4, 12)]:
        compare(1, AttentionSize(width, heads, basis), Points(basis, width, heads))
    for width, heads, basis in [(16, 8, 32), (256, 8, 32)]:
        compare(
            2,
            AttentionSize(width, heads, basis),
            Grid(width, heads, basis_num=basis, H=8, W=8, solve_half=True),
        )


if __name__ == "__main__":
    main()
