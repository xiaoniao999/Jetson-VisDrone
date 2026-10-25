#!/usr/bin/env python3
"""Execute actual GPU kernels; package imports/CUDA availability alone cannot pass."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys


def check(report, name, action):
    result = action()
    report['checks'].append(dict(name=name, passed=True, result=result))
    print(f'PASS: {name}', flush=True)


def run(report, contract):
    import torch
    import torchvision
    report.update(python=platform.python_version(), executable=sys.executable,
                  torch=torch.__version__, torchvision=torchvision.__version__,
                  torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    for name, actual in [('torch', torch.__version__), ('torchvision', torchvision.__version__)]:
        if actual != contract['packages'][name]:
            raise RuntimeError(f'{name}: expected {contract["packages"][name]}, got {actual}')
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA is unavailable; CPU fallback cannot pass')
    torch.cuda.set_device(0)
    capability = list(torch.cuda.get_device_capability(0))
    report.update(device=torch.cuda.get_device_name(0), capability=capability,
                  compiled_architectures=torch.cuda.get_arch_list())
    if capability != contract['target']['device_capability']:
        raise RuntimeError(f'Unexpected GPU capability: {capability}; expected Orin [8, 7]')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator().manual_seed(20261019)

    def arithmetic():
        tensor = torch.tensor([1., 2.], device='cuda')
        result = tensor.square().sum()
        torch.cuda.synchronize()
        if result.device.type != 'cuda' or result.item() != 5.:
            raise RuntimeError('GPU arithmetic result differs')
        return float(result.item())

    def matmul():
        a = torch.randn(96, 96, generator=generator)
        b = torch.randn(96, 96, generator=generator)
        expected = a @ b
        actual_gpu = a.cuda() @ b.cuda()
        torch.cuda.synchronize()
        actual = actual_gpu.cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        return dict(max_abs_error=float((actual-expected).abs().max()))

    def convolution():
        if not torch.backends.cudnn.is_available():
            raise RuntimeError('cuDNN is unavailable')
        from torch.nn import functional as F
        image = torch.randn(1, 3, 32, 32, generator=generator)
        weight = torch.randn(8, 3, 3, 3, generator=generator)
        expected = F.conv2d(image, weight, padding=1)
        actual_gpu = F.conv2d(image.cuda(), weight.cuda(), padding=1)
        torch.cuda.synchronize()
        actual = actual_gpu.cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        return dict(max_abs_error=float((actual-expected).abs().max()))

    def nms():
        boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.],
                              [20., 20., 30., 30.]], device='cuda')
        scores = torch.tensor([.9, .8, .7], device='cuda')
        keep = torchvision.ops.nms(boxes, scores, .5)
        torch.cuda.synchronize()
        if keep.device.type != 'cuda' or keep.cpu().tolist() != [0, 2]:
            raise RuntimeError('torchvision GPU NMS result differs')
        return [0, 2]

    with torch.inference_mode():
        for name, action in [('gpu_arithmetic', arithmetic), ('fp32_matmul', matmul),
                             ('fp32_convolution', convolution), ('torchvision_gpu_nms', nms)]:
            check(report, name, action)
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; keep prior evidence and select a new output')
    report = dict(passed=False, checks=[], timestamp=datetime.now(timezone.utc).isoformat(),
                  scope='GPU primitives only; detection-model smoke and performance remain pending')
    try:
        contract = json.loads(Path(__file__).with_name('jetson_gpu_python.json').read_text())
        run(report, contract)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(f'FAIL: {report["error"]}', file=sys.stderr)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
