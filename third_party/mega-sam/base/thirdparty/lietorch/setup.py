from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

import os
import os.path as osp


ROOT = osp.dirname(osp.abspath(__file__))


def _nvcc_arch_flags():
    """Use standard PyTorch architecture overrides, including PTX targets."""
    from torch.utils.cpp_extension import _get_cuda_arch_flags
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '7.0;7.5;8.0;8.6;9.0')
    return _get_cuda_arch_flags()


setup(
    name='lietorch',
    version='0.2',
    description='Lie Groups for PyTorch',
    author='teedrz',
    packages=['lietorch'],
    ext_modules=[
        CUDAExtension('lietorch_backends',
            include_dirs=[
                osp.join(ROOT, 'lietorch/include'),
                osp.join(ROOT, 'eigen')],
            sources=[
                'lietorch/src/lietorch.cpp',
                'lietorch/src/lietorch_gpu.cu',
                'lietorch/src/lietorch_cpu.cpp'],
            extra_compile_args={
                'cxx': ['-O2'],
                'nvcc': ['-O2'] + _nvcc_arch_flags(),
            }),

        CUDAExtension('lietorch_extras',
            sources=[
                'lietorch/extras/altcorr_kernel.cu',
                'lietorch/extras/corr_index_kernel.cu',
                'lietorch/extras/se3_builder.cu',
                'lietorch/extras/se3_inplace_builder.cu',
                'lietorch/extras/se3_solver.cu',
                'lietorch/extras/extras.cpp',
            ],
            extra_compile_args={
                'cxx': ['-O2'],
                'nvcc': ['-O2'] + _nvcc_arch_flags(),
            }),
    ],
    cmdclass={ 'build_ext': BuildExtension }
)


