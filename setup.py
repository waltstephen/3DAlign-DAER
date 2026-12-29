from pathlib import Path

from setuptools import find_packages, setup

version = {}
exec((Path(__file__).parent / "src" / "daer" / "_version.py").read_text(), version)

setup(
    name="daer",
    version=version["__version__"],
    description="3DAlign-DAER: Dynamic Attention Policy and Efficient Retrieval Strategy for Fine-grained 3D-Text "
                "Alignment at Scale",
    license="MIT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1",
        "pytorch-lightning>=2.1",
        "timm>=0.9",
        "open_clip_torch>=2.24",
        "safetensors",
        "numpy",
        "pyyaml",
    ],
    extras_require={
        "ann": ["faiss-cpu==1.8.0", "diskannpy==0.7.0", "numpy<2"],
        "test": ["pytest"],
    },
)
