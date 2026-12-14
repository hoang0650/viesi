from pathlib import Path
from setuptools import find_packages, setup

setup(
    name="viesi",
    version="0.3.0",
    description="VIESI standalone Python library for hybrid SSM/MLA, MoD/MoE, BitLinear, and recurrent latent depth models",
    long_description=Path("README.md").read_text(encoding="utf-8") if Path("README.md").exists() else "",
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    package_dir={"": "src"},
    py_modules=["viesi"],
    packages=find_packages(where="src"),
    install_requires=[
        "torch>=2.1",
        "pyyaml>=6.0",
    ],
    extras_require={
        "hf": ["transformers>=4.40", "safetensors>=0.4"],
        "dev": ["pytest>=7.0"],
    },
    include_package_data=True,
    package_data={
        "viesi": ["../configs/*.yaml"],
    },
)