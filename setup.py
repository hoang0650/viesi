from setuptools import find_packages, setup

setup(
    name="viesi",
    version="0.3.1",
    packages=find_packages(include=["src*", "viesi*"]),
    python_requires=">=3.10",
)
