
from setuptools import setup, find_packages

setup(
    name='torch-env',
    version='0.1.0',
    packages=find_packages(include=['src', 'src.*']),
    install_requires=[
        'hydra',
        'torch',
        'numpy',
        'pybullet', 
        'gymnasium',
    ]
)
