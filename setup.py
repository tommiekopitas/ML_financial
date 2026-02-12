from setuptools import setup, find_packages

setup(
    name="neural-stochastic-vol",
    version="1.0.0",
    author="Your Name",
    description="Neural Stochastic Volatility & Options Pricing Engine",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "torch>=2.0.0",
        "matplotlib>=3.7.0",
        "plotly>=5.14.0",
        "tqdm>=4.65.0",
        "scikit-learn>=1.2.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Office/Business :: Financial",
    ],
)
