from setuptools import setup, find_packages

setup(
    name="tat-ctgan",
    version="0.1.0",
    description="Temporal Transformer with Conditional Tabular GAN for Credit Card Fraud Detection",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "xgboost>=1.7.0",
        "imbalanced-learn>=0.11.0",
    ],
)
