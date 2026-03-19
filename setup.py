from setuptools import setup, find_packages

setup(
    name="aml-detection-system",
    version="0.1.0",
    description="Real-time Anti Money Laundering Detection System",
    author="Ankit",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "pydantic>=2.0.0",
        "kafka-python>=2.0.2",
        "sqlalchemy>=2.0.0",
        "neo4j>=5.15.0",
        "mlflow>=2.10.0",
        "fastapi>=0.109.0",
        "pyyaml>=6.0.1",
        "click>=8.1.0",
        "rich>=13.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "pytest-asyncio>=0.23.0",
            "pytest-cov>=4.1.0",
        ]
    },
)
