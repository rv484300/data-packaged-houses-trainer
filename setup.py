from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="houses_trainer",
    version="0.1.0",
    description="House Prices Kaggle trainer using ensemble methods (Random Forest + Gradient Boosting)",
    author="rv484300",
    packages=find_packages(),
    include_package_data=True,
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "houses-train=trainer.main:main",
            "houses-predict=trainer.main:predict",
        ],
    },
    python_requires=">=3.8",
)
