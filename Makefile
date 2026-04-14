.PHONY: install install_dev clean train predict test

install:
	pip install -e .

install_dev:
	pip install -e . && pip install pytest

clean:
	rm -rf build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +

train:
	houses-train

predict:
	houses-predict

test:
	pytest -q
