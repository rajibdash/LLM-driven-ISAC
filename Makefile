# Author: Rajib Dash
.PHONY: build test poc smoke wheel clean

build:
	scripts/build_cpp.sh
test: build
	scripts/run_all_tests.sh
poc:
	scripts/run_full_poc.sh
smoke:
	scripts/run_full_poc.sh --train configs/train_smoke.yaml --outputs build/smoke
wheel:
	python3 -m build
clean:
	rm -rf build dist
