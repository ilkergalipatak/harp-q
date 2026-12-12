PYTHON ?= python3
CMAKE ?= cmake
NVCC ?= nvcc
BUILD_DIR ?= build
CUDA_ARCH ?= 89

NVCC_HOST_FLAGS := -Wall -Wextra -msse4.2 -pthread
NVCC_BASE_FLAGS := -O3 -std=c++17 -arch=sm_$(CUDA_ARCH) -Inative/include

ENGINE_BINS := \
	$(BUILD_DIR)/bin/harpq_run \
	$(BUILD_DIR)/bin/harpq_run_dense_stream \
	$(BUILD_DIR)/bin/harpq_run_dense_neuron \
	$(BUILD_DIR)/bin/harpq_run_moe \
	$(BUILD_DIR)/bin/harpq_run_gptoss \
	$(BUILD_DIR)/bin/harpq_run_glm5 \
	$(BUILD_DIR)/bin/harpq_run_qwen4

.PHONY: help build build-cmake build-nvcc build-cpu install install-native test doctor wheel clean

help:
	@echo "HARP-Q Makefile targets:"
	@echo "  make install        Install harpq Python package (zero mandatory deps)"
	@echo "  make build          Build all CUDA engines + libharpq_sym_gemv.so (auto: CMake or direct nvcc)"
	@echo "  make build-cmake    Build via CMake (CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make build-nvcc     Build directly with nvcc (no CMake required; CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make build-cpu      Build portable C++17 CPU core library via CMake"
	@echo "  make install-native Install compiled binaries/libs into ~/.local"
	@echo "  make test           Run core Python unit tests"
	@echo "  make doctor         Inspect host GPU/io_uring/engine status"
	@echo "  make wheel          Build portable .whl package into dist/"
	@echo "  make clean          Remove build/ and dist/ artifacts"

install:
	$(PYTHON) -m pip install -e . --no-build-isolation --no-deps

build:
	@if command -v $(CMAKE) >/dev/null 2>&1; then \
		$(MAKE) build-cmake BUILD_DIR=$(BUILD_DIR) CUDA_ARCH=$(CUDA_ARCH); \
	else \
		echo "cmake not found; building directly with $(NVCC) (CUDA_ARCH=$(CUDA_ARCH))..."; \
		$(MAKE) build-nvcc BUILD_DIR=$(BUILD_DIR) CUDA_ARCH=$(CUDA_ARCH); \
	fi

build-cmake:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DHARPQ_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)
	$(CMAKE) --build $(BUILD_DIR) --parallel

$(BUILD_DIR)/obj/symmetric_progressive.o: native/src/symmetric_progressive.cpp
	@mkdir -p $(BUILD_DIR)/obj
	$(NVCC) $(NVCC_BASE_FLAGS) -Xcompiler "-fPIC $(NVCC_HOST_FLAGS)" -c $< -o $@

$(BUILD_DIR)/obj/symmetric_progressive_gemv.o: native/src/symmetric_progressive_gemv.cu
	@mkdir -p $(BUILD_DIR)/obj
	$(NVCC) $(NVCC_BASE_FLAGS) -Xcompiler "-fPIC $(NVCC_HOST_FLAGS)" -c $< -o $@

$(BUILD_DIR)/lib/libharpq_sym_gemv.so: $(BUILD_DIR)/obj/symmetric_progressive.o $(BUILD_DIR)/obj/symmetric_progressive_gemv.o native/src/symmetric_gemv_c_api.cu
	@mkdir -p $(BUILD_DIR)/lib
	$(NVCC) $(NVCC_BASE_FLAGS) -shared -Xcompiler "-fPIC $(NVCC_HOST_FLAGS)" $^ -o $@

$(BUILD_DIR)/bin/%: native/engines/%.cu $(BUILD_DIR)/obj/symmetric_progressive.o $(BUILD_DIR)/obj/symmetric_progressive_gemv.o
	@mkdir -p $(BUILD_DIR)/bin
	$(NVCC) $(NVCC_BASE_FLAGS) --cudart static -Xcompiler "$(NVCC_HOST_FLAGS)" $^ -o $@ -lpthread -ldl

$(BUILD_DIR)/bin/harpq_symmetric_progressive_cuda_test: native/tests/symmetric_progressive_cuda_test.cu $(BUILD_DIR)/obj/symmetric_progressive.o $(BUILD_DIR)/obj/symmetric_progressive_gemv.o
	@mkdir -p $(BUILD_DIR)/bin
	$(NVCC) $(NVCC_BASE_FLAGS) --cudart static -Xcompiler "$(NVCC_HOST_FLAGS)" $^ -o $@ -lpthread

build-nvcc: $(BUILD_DIR)/lib/libharpq_sym_gemv.so $(ENGINE_BINS) $(BUILD_DIR)/bin/harpq_symmetric_progressive_cuda_test
	@echo "HARP-Q native CUDA build complete -> $(BUILD_DIR)/bin & $(BUILD_DIR)/lib"

build-cpu:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DHARPQ_ENABLE_CUDA=OFF
	$(CMAKE) --build $(BUILD_DIR) --parallel

install-native:
	@mkdir -p "$${HOME}/.local/bin" "$${HOME}/.local/lib"
	cp -f $(BUILD_DIR)/bin/harpq_run* "$${HOME}/.local/bin/"
	cp -f $(BUILD_DIR)/lib/libharpq_sym_gemv.so "$${HOME}/.local/lib/"
	@echo "Installed HARP-Q native engines -> ~/.local/bin and libharpq_sym_gemv.so -> ~/.local/lib"

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

doctor:
	PYTHONPATH=src $(PYTHON) -m harpq.cli doctor

wheel:
	$(PYTHON) -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist

clean:
	rm -rf $(BUILD_DIR) dist src/harpq.egg-info
