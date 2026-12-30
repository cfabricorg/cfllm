CFABRIC ?= ../cfabric/cfabric
CF := $(abspath $(CFABRIC))
BUILD := build

# Host-tuned x86-64 codegen: CFabric probes the build host for AVX/FMA/BMI2
# when CF_X64_CPU asks for it (baseline stays the default without this).
# Override with CF_X64_CPU=baseline for a portable binary.
ifeq ($(shell uname -m),x86_64)
export CF_X64_CPU ?= native
endif

.PHONY: all check kernels
all: cfllm

$(BUILD):
	mkdir -p $@

CFPKG := $(dir $(CF))tools/cfpkg
LSP := $(dir $(CF))src/lsp
QWEN4 := $(BUILD)/qwen4.o
DENSE := $(BUILD)/dense.o
VERIFY := $(BUILD)/verify.o
GPT_DRAFT := $(BUILD)/gpt-draft.o
SHORTLIST := $(BUILD)/shortlist.o
EXUO := $(BUILD)/exuo.o
STORIES := $(BUILD)/stories.o
QWEN3_OPS := $(BUILD)/qwen3.o
LORA := $(BUILD)/lora.o
DIFF := $(BUILD)/diffusion.o
JSON := $(BUILD)/json.o
TOML := $(BUILD)/toml.o
ROUTE := $(BUILD)/route.o
CUDA := $(BUILD)/cuda.o
SCALAR := $(BUILD)/qwen4-scalar.o

MIXED_LINK := --link
# CFabric's arm64 Mach-O --link accepts source files only.
ifeq ($(shell $(CF) --print-target),target=aarch64-macos)
# Use the hosted linker for targets that include the host NEON object.
MIXED_LINK :=
QWEN4 := src/kernels/qwen4.chpl
DENSE := src/kernels/dense.chpl
VERIFY := src/kernels/verify.chpl
GPT_DRAFT := src/kernels/gpt_draft.chpl
SHORTLIST := src/kernels/shortlist.chpl
EXUO := src/kernels/exuo.chpl
STORIES := src/models/stories.chpl
QWEN3_OPS := src/models/qwen3.chpl
LORA := src/train/lora.chpl
DIFF := src/kernels/diffusion.chpl
# Standalone tests also need an output directory when no objects are built.
$(QWEN4) $(DENSE) $(VERIFY) $(GPT_DRAFT) $(SHORTLIST) $(EXUO) $(STORIES) $(QWEN3_OPS) $(LORA) $(DIFF): | $(BUILD)
JSON := $(LSP)/json.c $(LSP)/json.h
TOML := $(CFPKG)/toml.c
ROUTE := src/route.c
CUDA := src/kernels/cuda.c src/kernels/cuda.h $(BUILD)/device.h
SCALAR := $(QWEN4)
$(BUILD)/bench-scalar: SCALAR_FLAGS := --no-simd
LINK_FLAGS := --grow-buffers -I$(BUILD)
cfllm: GATEWAY_FLAGS := -Du_int32_t=uint32_t
cfllm: $(CFPKG)/toml.h | $(BUILD)/flash-metal.dylib
metal: $(BUILD)/qscore.dylib $(BUILD)/qscore.metal $(BUILD)/flash-metal.dylib
endif

$(BUILD)/qwen3.o: src/models/qwen3.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/qwen4.o: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/kernel-test: tests/kernels.c src/kernels/qwen4.c src/kernels/qwen4.h $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ tests/kernels.c src/kernels/qwen4.c $(QWEN4)

$(BUILD)/dense.o: src/kernels/dense.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/dense-test: tests/dense.c src/kernels/ggml.c src/kernels/requant.c src/kernels/ggml.h src/kernels/dense.h $(DENSE)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

kernels: $(BUILD)/kernel-test $(BUILD)/exuo-test $(BUILD)/dense-test
	./$<
	./$(BUILD)/exuo-test
	./$(BUILD)/dense-test

$(BUILD)/json.o: $(LSP)/json.c $(LSP)/json.h $(CF) | $(BUILD)
	$(CF) -c -o $@ $<
$(BUILD)/toml.o: $(CFPKG)/toml.c $(CFPKG)/toml.h $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/route.o: src/route.c $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

FORMATS := src/models/safetensors.c src/models/formats.c src/models/gguf.c
HIP_HEADERS := src/kernels/hip.h src/kernels/hip-abi.h src/kernels/hip-cache.h $(BUILD)/gfx1030.h
cfllm: src/kernels/q4-backend.h src/models/q4gguf.h src/kernels/q4-mlx.h
SERVER := src/models/q4gguf.c src/models/inkling.c src/models/ink-pack.c src/kernels/hip.c src/guide.c src/models/dflash.c src/models/qgenerate.c src/models/qtoken.c src/models/qchat.c src/kernels/qwen4.c src/models/qwen4.c $(FORMATS) src/timing.c src/gateway.c src/config.c src/effort.c src/local.c src/models/stories.c
SERVER += src/models/qwen3.c src/models/q3run.c src/models/q3decode.c src/train/q3tune.c src/train/head.c src/train/tune.c src/train/qwen3.c src/train/chat.c
SERVER += src/train/q3lora.c
SERVER += src/models/diffusion.c src/models/diffqwen.c src/train/diffusion.c src/train/difftune.c
cfllm: src/models/diffusion.h
cfllm: src/train/q3lora.h src/train/fhead.h
SERVER += src/train/fhead.c src/train/ftune.c
cfllm: src/train/ftune.h
SERVER += src/train/split.c src/train/distill.c
SERVER += src/kernels/linear.c src/models/strata.c src/models/gptoss.c src/models/gptrun.c
cfllm: src/kernels/linear.h src/models/gptrun.h
$(BUILD)/linear.ptx $(BUILD)/cuda.o: src/kernels/linear.h
GEMMA4_SRC := src/models/gemma4.c src/models/g4token.c src/kernels/ggml.c
GEMMA4_HEADERS := src/models/gemma4.h src/models/bpe.h src/models/gguf.h src/kernels/ggml.h
SERVER += $(GEMMA4_SRC) src/models/g4run.c src/models/g4assistant.c src/models/g4chat.c src/models/g4cli.c
cfllm: src/kernels/g4-metal.h src/models/g4profile.h src/models/g4snapshot.h
SERVER += src/models/g4snapshot.c
SERVER += src/train/g4learn.c src/train/g4seed.c src/train/continuation.c
SERVER += src/train/g4adapt.c
cfllm: src/train/g4adapt.h
SERVER += src/train/g4distill.c src/train/g4fit.c
cfllm: src/train/g4fit.h
cfllm: src/train/g4learn.h src/train/continuation.h
cfllm: src/providers.h src/router.h src/systemone.h src/environment.h
SERVER += src/providers.c src/systemone.c
SERVER += src/models/g4compact.c src/models/g4profile.c src/models/quantize.c src/kernels/requant.c
cfllm: src/models/g4chat.h
SERVER += src/models/flash.c src/models/ftoken.c src/models/fdecode.c src/models/frun.c src/models/fsession.c src/models/fimage.c src/kernels/ggdot.c
SERVER += src/speculative.c src/prediction.c
cfllm: src/prediction.h
cfllm: src/models/overtone.h src/models/overtone.inc
cfllm: src/models/fsession.h src/models/freply.inc
cfllm: src/models/fdecode.h src/kernels/flash-metal.h
cfllm: src/models/flash.h src/models/ftoken.h src/models/bpe.h
G4_CUDA_HEADERS := src/kernels/cuda/peaks.h src/models/g4assistant.h src/kernels/cuda/g4assistant.inc src/kernels/g4cuda.h src/kernels/cuda/gemma4.inc $(GEMMA4_HEADERS)
cfllm: $(G4_CUDA_HEADERS) src/kernels/dense.h
cfllm: src/cli.h src/output.h src/vocabulary.h src/experts.h src/expert_reports.h src/digest.h src/capabilities.h
SERVER += src/capabilities.c
SERVER += src/cli.c src/train/overtone.c src/output.c src/console.c src/special.c src/vocabulary.c src/experts.c src/expert_reports.c src/bench.c src/pull.c src/list.c $(CFPKG)/sha256.c
cfllm $(BUILD)/gptoss.dylib $(BUILD)/gptoss-test: src/kernels/ggml.h
cfllm: src/diffusion-pins.h src/pull.h src/models/gguf.h $(CFPKG)/sha256.h
OBJECTS := $(CUDA) $(DENSE) $(QWEN4) $(QWEN3_OPS) $(JSON) $(ROUTE) $(TOML) $(STORIES) $(VERIFY) $(SHORTLIST) $(EXUO) $(LORA) $(DIFF) $(GPT_DRAFT)

# Use the host compiler for the x86 and Arm intrinsics. Preserve the
# scalar Arm reduction order when converting the cache and scoring rows.
HOSTCC ?= cc
GGARCH := $(shell uname -m)
ifeq ($(GGARCH),x86_64)
GGAVX := $(BUILD)/ggavx.o
$(BUILD)/ggavx.o: src/kernels/ggavx.c src/kernels/ggml.h | $(BUILD)
	$(HOSTCC) -O3 -std=c99 -Wall -Wextra -c -o $@ src/kernels/ggavx.c
else
GGAVX := src/kernels/ggavx.c
endif
# Only the Arm intrinsics need the host compiler on aarch64.
ifneq ($(filter aarch64 arm64,$(GGARCH)),)
GGARM := $(BUILD)/ggarm.o
$(BUILD)/ggarm.o: src/kernels/ggarm.c src/kernels/ggdot.h src/kernels/ggml.h | $(BUILD)
	$(HOSTCC) -O3 -std=c99 -Wall -Wextra -DCFLLM_NEON -c -o $@ $<
else
GGARM := src/kernels/ggarm.c
endif
OBJECTS += $(GGAVX) $(GGARM)
cfllm: src/train/q3tune.h src/train/head.h src/models/q3ops.h src/models/qwen3.h src/train/lora.h src/train/tune.h src/train/qwen3.h src/train/reader.h src/train/chat.h
cfllm: src/models/inkling.h src/models/ink-layout.h src/guide.h src/speculative.h src/vocab.h src/kernels/exuo.h
cfllm: $(HIP_HEADERS) src/kernels/qscore-metal.h src/models/gptoss.h $(SERVER) src/models/dflash.h src/models/qgenerate.h src/models/qroute.h src/models/qtopk.h src/models/qtoken.h src/models/qindex.h src/models/qchat.h src/models/qwen4.h src/models/safetensors.h src/timing.h src/sampling.h src/models/formats.h src/config.h src/local.h src/models/stories.h $(OBJECTS)
	$(CF) -I$(BUILD) -I$(CFPKG) -I$(LSP) $(GATEWAY_FLAGS) $(LINK_FLAGS) $(MIXED_LINK) -o $@.new $(SERVER) $(filter-out %.h,$(OBJECTS))
	mv $@.new $@

$(BUILD)/effort-test: tests/effort.c src/effort.c $(ROUTE) $(JSON)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/guide-test: tests/guide.c src/guide.c src/guide.h src/sampling.h src/models/qtopk.h $(JSON) | $(BUILD)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/diffusion.o: src/kernels/diffusion.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/lora.o: src/train/lora.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/flash-head-test: tests/flash-head.c src/train/fhead.c src/train/fhead.h src/train/head.c src/train/head.h src/train/lora.h src/models/flash.h $(LORA)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/lora-test: tests/lora.c src/train/lora.h $(LORA)
	$(CF) $(LINK_FLAGS) --link -o $@ tests/lora.c $(LORA)

$(BUILD)/expert-reports-test: tests/expert-reports.c src/expert_reports.c src/expert_reports.h src/experts.h src/output.h src/vocabulary.h $(CF) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter %.c,$^)

# Opt in to real checkpoint downloads and CUDA hardware checks.
.PHONY: check-diffusion-cuda check-diffusion-kernels
check-diffusion-cuda: cfllm check-diffusion-kernels
	python3 tests/diffusion-cuda.py

check-diffusion-kernels: $(BUILD)/diffusion-cuda-test
	./$<

$(BUILD)/diffusion-cuda-test: tests/diffusion-cuda.c $(CUDA) src/kernels/linear.h
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

check: $(BUILD)/expert-reports-test $(BUILD)/flash-head-test $(BUILD)/ggemm-test $(BUILD)/ggattention-test
check: cfllm kernels check-hip-available $(BUILD)/q3decode-test $(BUILD)/lora-test $(BUILD)/guide-test $(BUILD)/qindex-test $(BUILD)/effort-test $(BUILD)/speculative-test $(BUILD)/qtopk-test $(BUILD)/vocab-test $(BUILD)/flash-token-test
	./$(BUILD)/ggemm-test
	./$(BUILD)/ggattention-test
	./$(BUILD)/lora-test
	./$(BUILD)/flash-head-test
	./$(BUILD)/q3decode-test
	./$(BUILD)/guide-test
	./tests/merge.sh
	./tests/split.sh
	./tests/qcontext.sh
	./tests/workers.sh
	python3 tests/diffusion.py
	python3 tests/chat.py
	python3 tests/vocabulary.py
	python3 tests/capabilities.py
	python3 tests/experts.py
	python3 tests/expert-reports.py $(BUILD)/expert-reports-test
	python3 tests/compact_experts.py
	python3 tests/bench.py
	python3 tests/bench-gpt-decode.py
	python3 tests/strata.py
	python3 tests/profiles.py
	python3 tests/pull.py
	python3 tests/list.py
	python3 tests/quantize.py
	python3 tests/providers.py
	python3 tests/systemone.py
	python3 tests/router.py
	python3 tests/router_learning.py
	python3 tests/router_dataset.py
	python3 tests/distill.py
	python3 tests/ai-benchmark.py
	python3 -B tests/gemma-evolve.py
	python3 tests/flash.py
	./$(BUILD)/flash-token-test
	./$(BUILD)/qindex-test
	./$(BUILD)/qtopk-test
	./$(BUILD)/effort-test
	./$(BUILD)/speculative-test
	./$(BUILD)/vocab-test

$(BUILD)/qwen4-scalar.o: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) --no-simd -c -o $@ $<

$(BUILD)/bench: tests/bench.c $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $^

$(BUILD)/bench-scalar: tests/bench.c $(SCALAR)
	$(CF) $(SCALAR_FLAGS) $(LINK_FLAGS) --link -o $@ $^

$(BUILD)/bench-chapel: tests/bench-chapel.c $(DENSE) $(QWEN3_OPS) $(QWEN4) $(LORA) \
                       src/kernels/dense.h src/models/q3ops.h src/kernels/qwen4.h src/train/lora.h
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: bench-chapel
bench-chapel: $(BUILD)/bench-chapel
	$<

.PHONY: update-readme-benchmark
update-readme-benchmark: cfllm
	python3 tools/ai-benchmark.py $(AI_BENCH_ARGS)

.PHONY: bench
bench: kernels $(BUILD)/bench $(BUILD)/bench-scalar
	./$(BUILD)/bench-scalar
	./$(BUILD)/bench

.PHONY: bench-ple
bench-ple: $(BUILD)/bench-ple
	./$<

$(BUILD)/bench-ple: tests/bench-ple.c src/kernels/qwen4.c src/kernels/qwen4.h src/kernels/draft.h $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/verify.o: src/kernels/verify.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/speculative-test: tests/speculative.c src/prediction.c src/prediction.h $(JSON) src/timing.h src/speculative.c src/speculative.h src/train/continuation.c src/train/continuation.h src/sampling.h $(VERIFY) $(GPT_DRAFT)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ tests/speculative.c src/prediction.c $(filter-out %.h,$(JSON)) src/speculative.c src/train/continuation.c $(VERIFY) $(GPT_DRAFT)

$(BUILD)/stories.o: src/models/stories.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

STORY_INPUTS := src/guide.c $(JSON) $(FORMATS) src/models/stories.c $(STORIES) $(CUDA) $(LORA) src/train/lora.h
STORY_INPUTS += src/timing.h src/speculative.h src/speculative.c src/train/continuation.h src/train/continuation.c $(VERIFY) $(GPT_DRAFT)
$(BUILD)/story-test: tests/stories.c $(STORY_INPUTS) src/models/formats.h src/models/stories.h
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $< $(filter-out %.h,$(STORY_INPUTS))

$(BUILD)/bench-stories: tests/bench-stories.c $(STORY_INPUTS) src/models/formats.h src/models/stories.h
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $< $(filter-out %.h,$(STORY_INPUTS))

.PHONY: bench-stories bench-stories-cuda check-stories-cuda
bench-stories: $(BUILD)/bench-stories
	./$<

bench-stories-cuda: $(BUILD)/bench-stories
	./$< --cuda

check-stories-cuda: $(BUILD)/story-test cfllm
	./$< --cuda
	./$< --cuda-adapter
	./tests/tune.sh --cuda
	./tests/local-http.sh --cuda
	./tests/local-http.sh --hybrid

.PHONY: check-local
check-local: $(BUILD)/story-test cfllm
	./$<
	./tests/tune.sh
	./tests/stories-device.sh
	./tests/local-http.sh

GPT_SRC := src/models/gptoss.c src/models/gguf.c src/models/formats.c
$(BUILD)/gptoss-test: tests/gptoss.c $(GPT_SRC) src/models/gptoss.h src/models/formats.h | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter %.c,$^)

.PHONY: check-gpt-oss-cpu
check-gpt-oss-cpu: $(BUILD)/gptoss-test
	./$< build/models/gpt-oss-20b.gguf

GPT_WEIGHTS := src/kernels/GptWeights.chpl
$(BUILD)/gpt-linear.metal: src/kernels/gptoss.chpl $(GPT_WEIGHTS) $(CF) | $(BUILD)
	$(CF) --gpu=metal --gpu-auto-loop --gpu-kernel=gpt_linear $< -o $@.new && mv $@.new $@

$(BUILD)/gpt-%.metal: src/kernels/gpt_%.chpl $(GPT_WEIGHTS) $(CF) | $(BUILD)
	$(CF) --gpu=metal --gpu-auto-loop --gpu-kernel=gpt_$* $< -o $@.new && mv $@.new $@

GPT_METAL := $(addprefix $(BUILD)/gpt-,linear.metal head.metal vocab.metal batch.metal bias.metal residual.metal)
$(BUILD)/gptoss.dylib $(BUILD)/gptoss-metal $(BUILD)/gptoss-verify $(BUILD)/profile-decode $(BUILD)/profile-waits $(BUILD)/profile-tiles: | $(GPT_METAL)
$(BUILD)/gptoss.dylib $(BUILD)/gptoss-verify $(BUILD)/profile-decode $(BUILD)/profile-waits $(BUILD)/profile-tiles: src/guide.c src/guide.h src/sampling.h src/models/qtopk.h $(LSP)/json.c src/timing.h src/vocab.h $(BUILD)/shortlist.o src/speculative.h $(BUILD)/verify.o

$(BUILD)/shortlist.o: src/kernels/shortlist.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/gptoss-metal: tests/gptoss-metal.m src/kernels/gptoss-metal.h $(GPT_SRC) src/models/gptoss.h src/models/formats.h | $(BUILD)
	xcrun clang -O3 -DCFLLM_METAL_TEST -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(GPT_SRC)

$(BUILD)/profile-experts: tests/profile-experts.m src/kernels/gptoss-metal.h $(GPT_SRC) src/models/gptoss.h src/models/formats.h | $(BUILD) $(GPT_METAL)
	xcrun clang -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(GPT_SRC)

.PHONY: profile-experts
profile-experts: $(BUILD)/profile-experts
	./$<

.PHONY: check-gpt-oss-metal
check-gpt-oss-metal: $(BUILD)/gptoss-metal
	./$< build/models/gpt-oss-20b.gguf

$(BUILD)/gptoss.dylib: src/models/gptoss-metal.m src/timing.h $(BUILD)/gpt-draft.o src/kernels/gptoss-metal.h src/models/gptoss.h src/models/gguf.c src/models/formats.c src/models/formats.h | $(BUILD)
	xcrun clang -I$(LSP) -dynamiclib -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(filter %.c %.o,$^)

ifeq ($(shell uname -s),Darwin)
.PHONY: metal
all: metal
metal: cfllm $(BUILD)/gptoss.dylib
endif

FLASH_METAL_SHADERS := $(addprefix $(BUILD)/flash-,read.metal delta.metal swiglu.metal conv.metal peak.metal)

.PHONY: link-tev1 link-ornith
link-tev1 link-ornith: link-%:
	sh tools/link-qwen35.sh $*

.PHONY: fetch-gpt-oss link-gpt-oss-ollama
fetch-gpt-oss: cfllm
	@set -e; dest=build/models/gpt-oss-20b.gguf; \
	if test -e "$$dest" || test -L "$$dest"; then \
	    ./cfllm inspect etc/gptoss.toml; \
	else \
	    model=$$(./cfllm pull gpt-oss:20b); \
	    ln -s "$${model##*/}" "$$dest"; \
	fi

link-gpt-oss-ollama:
	./tools/fetch-gpt-oss.sh

.PHONY: check-gpt-oss
check-gpt-oss: cfllm $(BUILD)/gptoss.dylib
	./tests/gpt-oss.sh

.PHONY: fetch-stories
fetch-stories:
	./tools/fetch-stories.sh

.PHONY: clean
clean:
	rm -f $(BUILD)/qwen4-logits $(BUILD)/qwen4-tuned.h $(BUILD)/qwen4-tuned-test $(BUILD)/cuda-tuned.o $(BUILD)/cfllm-tuned
	rm -f $(BUILD)/ink-pack $(BUILD)/ink-token $(BUILD)/ink-wave $(BUILD)/ink-cuda-sim $(BUILD)/ink-cuda-test $(BUILD)/ink-cuda-host
	rm -f $(BUILD)/ink-cpu.txt $(BUILD)/ink-gfx1030.txt $(BUILD)/ink-cuda.txt
	rm -f $(BUILD)/batch.hip.inc $(BUILD)/gfx1030.h $(BUILD)/gfx1030.hsaco $(BUILD)/embed-hsaco $(BUILD)/hip-test $(BUILD)/hip-wave $(BUILD)/hip-cache $(BUILD)/gfx1030.s $(BUILD)/gfx1030-native.s
	rm -f $(BUILD)/linear-test $(BUILD)/project-*.so $(BUILD)/project.so
	rm -f $(BUILD)/vocab-test $(BUILD)/guide-test $(BUILD)/flash-token-test $(BUILD)/flash-parity-test $(BUILD)/flashcuda-test $(BUILD)/diffusion-cuda-test
	rm -f $(BUILD)/diffusion.o $(BUILD)/shortlist.o $(BUILD)/profile-experts $(BUILD)/profile-decode $(BUILD)/profile-waits $(BUILD)/profile-tiles
	rm -f $(BUILD)/flash-metal.dylib $(FLASH_METAL_SHADERS)
	rm -f $(BUILD)/q4-hip-test $(BUILD)/q4-hip-ggml.o
	rm -f $(BUILD)/mlx-swiglu.inc $(BUILD)/mlx-swiglu.metal $(BUILD)/mlx-gate.inc $(BUILD)/mlx-gate.metal $(BUILD)/q4-mlx.dylib $(BUILD)/q4-mlx-test $(BUILD)/q4-mlx-ggml.o
	rm -f $(BUILD)/gptoss.dylib $(GPT_METAL) $(BUILD)/gptoss-verify $(BUILD)/gpt-draft.o $(BUILD)/qscore.metal $(BUILD)/qscore.dylib $(BUILD)/qscore-metal-test
	rm -f $(BUILD)/chapel-c $(BUILD)/*.chpl.c cfllm cfllm.new $(BUILD)/bench-pages $(BUILD)/bench-hc-down $(BUILD)/bench-qgpu $(BUILD)/device.h $(BUILD)/embed-ptx $(BUILD)/cuda.o $(PTX) $(BUILD)/attention-test $(BUILD)/qindex-test $(BUILD)/qtopk-test $(BUILD)/qtoken-test $(BUILD)/qwen4-test $(BUILD)/qwen4-cuda-test $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test $(BUILD)/dflash-window-test $(BUILD)/safe-fixture $(BUILD)/json.o $(BUILD)/exuo.o $(BUILD)/exuo-test $(BUILD)/qwen4.o $(BUILD)/qwen4-scalar.o $(BUILD)/kernel-test \
		$(BUILD)/route.o $(BUILD)/toml.o $(BUILD)/bench-chapel $(BUILD)/stories.o $(BUILD)/story-test $(BUILD)/bench-stories \
		$(BUILD)/verify.o $(BUILD)/speculative-test $(BUILD)/effort-test $(BUILD)/bench $(BUILD)/bench-scalar

$(BUILD)/exuo.o: src/kernels/exuo.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/exuo-test: tests/exuo.c src/kernels/exuo.h $(EXUO)
	$(CF) $(LINK_FLAGS) --link -o $@ tests/exuo.c $(EXUO)

.PHONY: fetch-gguf check-gguf
fetch-gguf:
	./tools/fetch-stories.sh gguf

check-gguf: cfllm
	./cfllm inspect build/models/stories260K.gguf
	./cfllm run etc/stories.toml 'Once upon a time' >build/expected.txt
	./cfllm run build/models/stories260K.gguf 'Once upon a time' >build/gguf.txt
	cmp build/expected.txt build/gguf.txt

$(BUILD)/bench-pages: tests/bench-pages.c src/timing.c src/models/safetensors.c src/models/formats.c $(JSON)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: bench-pages
bench-pages: $(BUILD)/bench-pages
	./$<

$(BUILD)/safe-fixture: tests/safetensors.c $(CF) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $<

.PHONY: check-safe
check-safe: cfllm $(BUILD)/safe-fixture
	./$(BUILD)/safe-fixture
	./cfllm inspect build/models/stories260K.safetensors
	./cfllm -q run etc/stories.toml 'Once upon a time' >build/reference.txt
	./cfllm -q run build/models/stories260K.safetensors 'Once upon a time' >build/safe.txt
	cmp build/reference.txt build/safe.txt

# Standalone decoder tests also use the fused DeltaNet implementation.
$(BUILD)/qwen4-test $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test $(BUILD)/dflash-window-test \
$(BUILD)/qwen4-logits $(BUILD)/vocab-test $(BUILD)/q3decode-test $(BUILD)/q3grad-test: \
    $(GGAVX) $(GGARM) src/kernels/ggml.c src/kernels/ggdot.h

$(BUILD)/qwen4-test $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test $(BUILD)/dflash-window-test: src/speculative.h src/vocab.h $(VERIFY) $(SHORTLIST)
$(BUILD)/qwen4-test $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test $(BUILD)/dflash-window-test \
$(BUILD)/qwen4-logits $(BUILD)/attention-test $(BUILD)/vocab-test: src/models/qindex.h src/models/qtopk.h src/models/qwen4.h src/models/dflash.h

$(BUILD)/vocab-test: tests/vocab.c src/models/qwen4.c src/models/qwen4.h src/vocab.h src/speculative.h src/kernels/cuda/projection.h src/kernels/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN4) $(SHORTLIST) $(VERIFY)
	$(CF) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h src/models/qwen4.c,$^)

$(BUILD)/qwen4-test: $(CUDA) src/kernels/qwen4.c tests/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(JSON) $(QWEN4)
	$(CF) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

.PHONY: check-qwen4
check-qwen4: $(BUILD)/qtoken-test cfllm $(BUILD)/qwen4-test
	./$(BUILD)/qtoken-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target"
	./cfllm inspect etc/qwen4-exuo.toml
	./cfllm inspect etc/qwen4.toml
	./$(BUILD)/qwen4-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target/model-00006-of-00011.safetensors"

$(BUILD)/qtoken-test: tests/qtoken.c src/models/gguf.c src/models/qtoken.c src/models/qchat.c src/guide.c $(ROUTE) src/models/safetensors.c src/models/formats.c $(JSON)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: check-qwen4-inference
check-qwen4-inference: cfllm
	./tests/qwen4-http.sh

$(BUILD)/split4.ptx: src/kernels/cuda/split8.c src/kernels/cuda/projection.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DSPLIT_FOUR $(CUDA_ARGS) --gpu=cuda --gpu-kernel=split8 $< -o $@
$(BUILD)/split24.ptx: src/kernels/cuda/split8.c src/kernels/cuda/projection.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DSPLIT_PROMPT $(CUDA_ARGS) --gpu=cuda --gpu-kernel=split8 $< -o $@
$(BUILD)/bf16.ptx $(BUILD)/prefill.ptx $(BUILD)/split8.ptx: src/kernels/cuda/projection.h
$(BUILD)/prefill2.ptx $(BUILD)/prefill3.ptx $(BUILD)/prefill5.ptx $(BUILD)/prefill6.ptx $(BUILD)/prefill7.ptx $(BUILD)/prefill8.ptx: $(BUILD)/prefill%.ptx: src/kernels/cuda/prefill.c src/kernels/cuda/projection.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DPREFILL_ROWS=$* --gpu=cuda --gpu-kernel=prefill $< -o $@
$(BUILD)/storypair.ptx: src/kernels/cuda/stories.c src/kernels/cuda/scratch.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DSTORY_PAIR --gpu=cuda --gpu-kernel=stories $< -o $@
$(BUILD)/peaks.ptx: src/kernels/cuda/peaks.h
$(BUILD)/linearpeaks.ptx: src/kernels/cuda/peaks.c src/kernels/cuda/peaks.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DLINEAR_BATCH $(CUDA_ARGS) --gpu=cuda --gpu-kernel=peaks $< -o $@
$(BUILD)/draft.ptx: src/kernels/draft.h
$(BUILD)/draft.ptx $(BUILD)/draftnorm.ptx $(BUILD)/draftrope.ptx $(BUILD)/qrope.ptx $(BUILD)/hcres.ptx $(BUILD)/hctiled.ptx $(BUILD)/stories.ptx: src/kernels/cuda/scratch.h
$(BUILD)/hcfull.ptx: src/kernels/cuda/hcdown8.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DHC_FULL $(CUDA_ARGS) --gpu=cuda --gpu-kernel=hcdown8 $< -o $@
$(BUILD)/hcdown.ptx $(BUILD)/hcdown8.ptx $(BUILD)/hcfull.ptx: src/kernels/cuda/hcdown.h src/kernels/cuda/scratch.h
$(BUILD)/qscore16.ptx $(BUILD)/qscoretile.ptx: src/kernels/cuda/qscore.h
$(BUILD)/kvpart.ptx: src/kernels/cuda/kvattend.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DKV_PART $(CUDA_ARGS) --gpu=cuda --gpu-kernel=kvpart $< -o $@
$(BUILD)/wideattend.ptx $(BUILD)/attention.ptx $(BUILD)/attnmerge.ptx: src/kernels/cuda/attention.h
# Older CFabric checkouts can still build the portable expert kernels.
SM110 := $(shell grep -q cf_cuda_from_e4m3 $(dir $(CF))include/cf_cuda.h && echo yes)
PTX := $(addprefix $(BUILD)/,inkproj.ptx linear.ptx linearpeaks.ptx ffstage.ptx kvattend.ptx kvpart.ptx wideattend.ptx pack.ptx hctiled.ptx tiled.ptx qcopy.ptx qscore.ptx qscore16.ptx qscoretile.ptx swiglu.ptx peaks.ptx mtpbank.ptx draft.ptx draftconv.ptx draftnorm.ptx draftrope.ptx qrope.ptx attention.ptx attnmerge.ptx bf16.ptx prefill.ptx prefill2.ptx prefill3.ptx prefill5.ptx prefill6.ptx prefill7.ptx prefill8.ptx split4.ptx split8.ptx split24.ptx ple.ptx hcres.ptx hcdown.ptx hcdown8.ptx hcfull.ptx experts.ptx expertdown.ptx expertgroup.ptx groupdown.ptx $(if $(SM110),expertgroup110.ptx groupdown110.ptx) expertmix.ptx bdconv.ptx bdlocal.ptx bdmemory.ptx bdmerge.ptx deltaconv.ptx delta.ptx replay.ptx gate.ptx hcmix.ptx stories.ptx storypair.ptx \
       fsq4.ptx fsq5.ptx fsq6.ptx fq8.ptx fdual.ptx fglu.ptx fbq8.ptx fq4x4.ptx fq5x4.ptx fq6x4.ptx fconv.ptx fdelta.ptx fproject.ptx fbinary.ptx fquant.ptx fternary.ptx fnorm.ptx fvec.ptx froute.ptx frope.ptx fstore.ptx fattend.ptx fmla.ptx fmlapair.ptx fmerge.ptx \
       vlinear.ptx vpatch.ptx vattend.ptx vgrid.ptx vpost.ptx \
       ggq4.ptx ggq5.ptx ggq6.ptx g4mv4.ptx g4mv6.ptx g4energy.ptx g4draft.ptx g4pack.ptx g4mma4.ptx g4mma6.ptx g4long4.ptx g4long6.ptx g4call4.ptx g4call6.ptx g4norm.ptx g4rope.ptx g4attend.ptx geglu.ptx)
PTX += $(BUILD)/promptproj.ptx
$(BUILD)/promptproj.ptx: src/kernels/cuda/prefill.c src/kernels/cuda/projection.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DPREFILL_ROWS=8 -DPROMPT_PROJ $(CUDA_ARGS) --gpu=cuda --gpu-kernel=prefill $< -o $@
NV_PTX := $(addprefix $(BUILD)/,nvone.ptx nvrows.ptx $(if $(SM110),nvone110.ptx nvrows110.ptx))
NV_MMA_PTX := $(addprefix $(BUILD)/,nvmma.ptx nvpack.ptx bfmma.ptx $(if $(SM110),nvmma110.ptx))
ifneq ($(shell grep -E 'CF_CUDA_MMA_SLOTS ([3-9]|[1-9][0-9]+)$$' $(dir $(CF))include/cf_cuda.h),)
PTX += $(BUILD)/prompt16.ptx $(BUILD)/promptqkv.ptx
endif
ifneq ($(shell grep -E 'CF_CUDA_MMA_SLOTS ([6-9]|[1-9][0-9]+)$$' $(dir $(CF))include/cf_cuda.h),)
PTX += $(BUILD)/prompt32.ptx $(BUILD)/prompt40.ptx $(BUILD)/prompt48.ptx
endif
$(addprefix $(BUILD)/,prompt16.ptx prompt32.ptx prompt40.ptx prompt48.ptx): $(BUILD)/prompt%.ptx: src/kernels/cuda/promptqkv.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DPROMPT_ROWS=$* $(CUDA_ARGS) --gpu=cuda --gpu-kernel=promptqkv $< -o $@
PTX += $(NV_PTX) $(NV_MMA_PTX) $(BUILD)/rowgrad.ptx
$(BUILD)/rowgrad.ptx: src/kernels/cuda/rowgrad.c src/kernels/cuda/nvfp4.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(CUDA_ARGS) --gpu=cuda --gpu-kernel=rowgrad $< -o $@
$(BUILD)/nvpack.ptx: src/kernels/cuda/nvpack.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(CUDA_ARGS) --gpu=cuda --gpu-kernel=nvpack $< -o $@
$(BUILD)/nvmma.ptx $(BUILD)/nvmma110.ptx $(BUILD)/bfmma.ptx: src/kernels/cuda/nvmma.c src/kernels/cuda/nvfp4.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(if $(findstring 110.ptx,$@),-DNV_NATIVE --gpu-sm=110a) $(if $(findstring bfmma,$@),-DNV_BF16) $(CUDA_ARGS) --gpu=cuda --gpu-kernel=nvmma $< -o $@
$(BUILD)/linear.ptx $(NV_PTX): src/kernels/cuda/nvfp4.h
$(NV_PTX): src/kernels/cuda/nvfp4.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(if $(findstring nvone,$@),-DNV_SINGLE) $(if $(findstring 110.ptx,$@),-DNV_NATIVE --gpu-sm=110a) $(CUDA_ARGS) --gpu=cuda --gpu-kernel=nvfp4 src/kernels/cuda/nvfp4.c -o $@
DIFF_REDUCE_PTX := $(addprefix $(BUILD)/,diffqkv.ptx diffadd.ptx diffglu.ptx)
HALF_PAIRS := $(shell grep -q CF_CUDA_HAS_F16X2 $(dir $(CF))include/cf_cuda.h && echo yes)
GRID_YZ := $(shell grep -q CF_CUDA_HAS_GRID_YZ $(dir $(CF))include/cf_cuda.h && echo yes)
DIFF_PTX := $(DIFF_REDUCE_PTX) $(addprefix $(BUILD)/,diffpoint.ptx diffrope.ptx diffattend.ptx diffdual.ptx diffpick.ptx diffmma.ptx diffpack.ptx diffproject.ptx diffnorm.ptx $(if $(HALF_PAIRS),diffq4.ptx diffq4short.ptx) $(if $(GRID_YZ),diffinput.ptx))
PTX += $(DIFF_PTX)
$(BUILD)/diffdual.ptx: src/kernels/cuda/diffattend.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DDIFF_DUAL $(CUDA_ARGS) --gpu=cuda --gpu-kernel=diffattend $< -o $@
$(BUILD)/diffinput.ptx: src/kernels/cuda/nvpack.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DDIFF_INPUT $(CUDA_ARGS) --gpu=cuda --gpu-kernel=nvpack $< -o $@
$(BUILD)/diffq4.ptx $(BUILD)/diffq4short.ptx: src/kernels/cuda/diffproject.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DDIFF_Q4 $(if $(findstring short,$@),-DDIFF_SHORT) $(CUDA_ARGS) --gpu=cuda --gpu-kernel=diffproject $< -o $@
$(BUILD)/diffpack.ptx $(BUILD)/diffpoint.ptx: src/kernels/cuda/ggvalue.h src/kernels/ggml.h
$(BUILD)/diffnorm.ptx $(BUILD)/diffpick.ptx: src/kernels/cuda/scratch.h
$(BUILD)/diffmma.ptx: src/kernels/cuda/nvmma.c src/kernels/cuda/nvfp4.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DDIFF_Q4 $(CUDA_ARGS) --gpu=cuda --gpu-kernel=nvmma $< -o $@

ifneq ($(wildcard $(dir $(CF))include/cf_cuda_route.h),)
PTX += $(BUILD)/qroute.ptx
$(BUILD)/qroute.ptx: $(dir $(CF))include/cf_cuda_route.h
endif
$(BUILD)/fsq4.ptx $(BUILD)/fsq5.ptx $(BUILD)/fsq6.ptx: src/kernels/cuda/ggproject.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DGG_SLICED $(if $(filter %/fsq5.ptx,$@),-DGG_Q5) $(if $(filter %/fsq6.ptx,$@),-DGG_Q6) --gpu=cuda --gpu-kernel=ggproject $< -o $@

$(BUILD)/fq4x4.ptx $(BUILD)/fq5x4.ptx $(BUILD)/fq6x4.ptx: src/kernels/cuda/ggproject.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DGG_FOUR $(if $(filter %/fq5x4.ptx,$@),-DGG_Q5) $(if $(filter %/fq6x4.ptx,$@),-DGG_Q6) --gpu=cuda --gpu-kernel=ggproject $< -o $@

$(BUILD)/fmla.ptx: src/kernels/cuda/fattend.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DFLASH_MLA --gpu=cuda --gpu-kernel=fattend $< -o $@
$(BUILD)/fproject.ptx $(BUILD)/linear.ptx: src/kernels/ggml.h src/kernels/cuda/ggvalue.h
$(BUILD)/fnorm.ptx: src/kernels/cuda/scratch.h
$(BUILD)/cuda.o cfllm $(BUILD)/flashcuda-test: src/kernels/cuda/vision.inc
$(BUILD)/cuda.o cfllm: src/kernels/cuda/flash.inc src/kernels/fcuda.h src/models/fdecode.h src/models/flash.h
$(BUILD)/fdual.ptx: src/kernels/cuda/q4dot.h
$(BUILD)/fglu.ptx: src/kernels/cuda/fdual.c src/kernels/cuda/q4dot.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DFLASH_GLU --gpu=cuda --gpu-kernel=fdual $< -o $@
$(BUILD)/g4mv4.ptx $(BUILD)/g4mv6.ptx: src/kernels/cuda/g4mv.c src/kernels/cuda/q4dot.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(if $(filter %/g4mv6.ptx,$@),-DGG_Q6) --gpu=cuda --gpu-kernel=g4mv $< -o $@
$(BUILD)/g4mma4.ptx $(BUILD)/g4mma6.ptx $(BUILD)/g4long4.ptx $(BUILD)/g4long6.ptx $(BUILD)/g4call4.ptx $(BUILD)/g4call6.ptx: src/kernels/cuda/g4mma.c src/kernels/cuda/scratch.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(if $(filter %6.ptx,$@),-DGG_Q6) $(if $(filter g4long% g4call%,$(@F)),-DGG_LONG) $(if $(filter g4call%,$(@F)),-DGG_CALL) --gpu=cuda --gpu-kernel=g4mma $< -o $@
$(BUILD)/ggq4.ptx $(BUILD)/ggq5.ptx $(BUILD)/ggq6.ptx: src/kernels/cuda/ggproject.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(if $(filter %/ggq5.ptx,$@),-DGG_Q5) $(if $(filter %/ggq6.ptx,$@),-DGG_Q6) --gpu=cuda --gpu-kernel=ggproject $< -o $@
$(BUILD)/g4norm.ptx $(BUILD)/g4rope.ptx $(BUILD)/g4attend.ptx: src/kernels/cuda/scratch.h
$(BUILD)/g4draft.ptx: src/kernels/cuda/g4draft.chpl $(CF) | $(BUILD)
	$(CF) --gpu=cuda --gpu-auto-loop --gpu-kernel=g4draft $< -o $@
$(BUILD)/geglu.ptx: src/kernels/dense.chpl $(CF) | $(BUILD)
	$(CF) --gpu=cuda --gpu-auto-loop --gpu-kernel=cf_geglu $< -o $@
$(BUILD)/mtpbank.ptx: src/kernels/cuda/bf16.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DMTP_BANK --gpu=cuda --gpu-kernel=mtpbank $< -o $@
$(BUILD)/expertdown.ptx: src/kernels/cuda/experts.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DEXPERT_DOWN --gpu=cuda --gpu-kernel=experts $< -o $@
$(BUILD)/expertgroup.ptx: src/kernels/cuda/experts.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DEXPERT_GROUP $(CUDA_ARGS) --gpu=cuda --gpu-kernel=experts $< -o $@
$(BUILD)/groupdown.ptx: src/kernels/cuda/experts.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DEXPERT_GROUP -DEXPERT_DOWN --gpu=cuda --gpu-kernel=experts $< -o $@
$(BUILD)/expertgroup110.ptx $(BUILD)/groupdown110.ptx: src/kernels/cuda/experts.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DEXPERT_GROUP -DEXPERT_NATIVE $(if $(filter %/groupdown110.ptx,$@),-DEXPERT_DOWN) $(CUDA_ARGS) --gpu=cuda --gpu-sm=110a --gpu-kernel=experts $< -o $@
$(BUILD)/qcopy.ptx: src/kernels/cuda/qcopy.chpl $(CF) | $(BUILD)
	$(CF) $(CUDA_ARGS) --gpu=cuda --gpu-auto-loop --gpu-kernel=qcopy $< -o $@
$(BUILD)/tiled.ptx: src/kernels/cuda/tiled.chpl $(CF) | $(BUILD)
	$(CF) $(CUDA_ARGS) --gpu=cuda --gpu-auto-loop --gpu-tensor-cores=packed --gpu-kernel=tiled $< -o $@
$(DIFF_REDUCE_PTX): $(BUILD)/%.ptx: src/kernels/cuda/diffreduce.chpl $(CF) | $(BUILD)
	$(CF) $(CUDA_ARGS) --gpu=cuda --gpu-auto-loop --gpu-kernel=$* $< -o $@
$(BUILD)/qscore.ptx $(BUILD)/swiglu.ptx: $(BUILD)/%.ptx: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) --gpu=cuda --gpu-auto-loop --gpu-kernel=cf_$* $< -o $@
$(BUILD)/deltaconv.ptx $(BUILD)/delta.ptx $(BUILD)/replay.ptx: src/kernels/cuda/replay.h
$(BUILD)/%.ptx: src/kernels/cuda/%.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(CUDA_ARGS) --gpu=cuda --gpu-kernel=$* $< -o $@

# These grids use enqueue_values in cuda.c. Rebuild their PTX on ABI changes.
VALUE_PTX := $(BUILD)/promptproj.ptx $(addprefix $(BUILD)/,prompt16.ptx promptqkv.ptx prompt32.ptx prompt40.ptx prompt48.ptx) $(DIFF_PTX) $(BUILD)/rowgrad.ptx $(NV_PTX) $(NV_MMA_PTX) $(addprefix $(BUILD)/,qroute.ptx linear.ptx linearpeaks.ptx ffstage.ptx kvattend.ptx kvpart.ptx wideattend.ptx hctiled.ptx tiled.ptx qcopy.ptx split4.ptx split8.ptx split24.ptx hcres.ptx hcdown.ptx hcdown8.ptx hcfull.ptx hcmix.ptx deltaconv.ptx expertgroup.ptx expertgroup110.ptx)
CUDA_ARGS = $(if $(filter $@,$(VALUE_PTX)),--gpu-inline-args)
$(VALUE_PTX): Makefile

$(BUILD)/embed-ptx: tools/embed-ptx.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include $(LINK_FLAGS) --link -o $@ $<

$(BUILD)/device.h: $(BUILD)/embed-ptx $(PTX)
	$< $(PTX) > $@.new && mv $@.new $@

$(BUILD)/cuda.o: src/kernels/cuda.c $(G4_CUDA_HEADERS) src/kernels/draft.h src/kernels/cuda.h src/kernels/cuda/replay.h $(BUILD)/device.h $(CF)
	$(CF) --grow-buffers -I$(BUILD) -c -o $@ $<

# Only explicit tuning targets execute candidate kernels. Keep the default
# executable and the ordinary device object independent of local profiles.
TILE_REPEATS ?= 8
.PHONY: tune-qwen4 check-qwen4-tuned refresh-tile-profile
tune-qwen4: $(BUILD)/cfllm-tuned

$(BUILD)/qwen4-tuned.h: refresh-tile-profile tools/tune-qwen4.sh tools/tune-mixer.c $(BUILD)/device.h
	sh tools/tune-qwen4.sh "$(CF)" "$(BUILD)" "$(TILE_REPEATS)"

$(BUILD)/cuda-tuned.o: src/kernels/cuda.c $(G4_CUDA_HEADERS) src/kernels/draft.h src/kernels/cuda.h src/kernels/cuda/replay.h $(BUILD)/device.h $(BUILD)/qwen4-tuned.h $(CF)
	$(CF) --grow-buffers -DCFLLM_TUNED -I$(BUILD) -c -o $@ $<

$(BUILD)/cfllm-tuned: $(SERVER) $(HIP_HEADERS) $(filter-out $(CUDA),$(OBJECTS)) $(BUILD)/cuda-tuned.o
	$(CF) -I$(BUILD) -I$(CFPKG) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@.new $(SERVER) $(filter-out %.h $(CUDA),$(OBJECTS)) $(BUILD)/cuda-tuned.o
	mv $@.new $@

$(BUILD)/qwen4-tuned-test: tests/qwen4-cuda.c src/kernels/qwen4.c $(BUILD)/cuda-tuned.o $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

check-qwen4-tuned: $(BUILD)/qwen4-tuned-test
	$<

$(BUILD)/qwen4-logits: tests/qwen4-logits.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(BUILD)/cuda-tuned.o $(JSON) $(QWEN4) $(VERIFY) $(SHORTLIST)
	$(CF) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

QWEN4_TARGET ?= $(HOME)/.cache/vllmqwen/qwen4-exuo/target
.PHONY: check-qwen4-tuned-model
check-qwen4-tuned-model: $(BUILD)/qwen4-logits
	@set -e; ref=$$(mktemp "$(BUILD)/qwen4-logits.XXXXXX"); trap 'rm -f "$$ref"' EXIT; \
	unset CFLLM_DISABLE_TILE_PROFILE CFLLM_CUDA_ROUTE; \
	CFLLM_DISABLE_TILE_PROFILE=1 $< "$(QWEN4_TARGET)" --save "$$ref"; \
	$< "$(QWEN4_TARGET)" --exact "$$ref"; \
	CFLLM_CUDA_ROUTE=1 $< "$(QWEN4_TARGET)" --report "$$ref"

.PHONY: check-qwen4-router
check-qwen4-router: $(BUILD)/qwen4-cuda-test
	CFLLM_CUDA_ROUTE=1 $< --router

$(BUILD)/qwen4-cuda-test $(BUILD)/qwen4-tuned-test: src/models/qroute.h

.PHONY: check-qwen4-cuda
check-qwen4-cuda: $(BUILD)/qwen4-cuda-test $(BUILD)/attention-test
	./$(BUILD)/attention-test
	./$<

$(BUILD)/qwen4-cuda-test: tests/qwen4-cuda.c src/kernels/qwen4.c $(CUDA) $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/qwen4-prefill-test: tests/qwen4-prefill.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN4)
	$(CF) -DCFLLM_TEST -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

.PHONY: check-qwen4-prefill
check-qwen4-prefill: $(BUILD)/qwen4-prefill-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" --cuda

$(BUILD)/qindex-test: tests/qindex.c src/models/qindex.h src/models/qtopk.h src/models/qwen4.h $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $< $(QWEN4)

$(BUILD)/qtopk-test: tests/qtopk.c src/models/qroute.h src/models/qtopk.h $(CF) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $<

$(BUILD)/qwen4-verify-test: tests/qwen4-verify.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN4)
	$(CF) -DCFLLM_TEST -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

$(BUILD)/dflash-window-test: tests/dflash-window.c src/kernels/exuo.h src/models/dflash.h $(EXUO) src/models/dflash.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN4)
	$(CF) -DCFLLM_TEST -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

.PHONY: check-dflash-window
check-dflash-window: $(BUILD)/dflash-window-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" "$(HOME)/.cache/vllmqwen/qwen4-exuo/draft"

.PHONY: check-qwen4-verify
check-qwen4-verify: $(BUILD)/qwen4-verify-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target"

.PHONY: check-qwen4-tiles
check-qwen4-tiles: $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test
	./$(BUILD)/qwen4-prefill-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" --cuda --tensor-cores
	./$(BUILD)/qwen4-verify-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" --tensor-cores

.PHONY: check-qwen4-mtp
check-qwen4-mtp: $(BUILD)/qwen4-verify-test cfllm
	./$< "$$(sed -n 's/^target = "\(.*\)"$$/\1/p' etc/qwen4.toml | sed "s|^~/|$$HOME/|")" --mtp
	./tests/mtp.sh --cuda

.PHONY: bench-qgpu
bench-qgpu: $(BUILD)/bench-qgpu
	./$<

$(BUILD)/bench-qgpu: tests/bench-qgpu.c $(CUDA)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: bench-hc
bench-hc: $(BUILD)/bench-hc
	./$<

$(BUILD)/bench-hc: tests/bench-hc.c $(CUDA) $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: bench-hc-down
bench-hc-down: $(BUILD)/bench-hc-down
	./$<

$(BUILD)/bench-hc-down: tests/bench-hc-down.c $(CUDA)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: bench-attention
$(BUILD)/attention-test: tests/qattention.c src/timing.c $(JSON) $(CUDA) $(QWEN4)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

bench-attention: $(BUILD)/attention-test
	./$< --bench
run:
	./cfllm --dflash  -p 9999 --cuda etc/qwen4-exuo.toml

$(FLASH_METAL_SHADERS): $(BUILD)/flash-%.metal: src/kernels/flash_delta.chpl $(CF) | $(BUILD)
	$(CF) --gpu=metal --gpu-auto-loop --gpu-kernel=flash_$* $< -o $@.new && mv $@.new $@

$(BUILD)/flash-metal.dylib: src/kernels/flash-metal.m src/kernels/g4-metal.inc src/kernels/g4-draft.inc src/models/g4assistant.h src/kernels/g4-metal.h src/models/gemma4.h src/kernels/flash-metal.h src/models/flash.h src/models/gguf.h src/kernels/ggml.h src/kernels/linear.h | $(FLASH_METAL_SHADERS)
	xcrun clang -dynamiclib -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $<

$(BUILD)/qscore.metal: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) --gpu=metal --gpu-auto-loop --gpu-kernel=cf_qscore $< -o $@.new && mv $@.new $@

$(BUILD)/qscore.dylib: src/kernels/qscore-metal.m src/kernels/qscore-metal.h | $(BUILD)
	xcrun clang -dynamiclib -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $<

$(BUILD)/qscore-metal-test: tests/qscore-metal.c src/kernels/qscore-metal.h src/kernels/qwen4.h src/models/qindex.h src/models/qtopk.h $(QWEN4)
	$(CF) $(LINK_FLAGS) --link -o $@ $< $(QWEN4)

.PHONY: check-qscore-metal
check-qscore-metal: $(BUILD)/qscore-metal-test $(BUILD)/qscore.dylib $(BUILD)/qscore.metal
	./$<

$(BUILD)/gpt-draft.o: src/kernels/gpt_draft.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/gptoss-verify $(BUILD)/profile-decode $(BUILD)/profile-waits $(BUILD)/profile-tiles: $(BUILD)/%: tests/%.m src/models/gptoss-metal.m src/kernels/gptoss-metal.h src/models/gptoss.h $(BUILD)/gpt-draft.o src/models/gguf.c src/models/formats.c src/models/formats.h | $(BUILD)
	xcrun clang -I$(LSP) -O3 -DCFLLM_METAL_TEST -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(filter %.c %.o,$^)

.PHONY: profile-decode profile-waits profile-tiles
profile-decode profile-waits profile-tiles: %: $(BUILD)/%
	./$< build/models/gpt-oss-20b.gguf $(if $(filter profile-decode,$@),$(VOCAB))

.PHONY: check-gpt-oss-verify
check-gpt-oss-verify: $(BUILD)/gptoss-verify
	./$< build/models/gpt-oss-20b.gguf

.PHONY: inspect-chapel
inspect-chapel: cfllm $(BUILD)/gptoss.dylib $(BUILD)/qscore.ptx $(BUILD)/qscore.metal
	sh tools/inspect-chapel.sh "$(CF)" "$(BUILD)"

.PHONY: check-chapel-reference check-chapel-tune
check-chapel-tune: $(CF) | $(BUILD)
	sh tests/chapel-tune.sh $(CF) $(BUILD)

check-chapel-reference: $(BUILD)/chpl/libreference.a
	sed 's/cf_/fabric_/g' src/kernels/dense.chpl >$(BUILD)/chpl/dense.chpl
	$(CF) -c $(BUILD)/chpl/dense.chpl -o $(BUILD)/chpl/dense.o
	sed -e 's/gpt_draft/cf_draft/g' -e 's/draft_width/fabric_draft_width/g' -e 's/gpt_winner/fabric_winner/g' src/kernels/gpt_draft.chpl >$(BUILD)/chpl/draft.chpl
	$(CF) -c $(BUILD)/chpl/draft.chpl -o $(BUILD)/chpl/draft.o
	sed 's/cf_/fabric_/g' src/kernels/verify.chpl >$(BUILD)/chpl/verify.chpl
	$(CF) -c $(BUILD)/chpl/verify.chpl -o $(BUILD)/chpl/verify.o
	sed 's/cf_vocab_pages/fabric_vocab_pages/g' src/kernels/shortlist.chpl >$(BUILD)/chpl/shortlist.chpl
	$(CF) -c $(BUILD)/chpl/shortlist.chpl -o $(BUILD)/chpl/shortlist.o
	sed 's/gpt_head/cf_head/g' src/kernels/gpt_head.chpl >$(BUILD)/chpl/head.chpl
	$(CF) -Msrc/kernels -c $(BUILD)/chpl/head.chpl -o $(BUILD)/chpl/head.o
	sed 's/gpt_batch/cf_batch/g' src/kernels/gpt_batch.chpl >$(BUILD)/chpl/batch.chpl
	$(CF) -Msrc/kernels -c $(BUILD)/chpl/batch.chpl -o $(BUILD)/chpl/batch.o
	$(MAKE) -f tests/chapel-reference.mk check-reference

$(BUILD)/chpl/libreference.a: src/kernels/dense.chpl src/kernels/gpt_draft.chpl src/kernels/gpt_head.chpl src/kernels/gpt_batch.chpl src/kernels/verify.chpl src/kernels/shortlist.chpl $(GPT_WEIGHTS) tests/chapel-bf16.h | $(BUILD)
	mkdir -p $(BUILD)/chpl
	chpl --fast --library --library-makefile --library-dir $(BUILD)/chpl -o reference $^

# Optional standalone background worker. The server has no Core ML dependency.
$(BUILD)/ane-project: tools/ane-project.m | $(BUILD)
	xcrun clang -O3 -fobjc-arc -framework Foundation -framework CoreML -o $@ $<

.PHONY: hip check-hip bench-hip check-hip-wave
hip: cfllm

$(BUILD)/gfx1030.hsaco: src/kernels/gpt_batch.chpl $(GPT_WEIGHTS) $(CF) | $(BUILD)
	$(CF) --gpu=gfx1030 --gpu-auto-loop --gpu-kernel=gpt_batch $< -o $@.new && mv $@.new $@

$(BUILD)/embed-hsaco: tools/embed-hsaco.c $(CF) | $(BUILD)
	$(CF) --link -o $@ $<

HIPCC ?= hipcc
HIP_ARCH ?= gfx1030
.PHONY: hip-plugin
hip-plugin: cfllm $(BUILD)/project-$(HIP_ARCH).so
	ln -sfn project-$(HIP_ARCH).so $(BUILD)/project.so
ifneq ($(shell command -v $(HIPCC)),)
hip: hip-plugin
endif

$(BUILD)/project-$(HIP_ARCH).so: src/kernels/project.hip src/kernels/q4-hip.inc src/kernels/q4-wave.h src/kernels/q4-backend.h src/kernels/hip-cache.h src/kernels/hip-group.h src/kernels/hip.h src/kernels/cuda.h $(BUILD)/batch.hip.inc \
    src/models/formats.h src/kernels/linear.h src/kernels/hip-wave.h src/kernels/ggml.h src/kernels/cuda/ggvalue.h src/kernels/cuda/linear.c src/kernels/cuda/ffstage.c src/kernels/cuda/wideattend.c src/kernels/cuda/attention.h src/kernels/cuda/kvattend.c src/kernels/cuda/peaks.c src/kernels/cuda/peaks.h src/kernels/cuda/ggproject.c src/kernels/cuda/stories.c
	$(HIPCC) -O3 -std=c++17 --offload-arch=$(HIP_ARCH) -I$(BUILD) -fPIC -shared -o $@ $<

$(BUILD)/gfx1030.h: $(BUILD)/embed-hsaco $(BUILD)/gfx1030.hsaco
	$< $(BUILD)/gfx1030.hsaco > $@.new && mv $@.new $@

$(BUILD)/hip-test: tests/hip-project.c tests/ink-indexed.h src/kernels/hip.c src/models/ink-pack.c src/models/inkling.h $(HIP_HEADERS)
	$(CF) -I$(BUILD) --link -o $@ $(filter %.c,$^)

check-hip: $(BUILD)/hip-test
	./$<

bench-hip: $(BUILD)/hip-test
	./$< bench

.PHONY: check-hip-available
check-hip-available: $(BUILD)/hip-wave $(BUILD)/hip-cache
	./$< || { test $$? = 77 && echo "Skipping gfx1030 wave simulation"; }
	./$(BUILD)/hip-cache

check-hip-wave: $(BUILD)/hip-wave $(BUILD)/hip-cache check-q4-wave
	./$<
	./$(BUILD)/hip-cache

$(BUILD)/hip-wave: tests/hip-wave.c tests/hip-project.c tests/ink-indexed.h src/kernels/hip.c src/models/ink-pack.c src/models/inkling.h $(HIP_HEADERS)
	$(CF) -I$(BUILD) --link -o $@ tests/hip-wave.c tests/hip-project.c src/models/ink-pack.c

$(BUILD)/hip-cache: tests/hip-cache.c src/kernels/hip-cache.h $(CF) | $(BUILD)
	$(CF) --link -o $@ $<

$(BUILD)/batch.hip.inc: src/kernels/gpt_batch.chpl $(GPT_WEIGHTS) $(CF) | $(BUILD)
	$(CF) --gpu=hip --gpu-auto-loop --gpu-kernel=gpt_batch $< -o $@.new && mv $@.new $@

# Standalone Clang with the AMDGPU target, no ROCm SDK needed.
HIP_CLANG ?= clang++
HIP_OBJDUMP ?= llvm-objdump
.PHONY: inspect-gfx1030
inspect-gfx1030: $(BUILD)/batch.hip.inc $(BUILD)/gfx1030.hsaco
	$(HIP_OBJDUMP) -d $(BUILD)/gfx1030.hsaco > $(BUILD)/gfx1030-native.s
	$(HIP_CLANG) -O3 -std=c++17 -x hip -nogpuinc -nogpulib --offload-arch=gfx1030 --cuda-device-only \
		-I$(BUILD) -Isrc/kernels -S tests/hip-isa.hip -o $(BUILD)/gfx1030.s
	grep -E '[.](name|private_segment_fixed_size|vgpr_count|wavefront_size):' $(BUILD)/gfx1030.s
	awk '/^decode:/{d=1} /^prefill:/{d=0} d && /global_load/{n++; if(n>peak) peak=n} /vmcnt\(/{n=0} END{print "Peak decode global loads between waits:",peak+0}' $(BUILD)/gfx1030.s

check: check-ink
.PHONY: check-ink
check-ink: $(BUILD)/ink-pack $(BUILD)/ink-cuda-sim
	./$(BUILD)/ink-pack
	./$(BUILD)/ink-cuda-sim

$(BUILD)/ink-pack: tests/ink-pack.c src/models/ink-pack.c src/models/inkling.h $(CF) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ tests/ink-pack.c src/models/ink-pack.c

$(BUILD)/ink-token: tests/ink-token.c src/models/qtoken.c $(FORMATS) $(JSON) | $(BUILD)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

INK_MODEL ?= build/models/Inkling-2-Mini-SQ-15-abliterated.strata
INK_DEVICE ?= --hip
.PHONY: check-inkling
check-inkling: cfllm $(BUILD)/ink-token $(BUILD)/ink-pack
	./$(BUILD)/ink-pack "$(INK_MODEL)"
	./$(BUILD)/ink-token "$(dir $(INK_MODEL))strata-tokenizer"
	python3 tests/inkling.py $(INK_DEVICE) "$(INK_MODEL)"

# Slow end-to-end execution of the embedded GPU instructions without HIP.
$(BUILD)/ink-wave: $(SERVER) tests/hip-wave.c $(HIP_HEADERS) $(OBJECTS) src/models/inkling.h src/models/ink-layout.h
	$(CF) -I$(BUILD) -I$(CFPKG) -I$(LSP) -Du_int32_t=uint32_t -DINK_WAVE $(LINK_FLAGS) $(MIXED_LINK) -o $@.new $(filter-out src/kernels/hip.c,$(SERVER)) tests/hip-wave.c $(filter-out %.h,$(OBJECTS))
	mv $@.new $@

.PHONY: check-ink-wave
check-ink-wave: cfllm $(BUILD)/ink-wave
	./cfllm inkling --cpu --raw -n 1 "$(INK_MODEL)" Hello >$(BUILD)/ink-cpu.txt
	./$(BUILD)/ink-wave inkling --raw -n 1 "$(INK_MODEL)" Hello >$(BUILD)/ink-gfx1030.txt
	cmp $(BUILD)/ink-cpu.txt $(BUILD)/ink-gfx1030.txt

INK_CHECK := tests/ink-cuda-project.c tests/ink-indexed.h src/models/ink-pack.c src/models/inkling.h
INK_SIM := tests/ink-cuda.c src/kernels/cuda.c src/kernels/cuda.h src/kernels/cuda/inkproj.c $(BUILD)/device.h
$(BUILD)/ink-cuda-sim: $(INK_CHECK) $(INK_SIM)
	$(CF) -I$(BUILD) -I$(dir $(CF))include -DSIMULATE_CUDA --grow-buffers --link -o $@ tests/ink-cuda-project.c src/models/ink-pack.c
$(BUILD)/ink-cuda-test: $(INK_CHECK) $(CUDA)
	$(CF) -I$(BUILD) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)
.PHONY: check-ink-cuda
check-ink-cuda: $(BUILD)/ink-cuda-test
	./$<

# Execute the CUDA kernel source on CPU through the production model path.
$(BUILD)/ink-cuda-host: $(SERVER) $(INK_SIM) $(HIP_HEADERS) $(OBJECTS) src/models/inkling.h src/models/ink-layout.h
	$(CF) -I$(BUILD) -I$(CFPKG) -I$(LSP) -I$(dir $(CF))include -Du_int32_t=uint32_t $(LINK_FLAGS) $(MIXED_LINK) -o $@.new $(SERVER) tests/ink-cuda.c $(filter-out $(CUDA) %.h,$(OBJECTS))
	mv $@.new $@

.PHONY: check-ink-cuda-host
check-ink-cuda-host: cfllm $(BUILD)/ink-cuda-host
	./cfllm inkling --cpu --raw -n 1 "$(INK_MODEL)" Hello >$(BUILD)/ink-cpu.txt
	./$(BUILD)/ink-cuda-host inkling --cuda --raw -n 1 "$(INK_MODEL)" Hello >$(BUILD)/ink-cuda.txt
	cmp $(BUILD)/ink-cpu.txt $(BUILD)/ink-cuda.txt

$(BUILD)/q3decode-test: tests/q3decode.c src/train/head.c src/train/head.h src/models/q3ops.h src/models/q3decode.c src/models/qwen3.c src/models/qwen3.h src/models/qwen4.c src/models/qwen4.h src/kernels/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN3_OPS) $(QWEN4) $(SHORTLIST) $(VERIFY) $(LORA) src/train/lora.h
	$(CF) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h src/models/q3decode.c,$^)

.PHONY: check-qwen3
check-qwen3: cfllm $(BUILD)/q3decode-test
	./tests/qwen3-load.sh "$(QWEN3_DIR)"
	./tests/prepare.sh "$(QWEN3_DIR)"
	./$(BUILD)/q3decode-test "$(QWEN3_DIR)"
	./tests/q3run.sh "$(QWEN3_DIR)"

.PHONY: check-qwen3-tune
check-qwen3-tune: cfllm
	./tests/q3tune.sh "$(QWEN3_DIR)"

$(BUILD)/g4cuda-test: tests/g4cuda.c $(BUILD)/device.h src/kernels/cuda.c src/kernels/cuda.h $(G4_CUDA_HEADERS) src/kernels/dense.h src/kernels/ggml.c $(DENSE)
	$(CF) --grow-buffers -I$(BUILD) --link -o $@ $< src/kernels/ggml.c $(DENSE)

$(BUILD)/flashcuda-test: tests/flashcuda.c $(BUILD)/device.h src/kernels/cuda.c src/kernels/cuda/flash.inc src/kernels/fcuda.h src/kernels/ggml.c src/kernels/ggml.h
	$(CF) --grow-buffers -I$(BUILD) --link -o $@ $< src/kernels/ggml.c

$(BUILD)/ggattention-test: tests/ggattention.c src/kernels/ggdot.h src/kernels/ggml.c src/kernels/ggml.h $(GGAVX) $(GGARM) | $(BUILD)
	$(CF) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

$(BUILD)/ggemm-test: tests/ggemm.c src/kernels/ggdot.c src/kernels/ggdot.h src/kernels/ggml.c src/kernels/ggml.h src/kernels/requant.c $(GGAVX) $(GGARM)
	$(CF) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

$(BUILD)/flash-token-test: tests/flash-token.c src/models/flash.c src/models/ftoken.c src/models/gguf.c src/models/formats.c src/kernels/ggml.c src/models/flash.h src/models/ftoken.h src/models/bpe.h | $(BUILD)
	$(CF) --grow-buffers --link -o $@ $(filter %.c,$^)

$(BUILD)/flash-parity-test: tests/flash-parity.c src/models/flash.c src/models/fdecode.c src/models/gguf.c src/kernels/ggml.c src/kernels/ggdot.c src/kernels/ggdot.h $(GGAVX) $(GGARM) src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(JSON) $(QWEN4) $(DENSE) $(SHORTLIST) $(VERIFY) src/models/flash.h src/models/fdecode.h src/kernels/fcuda.h $(BUILD)/device.h src/kernels/cuda.c src/kernels/cuda/flash.inc src/kernels/cuda/vision.inc
	$(CF) -I$(LSP) -I$(BUILD) -DFLASH_OBSERVE --grow-buffers $(MIXED_LINK) -o $@ $(filter-out %.h %.inc src/kernels/cuda.c,$^)

$(BUILD)/flash-parity-test: src/kernels/flash-metal.h
.PHONY: check-flash-metal
check-flash-metal: $(BUILD)/flash-parity-test $(BUILD)/flash-metal.dylib
	./$< --metal "$(if $(MODEL),$(MODEL),build/models/tev1.gguf)"

.PHONY: check-flash-cpu
check: check-flash-cpu
check-flash-cpu: $(BUILD)/flash-parity-test
	./$< --cpu --fused

.PHONY: check-lowbit-real
check-lowbit-real: cfllm $(BUILD)/flash-token-test $(BUILD)/flash-parity-test
	sh tests/lowbit-real.sh

.PHONY: check-flash-real
check-flash-real: cfllm $(BUILD)/flash-token-test $(BUILD)/flash-parity-test
	./$(BUILD)/flash-parity-test "$(FLASH_GGUF)"
	./$(BUILD)/flash-token-test "$(FLASH_GGUF)"
	sh tests/flash-real.sh

.PHONY: check-flash-cuda
check-flash-cuda: $(BUILD)/flashcuda-test $(BUILD)/flash-parity-test
	./$<
	./$(BUILD)/flash-parity-test --fused

.PHONY: check-gemma4-cuda
check-gemma4-cuda: $(BUILD)/g4cuda-test
	./$<

$(BUILD)/gemma4-test: tests/gemma4.c $(GEMMA4_SRC) $(GEMMA4_HEADERS) src/models/gguf.c src/models/formats.c | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

$(BUILD)/g4chat-test: tests/g4chat.c src/models/g4chat.c src/models/g4chat.h src/guide.c src/guide.h $(JSON) $(GEMMA4_SRC) $(GEMMA4_HEADERS) src/models/gguf.c src/models/formats.c | $(BUILD)
	$(CF) -I$(LSP) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: check-gemma4-chat
check-gemma4-chat: $(BUILD)/g4chat-test
	./$< "$(GEMMA4)"

.PHONY: check-gemma4-metal
check-gemma4-metal: cfllm $(BUILD)/flash-metal.dylib
	python3 tests/gemma4-server.py --metal

.PHONY: check-gemma4-load
check-gemma4-load: $(BUILD)/gemma4-test
	./$< "$(GEMMA4)"

$(BUILD)/q3grad-test: tests/q3grad.c src/models/q3ops.h src/models/q3decode.c src/models/qwen3.c src/models/qwen3.h src/models/qwen4.c src/models/qwen4.h src/kernels/qwen4.c src/models/safetensors.c src/models/formats.c $(CUDA) $(JSON) $(QWEN3_OPS) $(QWEN4) $(SHORTLIST) $(VERIFY) $(LORA) src/train/lora.h
	$(CF) -I$(LSP) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

.PHONY: check-qwen3-grad
check-qwen3-grad: $(BUILD)/q3grad-test
	./$(BUILD)/q3grad-test "$(QWEN3_DIR)"

.PHONY: check-qwen3-lora
check-qwen3-lora: cfllm
	./tests/q3lora.sh "$(QWEN3_DIR)"

# Run the same independent projection checks on both GPU backends.
$(BUILD)/linear-test: tests/linear.c src/kernels/linear.c src/kernels/linear.h src/kernels/ggml.c src/kernels/ggml.h src/config.h $(CUDA)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h src/kernels/linear.c,$^)

.PHONY: check-linear-cuda check-linear-hip
check-linear-cuda: $(BUILD)/linear-test
	./$< --cuda
check-linear-hip: $(BUILD)/linear-test hip-plugin
	CFLLM_HIP_LIBRARY="$(abspath $(BUILD)/project.so)" ./$< --hip

.PHONY: check-gpt-oss-cuda check-gpt-oss-hip
check-gpt-oss-cuda: cfllm
	python3 tests/gpt-gpu.py --cuda
check-gpt-oss-hip: hip
	python3 tests/gpt-gpu.py --hip

.PHONY: check-stories-hip check-profiles-cuda check-profiles-hip
check-stories-hip: hip
	./tests/local-http.sh --hip
	./tests/tune.sh --hip

check-profiles-cuda: cfllm
	./tests/gpu-profiles.sh --cuda

check-profiles-hip: hip
	./tests/gpu-profiles.sh --hip

.PHONY: check-tools-cuda check-tools-hip
check-tools-cuda: cfllm
	python3 tests/gpu-tools.py --cuda $(MODELS)
check-tools-hip: hip
	python3 tests/gpu-tools.py --hip $(MODELS)

$(BUILD)/g4learn-test: tests/g4learn.c src/train/g4learn.c src/train/g4learn.h src/train/continuation.h src/train/continuation.c src/models/g4snapshot.c src/models/g4snapshot.h $(GEMMA4_HEADERS) $(CFPKG)/sha256.c $(CFPKG)/sha256.h | $(BUILD)
	$(CF) -I$(CFPKG) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: check-g4learn
check: check-g4learn
check-g4learn: $(BUILD)/g4learn-test
	@tmp=$$(mktemp -d) || exit 1; trap 'rm -rf "$$tmp"' EXIT; ./$< "$$tmp/replay"

$(BUILD)/g4fit-test: tests/g4fit.c src/train/g4fit.c src/train/g4fit.h src/train/g4learn.h src/train/continuation.h $(GEMMA4_HEADERS) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h,$^)

.PHONY: check-g4fit
check: check-g4fit
check-g4fit: $(BUILD)/g4fit-test
	./$<

$(BUILD)/g4adapt-test: tests/g4adapt.c src/train/g4adapt.c src/train/g4adapt.h $(G4_CUDA_HEADERS) $(QWEN4) | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter-out %.h %.inc,$^)

.PHONY: check-g4adapt
check: check-g4adapt
check-g4adapt: $(BUILD)/g4adapt-test
	./$<

# Install the CLI and its documentation.
#   sudo make install                  # /usr/local
#   make install PREFIX=$HOME/.local   # per-user
#   make symstall                      # links into ~/.local (cfabric style)
#   make symstall PREFIX=/opt/cfllm    # links into an explicit prefix
# Runtime helpers (the HIP plugin in build/project.so and the Python tools used
# by `router` and `inkling`) are located relative to the binary, so `symstall`
# keeps them working while an `install` copy only ships the executable.
ifdef PREFIX
SYMPREFIX := $(PREFIX)
else
PREFIX := /usr/local
SYMPREFIX := $(HOME)/.local
endif
DESTDIR ?=
INSTALL ?= install
BINDIR := $(DESTDIR)$(PREFIX)/bin
DOCDIR := $(DESTDIR)$(PREFIX)/share/doc/cfllm
SYMBIN := $(DESTDIR)$(SYMPREFIX)/bin
SYMDOC := $(DESTDIR)$(SYMPREFIX)/share/doc/cfllm
DOCS := $(wildcard doc/*.md)

.PHONY: install uninstall symstall unsymstall
install: cfllm
	$(INSTALL) -d $(BINDIR) $(DOCDIR)/doc
	$(INSTALL) -m 755 cfllm $(BINDIR)/cfllm
	$(INSTALL) -m 644 README.md $(DOCDIR)/README.md
	$(INSTALL) -m 644 $(DOCS) $(DOCDIR)/doc/

uninstall:
	rm -f $(BINDIR)/cfllm $(DOCDIR)/README.md
	rm -rf $(DOCDIR)

symstall: cfllm
	$(INSTALL) -d $(SYMBIN) $(SYMDOC)/doc
	rm -f $(SYMBIN)/cfllm $(SYMDOC)/README.md
	ln -fs $(CURDIR)/cfllm $(SYMBIN)/cfllm
	ln -fs $(CURDIR)/README.md $(SYMDOC)/README.md
	for f in $(DOCS) ; do ln -fs "$(CURDIR)/$$f" "$(SYMDOC)/$$f" ; done

unsymstall:
	rm -f $(SYMBIN)/cfllm $(SYMDOC)/README.md
	for f in $(DOCS) ; do rm -f "$(SYMDOC)/$$f" ; done
	-rmdir $(SYMDOC)/doc $(SYMDOC) 2>/dev/null

.PHONY: check-q4gguf
check-q4gguf: $(BUILD)/q4gguf-test
	./$(BUILD)/q4gguf-test

$(BUILD)/q4gguf-test: tests/q4gguf.c src/kernels/ggml.c src/kernels/ggdot.c src/kernels/ggml.h src/kernels/ggdot.h $(GGAVX) $(GGARM) src/kernels/qwen4.h $(QWEN4) | $(BUILD)
	$(CF) $(LINK_FLAGS) $(MIXED_LINK) -o $@ $(filter-out %.h,$^)

# Optional MLX C++ backend. A local wheel installation needs no Python at runtime.
MLX_ROOT ?= $(abspath $(BUILD)/mlx/mlx)
MLX_FLAGS = -std=c++20 -O3 -DNDEBUG -I$(MLX_ROOT)/include -L$(MLX_ROOT)/lib -Wl,-rpath,@loader_path/mlx/mlx/lib -Wl,-rpath,$(MLX_ROOT)/lib -lmlx
.PHONY: mlx
mlx: cfllm $(BUILD)/q4-mlx.dylib $(BUILD)/qscore.dylib $(BUILD)/qscore.metal

$(BUILD)/mlx-%.inc: src/kernels/mlx_%.chpl $(CF) | $(BUILD)
	$(CF) --gpu=metal --gpu-auto-loop --gpu-kernel=mlx_$* $< -o $(BUILD)/mlx-$*.metal
	{ echo 'R"MSL('; cat $(BUILD)/mlx-$*.metal; echo ')MSL"'; } > $@.new && mv $@.new $@

$(BUILD)/q4-mlx.dylib: src/kernels/q4-mlx.cpp $(BUILD)/mlx-gate.inc $(BUILD)/mlx-swiglu.inc src/kernels/cuda/attention.h src/kernels/q4-backend.h src/kernels/q4-mlx.h src/kernels/ggml.h | $(BUILD)
	@test -f "$(MLX_ROOT)/include/mlx/fast.h" || { echo 'Install MLX under build/mlx or set MLX_ROOT (see doc/qwen4.md)'; exit 1; }
	$(CXX) $(MLX_FLAGS) -I$(BUILD) -dynamiclib -o $@ $<

.PHONY: check-q4-mlx
check-q4-mlx: $(BUILD)/q4-mlx-test
	./$(BUILD)/q4-mlx-test

$(BUILD)/q4-mlx-test: tests/q4-mlx.cpp $(BUILD)/q4-mlx.dylib src/kernels/ggml.c src/kernels/qwen4.h $(BUILD)/qwen4.o
	$(HOSTCC) -O2 -c src/kernels/ggml.c -o $(BUILD)/q4-mlx-ggml.o
	$(CXX) -O2 -std=c++20 $< $(BUILD)/q4-mlx-ggml.o $(BUILD)/qwen4.o $(BUILD)/q4-mlx.dylib -o $@

.PHONY: check-q4-hip check-q4-wave
check-q4-wave: $(BUILD)/q4-hip-test
	./$<

check-q4-hip: $(BUILD)/q4-hip-test hip-plugin
	./$< $(BUILD)/project.so

$(BUILD)/q4-hip-test: tests/q4-hip.cpp src/kernels/q4-wave.h src/kernels/q4-backend.h src/kernels/ggml.c src/kernels/ggml.h src/kernels/cuda/ggvalue.h | $(BUILD)
	$(HOSTCC) -O2 -c src/kernels/ggml.c -o $(BUILD)/q4-hip-ggml.o
	$(CXX) -O2 -std=c++17 $< $(BUILD)/q4-hip-ggml.o -ldl -o $@
