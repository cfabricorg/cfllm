CFABRIC ?= ../cfabric/cfabric
CF := $(abspath $(CFABRIC))
BUILD := build

.PHONY: all check kernels
all: cfllm

$(BUILD):
	mkdir -p $@

$(BUILD)/qwen4.o: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/kernel-test: tests/kernels.c src/kernels/qwen4.c src/kernels/qwen4.h $(BUILD)/qwen4.o
	$(CF) --link -o $@ tests/kernels.c src/kernels/qwen4.c $(BUILD)/qwen4.o

kernels: $(BUILD)/kernel-test $(BUILD)/exuo-test
	./$<
	./$(BUILD)/exuo-test

CFPKG := $(dir $(CF))tools/cfpkg
LSP := $(dir $(CF))src/lsp
$(BUILD)/json.o: $(LSP)/json.c $(LSP)/json.h $(CF) | $(BUILD)
	$(CF) -c -o $@ $<
$(BUILD)/toml.o: $(CFPKG)/toml.c $(CFPKG)/toml.h $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/route.o: src/route.c $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

FORMATS := src/models/safetensors.c src/models/formats.c src/models/gguf.c
SERVER := src/models/dflash.c src/models/qgenerate.c src/models/qtoken.c src/models/qchat.c src/kernels/qwen4.c src/models/qwen4.c $(FORMATS) src/timing.c src/gateway.c src/config.c src/effort.c src/local.c src/models/stories.c
OBJECTS := $(BUILD)/cuda.o $(BUILD)/qwen4.o $(BUILD)/json.o $(BUILD)/route.o $(BUILD)/toml.o $(BUILD)/stories.o
cfllm: src/models/gptoss.h $(SERVER) src/models/dflash.h src/models/qgenerate.h src/models/qroute.h src/models/qtopk.h src/models/qtoken.h src/models/qindex.h src/models/qchat.h src/models/qwen4.h src/models/safetensors.h src/timing.h src/sampling.h src/models/formats.h src/config.h src/local.h src/models/stories.h $(OBJECTS)
	$(CF) -I$(CFPKG) -I$(LSP) --link -o $@.new $(SERVER) $(OBJECTS)
	mv $@.new $@

$(BUILD)/effort-test: tests/effort.c src/effort.c $(BUILD)/route.o
	$(CF) --link -o $@ $^

check: cfllm kernels $(BUILD)/qindex-test $(BUILD)/effort-test $(BUILD)/speculative-test $(BUILD)/qtopk-test
	./tests/qcontext.sh
	./$(BUILD)/qindex-test
	./$(BUILD)/qtopk-test
	./$(BUILD)/effort-test
	./$(BUILD)/speculative-test

$(BUILD)/qwen4-scalar.o: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) --no-simd -c -o $@ $<

$(BUILD)/bench: tests/bench.c $(BUILD)/qwen4.o
	$(CF) --link -o $@ $^

$(BUILD)/bench-scalar: tests/bench.c $(BUILD)/qwen4-scalar.o
	$(CF) --link -o $@ $^

.PHONY: bench
bench: kernels $(BUILD)/bench $(BUILD)/bench-scalar
	./$(BUILD)/bench-scalar
	./$(BUILD)/bench

$(BUILD)/verify.o: src/kernels/verify.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/speculative-test: tests/speculative.c src/speculative.c src/speculative.h $(BUILD)/verify.o
	$(CF) --link -o $@ tests/speculative.c src/speculative.c $(BUILD)/verify.o

$(BUILD)/stories.o: src/models/stories.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

STORIES := $(BUILD)/json.o $(FORMATS) src/models/stories.c $(BUILD)/stories.o $(BUILD)/cuda.o
$(BUILD)/story-test: tests/stories.c $(STORIES) src/models/formats.h src/models/stories.h
	$(CF) -I$(LSP) --link -o $@ $< $(STORIES)

$(BUILD)/bench-stories: tests/bench-stories.c $(STORIES) src/models/formats.h src/models/stories.h
	$(CF) -I$(LSP) --link -o $@ $< $(STORIES)

.PHONY: bench-stories bench-stories-cuda check-stories-cuda
bench-stories: $(BUILD)/bench-stories
	./$<

bench-stories-cuda: $(BUILD)/bench-stories
	./$< --cuda

check-stories-cuda: $(BUILD)/story-test cfllm
	./$< --cuda
	./tests/local-http.sh --cuda
	./tests/local-http.sh --hybrid

.PHONY: check-local
check-local: $(BUILD)/story-test cfllm
	./$<
	./tests/stories-device.sh
	./tests/local-http.sh

GPT_SRC := src/models/gptoss.c src/models/gguf.c src/models/formats.c
$(BUILD)/gptoss-test: tests/gptoss.c $(GPT_SRC) src/models/gptoss.h src/models/formats.h | $(BUILD)
	$(CF) $(LINK_FLAGS) --link -o $@ $(filter %.c,$^)

.PHONY: check-gpt-oss-cpu
check-gpt-oss-cpu: $(BUILD)/gptoss-test
	./$< build/models/gpt-oss-20b.gguf

$(BUILD)/gptoss-metal: tests/gptoss-metal.m src/kernels/gptoss-metal.h $(GPT_SRC) src/models/gptoss.h src/models/formats.h | $(BUILD)
	xcrun clang -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(GPT_SRC)

.PHONY: check-gpt-oss-metal
check-gpt-oss-metal: $(BUILD)/gptoss-metal
	./$< build/models/gpt-oss-20b.gguf

$(BUILD)/gptoss.dylib: src/models/gptoss-metal.m src/kernels/gptoss-metal.h src/models/gptoss.h src/models/gguf.c src/models/formats.c src/models/formats.h | $(BUILD)
	xcrun clang -dynamiclib -O3 -fobjc-arc -framework Metal -framework Foundation -o $@ $< $(filter %.c,$^)

ifeq ($(shell uname -s),Darwin)
cfllm: | $(BUILD)/gptoss.dylib
endif

.PHONY: fetch-gpt-oss
fetch-gpt-oss:
	./tools/fetch-gpt-oss.sh

.PHONY: check-gpt-oss
check-gpt-oss: cfllm
	./tests/gpt-oss.sh

.PHONY: fetch-stories
fetch-stories:
	./tools/fetch-stories.sh

.PHONY: clean
clean:
	rm -f cfllm cfllm.new $(BUILD)/bench-pages $(BUILD)/bench-hc-down $(BUILD)/bench-qgpu $(BUILD)/device.h $(BUILD)/embed-ptx $(BUILD)/cuda.o $(PTX) $(BUILD)/attention-test $(BUILD)/qindex-test $(BUILD)/qtopk-test $(BUILD)/qtoken-test $(BUILD)/qwen4-test $(BUILD)/qwen4-cuda-test $(BUILD)/qwen4-prefill-test $(BUILD)/qwen4-verify-test $(BUILD)/dflash-window-test $(BUILD)/safe-fixture $(BUILD)/json.o $(BUILD)/exuo.o $(BUILD)/exuo-test $(BUILD)/qwen4.o $(BUILD)/qwen4-scalar.o $(BUILD)/kernel-test \
		$(BUILD)/route.o $(BUILD)/toml.o $(BUILD)/stories.o $(BUILD)/story-test $(BUILD)/bench-stories \
		$(BUILD)/verify.o $(BUILD)/speculative-test $(BUILD)/effort-test $(BUILD)/bench $(BUILD)/bench-scalar

$(BUILD)/exuo.o: src/kernels/exuo.chpl $(CF) | $(BUILD)
	$(CF) -c -o $@ $<

$(BUILD)/exuo-test: tests/exuo.c src/kernels/exuo.h $(BUILD)/exuo.o
	$(CF) --link -o $@ tests/exuo.c $(BUILD)/exuo.o

.PHONY: fetch-gguf check-gguf
fetch-gguf:
	./tools/fetch-stories.sh gguf

check-gguf: cfllm
	./cfllm inspect build/models/stories260K.gguf
	./cfllm run etc/stories.toml 'Once upon a time' >build/expected.txt
	./cfllm run build/models/stories260K.gguf 'Once upon a time' >build/gguf.txt
	cmp build/expected.txt build/gguf.txt

$(BUILD)/bench-pages: tests/bench-pages.c src/timing.c src/models/safetensors.c src/models/formats.c $(BUILD)/json.o
	$(CF) -I$(LSP) --link -o $@ $^

.PHONY: bench-pages
bench-pages: $(BUILD)/bench-pages
	./$<

$(BUILD)/safe-fixture: tests/safetensors.c $(CF) | $(BUILD)
	$(CF) --link -o $@ $<

.PHONY: check-safe
check-safe: cfllm $(BUILD)/safe-fixture
	./$(BUILD)/safe-fixture
	./cfllm inspect build/models/stories260K.safetensors
	./cfllm -q run etc/stories.toml 'Once upon a time' >build/reference.txt
	./cfllm -q run build/models/stories260K.safetensors 'Once upon a time' >build/safe.txt
	cmp build/reference.txt build/safe.txt

$(BUILD)/qwen4-test: $(BUILD)/cuda.o src/kernels/qwen4.c tests/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(BUILD)/json.o $(BUILD)/qwen4.o
	$(CF) -I$(LSP) --link -o $@ $^

.PHONY: check-qwen4
check-qwen4: $(BUILD)/qtoken-test cfllm $(BUILD)/qwen4-test
	./$(BUILD)/qtoken-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target"
	./cfllm inspect etc/qwen4-exuo.toml
	./cfllm inspect etc/qwen4.toml
	./$(BUILD)/qwen4-test "$(HOME)/.cache/vllmqwen/qwen4-exuo/target/model-00006-of-00011.safetensors"

$(BUILD)/qtoken-test: tests/qtoken.c src/models/qtoken.c src/models/qchat.c $(BUILD)/route.o src/models/safetensors.c src/models/formats.c $(BUILD)/json.o
	$(CF) -I$(LSP) --link -o $@ $^

.PHONY: check-qwen4-inference
check-qwen4-inference: cfllm
	./tests/qwen4-http.sh

$(BUILD)/bf16.ptx $(BUILD)/prefill.ptx: src/kernels/cuda/projection.h
$(BUILD)/prefill2.ptx $(BUILD)/prefill3.ptx: $(BUILD)/prefill%.ptx: src/kernels/cuda/prefill.c src/kernels/cuda/projection.h $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DPREFILL_ROWS=$* --gpu=cuda --gpu-kernel=prefill $< -o $@
$(BUILD)/peaks.ptx: src/kernels/cuda/peaks.h
$(BUILD)/draft.ptx: src/kernels/draft.h
$(BUILD)/attention.ptx $(BUILD)/attnmerge.ptx: src/kernels/cuda/attention.h
PTX := $(addprefix $(BUILD)/,qscore.ptx peaks.ptx mtpbank.ptx draft.ptx attention.ptx attnmerge.ptx bf16.ptx prefill.ptx prefill2.ptx prefill3.ptx hcdown.ptx experts.ptx expertdown.ptx expertmix.ptx deltaconv.ptx delta.ptx replay.ptx gate.ptx hcmix.ptx stories.ptx)
$(BUILD)/mtpbank.ptx: src/kernels/cuda/bf16.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DMTP_BANK --gpu=cuda --gpu-kernel=mtpbank $< -o $@
$(BUILD)/expertdown.ptx: src/kernels/cuda/experts.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include -DEXPERT_DOWN --gpu=cuda --gpu-kernel=experts $< -o $@
$(BUILD)/qscore.ptx: src/kernels/qwen4.chpl $(CF) | $(BUILD)
	$(CF) --gpu=cuda --gpu-auto-loop --gpu-kernel=cf_qscore $< -o $@
$(BUILD)/deltaconv.ptx $(BUILD)/delta.ptx $(BUILD)/replay.ptx: src/kernels/cuda/replay.h
$(BUILD)/%.ptx: src/kernels/cuda/%.c $(dir $(CF))include/cf_cuda.h $(CF) | $(BUILD)
	$(CF) -I$(dir $(CF))include --gpu=cuda --gpu-kernel=$* $< -o $@

$(BUILD)/embed-ptx: tools/embed-ptx.c $(CF) | $(BUILD)
	$(CF) --link -o $@ $<

$(BUILD)/device.h: $(BUILD)/embed-ptx $(PTX)
	$< $(PTX) > $@.new && mv $@.new $@

$(BUILD)/cuda.o: src/kernels/cuda.c src/kernels/cuda.h $(BUILD)/device.h $(CF)
	$(CF) --grow-buffers -I$(BUILD) -c -o $@ $<

.PHONY: check-qwen4-cuda
check-qwen4-cuda: $(BUILD)/qwen4-cuda-test $(BUILD)/attention-test
	./$(BUILD)/attention-test
	./$<

$(BUILD)/qwen4-cuda-test: tests/qwen4-cuda.c src/kernels/qwen4.c $(BUILD)/cuda.o $(BUILD)/qwen4.o
	$(CF) --link -o $@ $^

$(BUILD)/qwen4-prefill-test: tests/qwen4-prefill.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(BUILD)/cuda.o $(BUILD)/json.o $(BUILD)/qwen4.o
	$(CF) -DCFLLM_TEST -I$(LSP) --link -o $@ $^

.PHONY: check-qwen4-prefill
check-qwen4-prefill: $(BUILD)/qwen4-prefill-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" --cuda

$(BUILD)/qindex-test: tests/qindex.c src/models/qindex.h src/models/qtopk.h src/models/qwen4.h $(BUILD)/qwen4.o
	$(CF) --link -o $@ $< $(BUILD)/qwen4.o

$(BUILD)/qtopk-test: tests/qtopk.c src/models/qroute.h src/models/qtopk.h $(CF) | $(BUILD)
	$(CF) --link -o $@ $<

$(BUILD)/qwen4-verify-test: tests/qwen4-verify.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(BUILD)/cuda.o $(BUILD)/json.o $(BUILD)/qwen4.o
	$(CF) -DCFLLM_TEST -I$(LSP) --link -o $@ $^

$(BUILD)/dflash-window-test: tests/dflash-window.c src/models/dflash.c src/timing.c src/kernels/qwen4.c src/models/qwen4.c src/models/safetensors.c src/models/formats.c $(BUILD)/cuda.o $(BUILD)/json.o $(BUILD)/qwen4.o
	$(CF) -I$(LSP) --link -o $@ $^

.PHONY: check-dflash-window
check-dflash-window: $(BUILD)/dflash-window-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target" "$(HOME)/.cache/vllmqwen/qwen4-exuo/draft"

.PHONY: check-qwen4-verify
check-qwen4-verify: $(BUILD)/qwen4-verify-test
	./$< "$(HOME)/.cache/vllmqwen/qwen4-exuo/target"

.PHONY: bench-qgpu
bench-qgpu: $(BUILD)/bench-qgpu
	./$<

$(BUILD)/bench-qgpu: tests/bench-qgpu.c $(BUILD)/cuda.o
	$(CF) --link -o $@ $^

.PHONY: bench-hc
bench-hc: $(BUILD)/bench-hc
	./$<

$(BUILD)/bench-hc: tests/bench-hc.c $(BUILD)/cuda.o $(BUILD)/qwen4.o
	$(CF) --link -o $@ $^

.PHONY: bench-hc-down
bench-hc-down: $(BUILD)/bench-hc-down
	./$<

$(BUILD)/bench-hc-down: tests/bench-hc-down.c $(BUILD)/cuda.o
	$(CF) --link -o $@ $^

.PHONY: bench-attention
$(BUILD)/attention-test: tests/qattention.c src/timing.c $(BUILD)/json.o $(BUILD)/cuda.o $(BUILD)/qwen4.o
	$(CF) -I$(LSP) --link -o $@ $^

bench-attention: $(BUILD)/attention-test
	./$< --bench
run:
	./cfllm --dflash  -p 9999 --cuda etc/qwen4-exuo.toml
