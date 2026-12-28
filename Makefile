# make             builds build/tsplash
# make test        the tests that need no model
# make model-test  the tests that need one: MODEL=DIR [DRAFT=DIR]
# make install     copies it to PREFIX/bin, /usr/local by default
# make dist        packs build/tsplash-VERSION-macos-arm64.tar.gz for a release
# make format      formats the C++, Objective-C++ and Metal sources
# make lint        fails if they are not formatted
# Needs Xcode or its command line tools. The kernels are embedded as source and
# compiled by macOS when the program starts, so no Metal toolchain is needed.

VERSION := 0.2.1
PREFIX := /usr/local
CXX := xcrun clang++
BUILD := build
MACOS := 26.4

CXXFLAGS := -std=c++20 -O2 -g -fobjc-arc -Wall -Wextra -Wshadow -Werror \
  -mmacosx-version-min=$(MACOS) -DACCELERATE_NEW_LAPACK -Isrc -Ikernels
FRAMEWORKS := -framework Metal -framework Foundation -framework Accelerate \
  -framework AudioToolbox -framework CoreFoundation

KERNELS := encoder decoder draft dense_attention
SOURCES := $(KERNELS:%=$(BUILD)/%.metal)
LIBRARY := $(filter-out src/main.mm,$(wildcard src/*.mm src/*/*.mm src/*/*.cpp))
OBJECTS := $(patsubst %,$(BUILD)/%.o,$(LIBRARY))
LINK = $(CXX) $(CXXFLAGS) $(filter %.o,$^) $(FRAMEWORKS) \
  $(foreach k,$(KERNELS),-Wl,-sectcreate,__METAL,$(k),$(BUILD)/$(k).metal) -o $@

.PHONY: all install dist test model-test format lint clean
all: $(BUILD)/tsplash

$(BUILD)/tsplash: $(OBJECTS) $(BUILD)/src/main.mm.o $(SOURCES)
	$(LINK)

$(BUILD)/src/main.mm.o: CXXFLAGS += -DTSPLASH_VERSION='"$(VERSION)"'
$(BUILD)/src/main.mm.o: Makefile

install: $(BUILD)/tsplash
	install -d "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 $< "$(DESTDIR)$(PREFIX)/bin/tsplash"

# Stripped, as the debug map holds this machine's paths, which breaks the linker's signature.
DIST := tsplash-$(VERSION)-macos-arm64
dist: $(BUILD)/tsplash
	rm -rf $(BUILD)/$(DIST)
	mkdir -p $(BUILD)/$(DIST)
	cp $< LICENSE README.md $(BUILD)/$(DIST)/
	strip -S $(BUILD)/$(DIST)/tsplash
	codesign --force --sign - --identifier tsplash $(BUILD)/$(DIST)/tsplash
	COPYFILE_DISABLE=1 tar -czf $(BUILD)/$(DIST).tar.gz -C $(BUILD) $(DIST)
	shasum -a 256 $(BUILD)/$(DIST).tar.gz

$(BUILD)/%_tests: $(OBJECTS) $(BUILD)/tests/%_tests.mm.o $(SOURCES)
	$(LINK)

# For bench/resources.py.
$(BUILD)/monitor.dylib: bench/monitor.mm
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -dynamiclib $< -framework Foundation -framework Metal -o $@

.SECONDARY:

HEADERS := $(wildcard kernels/*.h kernels/splash/*.h)
$(BUILD)/%.metal: kernels/%.metal $(HEADERS)
	@mkdir -p $(@D)
	python3 tools/inline_includes.py $< $@
$(BUILD)/%.metal: kernels/splash/%.metal $(HEADERS)
	@mkdir -p $(@D)
	python3 tools/inline_includes.py $< $@

$(BUILD)/%.o: %
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

test: $(BUILD)/unit_tests
	$(BUILD)/unit_tests
	TSPLASH_NO_ACCELERATORS=1 $(BUILD)/unit_tests

model-test: $(BUILD)/model_tests $(BUILD)/draft_tests
	@test -n "$(MODEL)" || { echo "usage: make model-test MODEL=DIR [DRAFT=DIR]"; exit 2; }
	$(BUILD)/model_tests "$(MODEL)" $(if $(DRAFT),--draft "$(DRAFT)")
	$(BUILD)/model_tests "$(MODEL)" --weights bf16 $(if $(DRAFT),--draft "$(DRAFT)")
	$(if $(DRAFT),$(BUILD)/draft_tests "$(MODEL)" "$(DRAFT)")

FORMATTED := $(wildcard src/*.* src/*/*.* kernels/*.* tests/*.mm bench/*.mm)
format:
	xcrun clang-format -i $(FORMATTED)

lint:
	xcrun clang-format --dry-run -Werror $(FORMATTED)

clean:
	rm -rf $(BUILD)

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)
