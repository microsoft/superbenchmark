# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

CPPSOURCES := $(shell find $(CURDIR) -regextype posix-extended -regex '.*\.(c|cpp|h|hpp|cc|cxx|cu)')

.PHONY: cpplint cppformat cppbuild thirdparty postinstall

cpplint:
	clang-format --verbose --dry-run --Werror $(CPPSOURCES)

cppformat:
	clang-format --verbose -i $(CPPSOURCES)

cppbuild:
	cd ./superbench/benchmarks/ && bash build.sh

directxbuild:
	cd ./superbench/benchmarks/ && build.bat

thirdparty:
	cd ./third_party/ && make all

postinstall:
	@command -v ansible-galaxy >/dev/null || { echo "Cannot find ansible-galaxy" >&2; exit 1; }
	@for attempt in 1 2 3; do \
		timeout -k 30 300 ansible-galaxy collection install ansible.posix ansible.utils community.crypto && exit 0; \
		status=$$?; \
		echo "ansible-galaxy collection install attempt $$attempt/3 failed (exit $$status)." >&2; \
		if [ $$attempt -eq 3 ]; then exit $$status; fi; \
		sleep $$((attempt * 10)) || exit $$?; \
	done
