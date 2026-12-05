SHELL := /bin/bash
.SHELLFLAGS := -eu -c
.ONESHELL:
.DEFAULT_GOAL := all

ROOT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DESTDIR ?=
export DESTDIR

override app_dir := /usr/local/lib/hippocampus
venv_dir := $(app_dir)/venv
service := hippocampus.service
unit_path := /etc/systemd/system/$(service)
command_path := /usr/local/bin/hippocampus
admin := $(if $(strip $(DESTDIR)),,$(if $(filter 0,$(shell id -u)),,sudo --))

.PHONY: all clean

all:
	@case "$$DESTDIR" in
		''|/*) ;;
		*) printf '%s\n' "DESTDIR must be empty or absolute" >&2; exit 1 ;;
	esac
	build_dir=$$(mktemp -d)
	trap 'rm -rf -- "$$build_dir"' EXIT
	cp -R -- "$(ROOT_DIR)/pyproject.toml" "$(ROOT_DIR)/README.md" "$(ROOT_DIR)/src" "$$build_dir/"
	$(admin) python3 -m venv "$$DESTDIR$(venv_dir)"
	$(admin) "$$DESTDIR$(venv_dir)/bin/python" -m pip install \
		--disable-pip-version-check --force-reinstall "$$build_dir"
	printf '%s\n' \
		'#!/bin/sh' \
		'exec "$(venv_dir)/bin/python" -B -m commands "$$@"' \
		> "$$build_dir/hippocampus"
	$(admin) install -D -m 0755 -- "$$build_dir/hippocampus" "$$DESTDIR$(command_path)"
	$(admin) install -D -m 0644 -- "$(ROOT_DIR)/systemd/$(service)" "$$DESTDIR$(unit_path)"
	if [ -z "$$DESTDIR" ]; then
		$(admin) systemctl daemon-reload
		$(admin) systemctl enable $(service)
		$(admin) systemctl restart $(service)
	fi
	$(admin) rm -rf -- "$$DESTDIR$(app_dir)/src"

clean:
	@case "$$DESTDIR" in
		''|/*) ;;
		*) printf '%s\n' "DESTDIR must be empty or absolute" >&2; exit 1 ;;
	esac
	if [ -z "$$DESTDIR" ] && [ -e "$(unit_path)" ]; then
		$(admin) systemctl disable --now $(service)
	fi
	$(admin) rm -f -- "$$DESTDIR$(unit_path)" "$$DESTDIR$(command_path)"
	$(admin) rm -rf -- "$$DESTDIR$(app_dir)"
	if [ -z "$$DESTDIR" ]; then
		$(admin) systemctl daemon-reload
	fi
