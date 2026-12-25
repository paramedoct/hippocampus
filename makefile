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
collector_path := /etc/systemd/system/hippocampus-journal.service
command_path := /usr/local/bin/hippocampus

.PHONY: all clean

all:
	@case "$$DESTDIR" in
		''|/*) ;;
		*) printf '%s\n' "DESTDIR must be empty or absolute" >&2; exit 1 ;;
	esac
	if [ "$$(id -u)" -ne 0 ]; then
		exec sudo -- make --no-print-directory -C "$(ROOT_DIR)" DESTDIR="$$DESTDIR" all
	fi
	if [ -z "$$DESTDIR" ] && systemctl is-active --quiet hippocampus-journal.service; then
		systemctl disable --now hippocampus-journal.service
	fi
	build_dir=$$(mktemp -d)
	trap 'rm -rf -- "$$build_dir"' EXIT
	cp -R -- "$(ROOT_DIR)/pyproject.toml" "$(ROOT_DIR)/README.md" "$(ROOT_DIR)/src" "$$build_dir/"
	python3 -m venv "$$DESTDIR$(venv_dir)"
	"$$DESTDIR$(venv_dir)/bin/python" -m pip install \
		--disable-pip-version-check --force-reinstall "$$build_dir"
	printf '%s\n' \
		'#!/bin/sh' \
		'exec "$(venv_dir)/bin/python" -B -m commands "$$@"' \
		> "$$build_dir/hippocampus"
	install -D -m 0755 -- "$$build_dir/hippocampus" "$$DESTDIR$(command_path)"
	install -D -m 0644 -- "$(ROOT_DIR)/systemd/$(service)" "$$DESTDIR$(unit_path)"
	rm -f -- "$$DESTDIR$(collector_path)"
	if [ -z "$$DESTDIR" ]; then
		systemctl daemon-reload
		systemctl enable $(service)
		systemctl restart $(service)
	fi
	rm -rf -- "$$DESTDIR$(app_dir)/src"

clean:
	@case "$$DESTDIR" in
		''|/*) ;;
		*) printf '%s\n' "DESTDIR must be empty or absolute" >&2; exit 1 ;;
	esac
	if [ "$$(id -u)" -ne 0 ]; then
		exec sudo -- make --no-print-directory -C "$(ROOT_DIR)" DESTDIR="$$DESTDIR" clean
	fi
	if [ -z "$$DESTDIR" ] && [ -e "$(unit_path)" ]; then
		systemctl disable --now $(service)
	fi
	rm -f -- "$$DESTDIR$(collector_path)" "$$DESTDIR$(unit_path)" "$$DESTDIR$(command_path)"
	rm -rf -- "$$DESTDIR$(app_dir)"
	if [ -z "$$DESTDIR" ]; then
		systemctl daemon-reload
	fi
