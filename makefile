.DEFAULT_GOAL := install

override app_dir := /usr/local/lib/hippocampus
service := hippocampus.service
unit_path := /etc/systemd/system/$(service)
source_files := $(shell find src -type d -name __pycache__ -prune -o -type f -print)
installed_files := $(addprefix $(app_dir)/,$(source_files))

.PHONY: install clean

install: $(installed_files) $(unit_path)
	sudo systemctl daemon-reload
	sudo systemctl enable $(service)
	sudo systemctl restart $(service)

$(app_dir)/%: %
	sudo install -D -m 0644 -- "$<" "$@"

$(unit_path): systemd/$(service)
	sudo install -D -m 0644 -- "$<" "$@"

clean:
	if [ -f "$(unit_path)" ]; then sudo systemctl disable --now $(service); fi
	sudo rm -f -- "$(unit_path)"
	sudo rm -rf -- "$(app_dir)"
	sudo systemctl daemon-reload
