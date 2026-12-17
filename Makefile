.DEFAULT_GOAL := help

PORT ?= 3020
NPM := npm --prefix studio
export NEXT_TELEMETRY_DISABLED := 1

.PHONY: help setup run dev build preview check test browser-test

help:
	@printf '%s\n' \
	  'make run [PORT=3020]      Open RoboVision Studio locally (Ctrl+C to stop)' \
	  'make setup                Install the locked Studio dependencies' \
	  'make build                Build the local production server' \
	  'make preview [PORT=3020]  Build and serve Studio locally' \
	  'make test                 Test indexing and media access' \
	  'make check                Check formatting, types and unit tests' \
	  'make browser-test         Build and test the included examples in Chromium'

setup: studio/node_modules/.robovision-ready

studio/node_modules/.robovision-ready: studio/package.json studio/package-lock.json
	$(NPM) ci --no-audit --no-fund
	@touch $@

run dev: setup
	@node studio/scripts/running.mjs "$(PORT)" || PORT="$(PORT)" $(NPM) run dev

build: setup
	$(NPM) run build

preview: build
	PORT="$(PORT)" $(NPM) start

test: setup
	$(NPM) test

check: setup
	$(NPM) run format:check
	$(NPM) run typecheck
	$(NPM) test

browser-test: build
	$(NPM) run test:browser
