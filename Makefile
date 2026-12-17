.PHONY: test-vision check-vision build-vision vision-cli

test-vision:
	PYTHONPATH=analytics/vision/src uv run --project analytics/vision pytest analytics/vision/tests -q

check-vision: test-vision
	uv run ruff check analytics/vision
	uv run pyright analytics/vision/src

build-vision: check-vision
	uv build --package control-room-vision

vision-cli:
	uv run --project analytics/vision --no-editable --reinstall-package control-room-vision control-room-vision $(ARGS)

