.PHONY: demo
demo:
	@set -eu; dir=$$(mktemp -d); \
	trap 'rm -f "$$dir/evaluation.json"; rmdir "$$dir"' EXIT; \
	evalforge-demo; \
	evalforge-demo --json --output "$$dir/evaluation.json"; \
	evalforge-validate "$$dir/evaluation.json" --min-hit-rate 0.50
