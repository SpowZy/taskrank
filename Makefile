.PHONY: install demo train eval serve test docker clean

install:
	pip install -e ".[dev]"

demo:
	python -m taskrank.pipeline.demo

train:
	python -m taskrank.pipeline.train

eval:
	python -m taskrank.pipeline.evaluate

serve:
	uvicorn taskrank.serving.app:app --reload

test:
	pytest -q

docker:
	docker build -t taskrank . && docker run --rm -p 8000:8000 taskrank

clean:
	rm -rf artifacts artifacts_ci .pytest_cache
