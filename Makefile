test:
	pytest -v

app:
	python app.py

api:
	uvicorn src.hsaa_api_server:app --host 0.0.0.0 --port 8000

docker:
	docker build -t hsaa-framework:v6.0.0 . && docker run -p 7860:7860 hsaa-framework:v6.0.0
bench:
	python benchmarks/run_benchmark.py
