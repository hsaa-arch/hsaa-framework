test:
	PYTHONPATH=. pytest -v

app:
	python app.py

api:
	uvicorn src.hsaa_api_server:app --host 0.0.0.0 --port 8000

docker:
	docker build -t hsaa-framework:v6.0.0 .

bench:
	PYTHONPATH=. python benchmarks/run_benchmark.py --suite all

bench-smoke:
	PYTHONPATH=. python benchmarks/run_benchmark.py --suite smoke

bench-record:
	PYTHONPATH=. python benchmarks/run_benchmark.py --suite all --write benchmarks/results.json
