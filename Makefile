install:
	python -m pip install -r requirements.txt
	python -m pip install -e .

demo:
	python run.py demo --data-dir data/demo --config configs/demo.yaml --output-dir results/demo

test:
	python -m pytest -q

docker-build:
	docker build -t wound-shape-regeneration .

docker-run:
	docker run --rm -v "$(PWD)/results:/app/results" wound-shape-regeneration

app:
	python -m streamlit run streamlit_app.py

docker-run-app:
	docker run --rm -p 8501:8501 wound-shape-regeneration-app
