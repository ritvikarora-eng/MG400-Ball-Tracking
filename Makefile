.PHONY: reproduce test paper clean
reproduce: test
	python analysis/analyze_runs.py
	python analysis/offline_prediction.py
	python analysis/gap_and_overshoot.py
	python analysis/g2_reachability.py
	python analysis/make_figures.py
test:
	python -m pytest -q tests
paper:
	cd paper && latexmk -pdf main.tex
clean:
	rm -rf results/*.json results/*.csv figures/*.pdf paper/*.aux paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk paper/main.pdf
