test:
	poetry run pytest

coverage:
	poetry run coverage run -m pytest
	poetry run coverage report -m
