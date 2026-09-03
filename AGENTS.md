# Agents

## Testing
Once written, you should amend your code with:
* format your code with `ruff format src/`
* run `ruff check --fix src/` and correct any advice given by the latter command
* apply any lints given from `pylint src/` and `pyright src/`
* format your code with `ruff format src/`


Then test your code with `python tests/test.py`. This command will run a headless analysis of each
`.so` file created into `tests/` directory. Scan the output for errors and fix them if the exit
value is not 0.
