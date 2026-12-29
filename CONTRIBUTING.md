# Contributing to the churn dashboard

Start with a small change you can demonstrate. For example, improve a chart label, explain a metric, or add a regression test. Open an issue before changing the evaluation design.

## Reproduce the published results

From the repository root, run these checks with Python 3. They use only the standard library.

    python3 -m unittest discover -s tests -p "test_saved_metrics.py" -v

For the full suite, follow the environment setup in README.md and run:

    python -m unittest discover -s tests -v

To inspect the dashboard, run python3 -m http.server 8000 --bind 127.0.0.1 and open http://127.0.0.1:8000/dashboard/.

## A first exercise

At the published threshold of about 14.32%, 134 of 629 test records were flagged. Of these, 92 were true positives and 42 were false positives. Six actual churn cases were missed. Move the threshold up and record how the number flagged and recall change. Explain what that means for a retention team with room for only 100 calls. Treat the exercise as retrospective. Keep the original test results intact.

## Submitting a change

- Fork the project, create a branch and describe the problem in your pull request.
- Include the commands you ran, their results and screenshots for visual changes.
- Keep related predictor groups together. Select thresholds on training data only.
- Document any changed outputs and the steps to regenerate them.
- Keep customer identifiers, credentials and private datasets out of issues and commits. Preserve the UCI attribution in the README.
