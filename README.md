# MeMo Campus — Memory as a Model (classroom MLOps demo)

## Run on Windows
1. Extract the ZIP (for example to E:\MeMo_Campus).
2. Install Python 3.9+ if not already available. No pip dependencies, API key or GPU needed.
3. Double-click START.bat, or open CMD in the folder and run `python app.py`.
4. Open http://127.0.0.1:8502 if the browser doesn't open. Keep the command window open. Press Ctrl+C to stop.

## Live demonstration
1. Click Reset to V1 to start fresh. Click Library: the assistant answers.
2. Click Workshop: the assistant does not know the new fact.
3. Click Train & deploy V2: the memory classifier trains with two additional topics, validates and promotes the model. The frozen base fingerprint does not change.
4. Click Workshop again: the new answer appears. Click Library to show old knowledge is retained. Click Base knowledge to check the unchanged base response.
5. Show the evaluation table and audit log. Reset to V1 demonstrates switching to the earlier version by retraining it deterministically.

## Architecture
Question -> frozen rule-based executive (if known) or trained Naive Bayes memory classifier -> answer.
Memory training: example questions -> learned token counts per class -> evaluate on five held-out questions -> deploy versioned JSON model if required checks pass -> log predictions and deployments.

## Measured local unit-test results
V1: old topics 3/3, new topics 0/2, overall 3/5.
V2: old topics 3/3, new topics 2/2, overall 5/5.
These are five deliberately small demonstration questions, not a representative accuracy estimate. The classifier learns question-to-answer-class weights; the answer text itself is attached to each class. It can make mistakes on unseen questions.

## MLOps concepts
Training, held-out evaluation, validation gate, model versioning, local deployment, audit logging, and manual-triggered continuous training. `python -m unittest -v` runs four local tests. A GitHub Actions workflow is included for CI if you upload the folder to GitHub; it has not been run remotely.

## Research inspiration and limitations
Ryan Wei Heng Quek et al., MeMo: Memory as a Model, 14 May 2026. https://arxiv.org/abs/2605.15156
The research trains a dedicated memory language model and interacts with a frozen executive LLM. This is a tiny conceptual analogue, not the original implementation: a Naive Bayes classifier replaces the memory LLM, and a fixed function replaces the executive LLM. No generative model, cross-document reasoning or general knowledge acquisition is claimed. All campus facts are fictional; new topics are predefined in the code. No live campus data. The validation set is small and reused for deployment checks. The Windows launcher has not been tested on your PC.
