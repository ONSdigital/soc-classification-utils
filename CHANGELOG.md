# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).
---

## [0.2.1] - 2026-12-04

### Changed

- Updated survey-assist-utils 

## [0.2.0] - 2026-11-30

### Added

- Support for level of education across SOC classification and follow-up flows.

### Changed

- Simplify respondent data in classification prompts, omitting missing
  and recognised non-response values.
- Allow unambiguous classification responses with no alternative candidates.
- Replace adaptive Vertex AI embedding batching with explicit fixed-size
  batches, defaulting to five texts per request.
- Update dependencies to address security alerts and compatibility.

### Breaking changes

- Embedding batch sizes must be positive; adaptive batching is no longer supported.
- Classification method signatures have changed. Callers passing optional
  arguments positionally should switch to keyword arguments.
- Custom prompt templates must support the updated respondent-data
  and education inputs.

## [0.1.6] - 2026-06-30

### Added

- Top-candidate SOC classification, returning a selected code, title,
  likelihood score and reasoning.

## [0.1.5] - 2026-06-23

### Changed

- Upgrade soc-classification-library to v0.1.6.

### Deprecated

- Announce the planned retirement of this repository, with new development
  moving to survey-assist-embed-core and survey-assist-classification-core.

## [0.1.4] - 2026-06-01

### Added

- Two-step SOC classification with unambiguous code assignment
  and open-ended follow-up questions.
- A two-step classification demo.

### Changed

- Separate embedding and generative-model configuration, with centralised defaults.
- Use gemini-2.5-flash in europe-west2 as the default generative model.
- Replace Black, isort and Pylint tooling with Ruff.

### Removed

- Remove the unused expand_search_terms argument from sa_rag_soc_code.

## [0.1.3] - 2026-05-13

### Changed

- Refine SOC RAG prompts to select a clear best match or request follow-up
  information when classification remains ambiguous.
- Update dependencies for compatibility with SIC utilities and ClassifAI.

## [0.1.2] - 2026-04-27

### Changed

- Use the official ONS SOC workbooks and natural-word-order occupation titles.
- Delegate SOC data loading to soc-classification-library.
- Keep embedding configuration separate for each handler instance.

### Fixed

- Prevent vector-store ID collisions when different SOC codes share a description.

### Removed

- Remove occupational_classification_utils.utils.soc_data_access;
  use the shared library's data-access module instead.

## [0.1.1] - 2026-02-18

### Added

- LLM-based SOC classification with structured responses and usage examples.
- Hierarchy-based embeddings and typed configuration.

### Changed

- Make RAG classification asynchronous, require a supplied shortlist
  and return SocResponse results.
- Use package-resource lookups instead of hard-coded paths.

### Fixed

- Retry malformed LLM JSON responses.
- Ensure the vector store exists before use.
- Correct the default classification-code length in candidate prompts.

## [0.1.0] - 2025-05-15

### Added

- occupational_classsification_utilities.embed.embeddings and dependencies and example
- occupational_classsification_utilities.utils.soc_data_access and dependencies
- example data files for SOC indexing
