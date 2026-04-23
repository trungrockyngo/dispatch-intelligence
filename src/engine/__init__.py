"""
Engine — the reusable core.

Files in this package are domain-agnostic. Anything here should plausibly
work for any product that routes natural-language requests to LLMs and
learns from outcomes (dispatch, freight audit, customer-success, etc.).

Domain-specific code lives alongside, in src/dispatch/ (or a sibling
package for a second product).
"""
