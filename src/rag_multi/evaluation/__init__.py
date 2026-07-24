"""Evaluation harness (Phase 6): golden Q&A generation, retrieval recall@k, and
field-extraction accuracy — plus optional Ragas faithfulness and LangSmith tracing seams.

The deterministic metrics (golden generation, retrieval recall computation) run offline;
extraction accuracy needs GROQ, semantic retrieval needs GOOGLE, and Ragas needs both.
"""
