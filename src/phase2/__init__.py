"""Phase 2: multi-model training, MLflow registry, delayed labels and retraining.

Builds on the Phase 1 Big Data pipeline (HDFS Bronze/Silver/Gold, Kafka,
Spark Structured Streaming) without changing it. The frozen Phase 1 artifacts
(``reference_baseline_v1``, ``holdout_v1``) are read, never rewritten.
"""
