# src/utils/evaluation_record.py
# Class to record evaluation history separately from chromosomes

import time
from typing import Any, List, Dict

class EvaluationRecord:
    """
    Record of evaluations for a chromosome over time.
    Stores fitness values, timestamps, and any additional metrics.
    """
    def __init__(self, chrom_id: str, gene: list = None):
        self.chrom_id = chrom_id
        self.gene = gene
        self.records: List[Dict[str, Any]] = []

    def add(self, fitness: float, metrics: Dict[str, Any] = None):
        """
        Add a new evaluation record.
        :param fitness: fitness value from evaluator
        :param metrics: optional dict of additional metrics
        """
        entry = {
            'timestamp': time.time(),
            'fitness': fitness,
            'metrics': metrics or {}
        }
        self.records.append(entry)

    def latest(self) -> Dict[str, Any]:
        """Return the most recent record."""
        return self.records[-1] if self.records else {}

    def all(self) -> List[Dict[str, Any]]:
        """Return all evaluation records."""
        return self.records

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary format for JSON export."""
        return {
            'gene': self.gene,
            'records': self.records
        }
