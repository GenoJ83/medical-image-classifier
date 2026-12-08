from dataclasses import dataclass
from typing import List, Sequence


@dataclass
class ScanCase:
    case_id: str
    abnormality_prob: float
    urgent_flag: bool = False


def prioritize_radiology_queue(cases: Sequence[ScanCase]) -> List[ScanCase]:
    return sorted(cases, key=lambda c: (not c.urgent_flag, -c.abnormality_prob))
