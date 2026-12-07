from src.domain_extensions.triage_queue import ScanCase, prioritize_radiology_queue


def test_triage_prioritization():
    ordered = prioritize_radiology_queue([
        ScanCase("c1", 0.92, urgent_flag=False),
        ScanCase("c2", 0.65, urgent_flag=True),
        ScanCase("c3", 0.98, urgent_flag=False),
    ])
    assert [c.case_id for c in ordered] == ["c2", "c3", "c1"]
